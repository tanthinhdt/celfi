"""The CelFi architecture: frozen residue states, four descriptor blocks, two FiLM sites.

`CelFiModel` is the manuscript's model, saved under the arm name
`post_cnn3_film__aac20_cksaap_ctdc_qso`. Data flows as:

1. frozen ESM-C 300M residue states -> per-stream linear projection + stream identity;
2. the 2,683-column descriptor row -> 32 descriptor tokens, where each active
   literature block adds its own projected contribution to a reserved slot;
3. **site A**, descriptor-conditioned FiLM: the pooled descriptor tokens produce
   an affine (scale, shift) applied to every projected residue state;
4. one joint Transformer over `[CLS] + residues + 32 descriptor tokens`;
5. a depthwise residue CNN (kernel 3) over the Transformer's residue outputs,
   masked-mean pooled;
6. **site B**, CLS-conditioned FiLM: the CLS summary modulates those pooled
   local features, which are merged back into the summary by a zero-ish
   initialized linear map;
7. a two-layer classifier head on the merged summary.

**On the class chain.** This file deliberately preserves the module
construction order of the research workspace the model was trained in, down to
modules that CelFi never uses: the inherited single-stream frontend, the
diagnostic MLP heads, the cross-attention blocks and the projections for
encoders this configuration leaves inactive. They are all registered
parameters, so they appear in every saved checkpoint, and they consume draws
from the initialization RNG. Removing them would change both the state-dict
keys and the initial weights for a given seed, so a tidier rewrite would no
longer reproduce the published models. Inactive modules receive no input and no
gradient; `parameter_counts()` reports active and inactive counts separately.

For the same reason the `CePFi*` names, the `block32_fusion_v1` /
`combined_winners_v1` / `descriptor_film_v1` variant strings and the
`name="CePFi", version="v1"` config fields are kept verbatim: they are written
into every checkpoint's saved specification, and `training.load` compares a
reloaded model's specification against it, so renaming them would invalidate
existing checkpoints.
"""

from dataclasses import asdict, dataclass
import math

import torch
from torch import nn
from torch.nn import functional as f_nn

from celfi.schema import BLOCKS, DIMENSIONS, OTHER, SLOTS, TOTAL, schema

#: Fusion mechanisms the descriptor interface supports. CelFi uses the first.
PRIMARY = ("joint_transformer_no_cross", "bidirectional_cross_attention", "gated_cross_attention")
#: Single-modality diagnostic heads. Registered, never used by CelFi.
DIAGNOSTIC = ("molecular_only_mlp", "descriptor_only_mlp", "late_concatenation_mlp")
#: Inherited single-stream frontend dimensions, kept for checkpoint compatibility.
ENCODER_DIMS = {"peptideclm": 512, "esm2": 1280}
#: Default residue-branch widths.
DEFAULT_BRANCH = {"local_bottleneck": 32, "film_bottleneck": 32, "dropout": .1,
                  "upstream_layers": 1, "upstream_feedforward": 512}
#: Checkpoint format string. Saved checkpoints are matched against this.
VARIANT = "cpp1708_local_global_auxiliary_v1"
#: Residue stream key.
KEY = "esmc_300m"


# --------------------------------------------------------------- core fusion


@dataclass(frozen=True)
class CePFiV1Config:
    """Fusion-core dimensions. CelFi overrides `molecular_dim` to the width."""

    molecular_dim: int = 512
    descriptor_dim: int = 32
    width: int = 128
    heads: int = 4
    transformer_layers: int = 2
    feedforward_dim: int = 512
    classifier_width: int = 64
    dropout: float = 0.1
    name: str = "CePFi"
    version: str = "v1"

    def __post_init__(self):
        sizes = (self.molecular_dim, self.descriptor_dim, self.width, self.heads,
                 self.transformer_layers, self.feedforward_dim, self.classifier_width)
        if any(not isinstance(n, int) or isinstance(n, bool) or n <= 0 for n in sizes):
            raise ValueError("Model dimensions must be positive integers")
        if self.width % self.heads:
            raise ValueError("Fusion width must be divisible by attention heads")
        if not 0 <= self.dropout < 1:
            raise ValueError("Dropout must be in [0, 1)")
        if (self.name, self.version) != ("CePFi", "v1"):
            raise ValueError("This implementation is CePFi v1")


class DescriptorTokenizer(nn.Module):
    """Feature-identity plus scalar-value and missingness embeddings."""

    def __init__(self, features, width):
        super().__init__()
        self.identity = nn.Parameter(torch.empty(features, width))
        self.value = nn.Parameter(torch.empty(features, width))
        self.missing = nn.Parameter(torch.empty(features, width))
        for parameter in self.parameters():
            nn.init.normal_(parameter, std=0.02)

    def forward(self, values, missing):
        return (self.identity.unsqueeze(0)
                + values.unsqueeze(-1) * self.value.unsqueeze(0)
                + missing.unsqueeze(-1).to(values.dtype) * self.missing.unsqueeze(0))


@dataclass
class CePFiOutput:
    logits: torch.Tensor
    fused: torch.Tensor
    molecular_to_descriptor: torch.Tensor | None = None
    descriptor_to_molecular: torch.Tensor | None = None


class CePFiV1(nn.Module):
    """The fusion core: cross-attention blocks, modality/CLS tokens, Transformer, head.

    CelFi uses the norms, modality embeddings, CLS token, Transformer encoder
    and classifier. The two cross-attention blocks belong to other mechanisms
    and stay unused under `joint_transformer_no_cross`.
    """

    def __init__(self, config=None):
        super().__init__()
        self.config = config or CePFiV1Config()
        c = self.config
        self.molecular_projection = nn.Linear(c.molecular_dim, c.width)
        self.descriptor_tokenizer = DescriptorTokenizer(c.descriptor_dim, c.width)
        self.molecular_attends_descriptors = nn.MultiheadAttention(
            c.width, c.heads, dropout=c.dropout, batch_first=True)
        self.descriptors_attend_molecular = nn.MultiheadAttention(
            c.width, c.heads, dropout=c.dropout, batch_first=True)
        self.molecular_norm = nn.LayerNorm(c.width)
        self.descriptor_norm = nn.LayerNorm(c.width)
        self.dropout = nn.Dropout(c.dropout)
        self.modality = nn.Parameter(torch.empty(2, c.width))
        self.cls = nn.Parameter(torch.empty(1, 1, c.width))
        nn.init.normal_(self.modality, std=0.02)
        nn.init.normal_(self.cls, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=c.width, nhead=c.heads, dim_feedforward=c.feedforward_dim,
            dropout=c.dropout, activation="gelu", batch_first=True, norm_first=False)
        self.fusion = nn.TransformerEncoder(
            layer, num_layers=c.transformer_layers, enable_nested_tensor=False)
        # Cloned encoder layers should not start with identical learned weights.
        for block in self.fusion.layers:
            nn.init.xavier_uniform_(block.self_attn.in_proj_weight)
            for linear in (block.self_attn.out_proj, block.linear1, block.linear2):
                nn.init.xavier_uniform_(linear.weight)
                nn.init.zeros_(linear.bias)
        self.classifier = nn.Sequential(
            nn.Linear(c.width, c.classifier_width), nn.GELU(), nn.Dropout(c.dropout),
            nn.Linear(c.classifier_width, 1))

    def config_dict(self):
        return asdict(self.config)


# ------------------------------------------------------- inherited frontend


class BaseStreamModel(nn.Module):
    """The original two-encoder frontend, kept so checkpoints stay loadable.

    CelFi's descriptor interface holds one of these as `base` and uses its
    `fusion` core; its own `projections` are superseded by the registry-wide
    bank in `MultiStreamModel` and receive no data.
    """

    def __init__(self, active=("peptideclm",), descriptor_indices=tuple(range(32)), config=None):
        super().__init__()
        if not active or len(set(active)) != len(active) or any(k not in ENCODER_DIMS for k in active):
            raise ValueError("Invalid encoder streams")
        if len(set(descriptor_indices)) != len(descriptor_indices) or any(
                i not in range(32) for i in descriptor_indices):
            raise ValueError("Invalid descriptor mask")
        self.active = tuple(k for k in ENCODER_DIMS if k in active)
        self.fusion = CePFiV1(config or CePFiV1Config(molecular_dim=128))
        if self.fusion.config.molecular_dim != self.fusion.config.width or self.fusion.config.descriptor_dim != 32:
            raise ValueError("Fusion expects projected tokens and the fixed 32 schema")
        self.fusion.molecular_projection = nn.Identity()
        width = self.fusion.config.width
        # Always initialize both, in the same order, for paired-seed comparisons.
        self.projections = nn.ModuleDict({k: nn.Linear(dim, width) for k, dim in ENCODER_DIMS.items()})
        self.encoder_identity = nn.Parameter(torch.empty(2, width))
        nn.init.normal_(self.encoder_identity, std=.02)
        mask = torch.zeros(32, dtype=torch.bool)
        mask[list(descriptor_indices)] = True
        self.register_buffer("descriptor_mask", mask)


# --------------------------------------------- descriptor block interface


class Block32FusionModel(nn.Module):
    """The block32 descriptor interface: 32 tokens, one slot per literature block."""

    def __init__(self, spec, config=None):
        super().__init__()
        if spec['mechanism'] not in PRIMARY + DIAGNOSTIC:
            raise ValueError('Unknown mechanism')
        if spec['layout'] not in ('block32_v1', 'legacy_32_scalar_tokens'):
            raise ValueError('Unknown descriptor layout')
        ix = spec['active_indices']
        if len(set(ix)) != len(ix) or any(type(i) is not int or i not in range(TOTAL) for i in ix):
            raise ValueError('Invalid descriptor mask')
        self.spec = dict(spec)
        self.base = BaseStreamModel(('peptideclm',), tuple(range(32)), config or CePFiV1Config(molecular_dim=128))
        c = self.base.fusion.config
        d = c.width
        # Every condition instantiates the same modules in the same order.
        self.block_projections = nn.ModuleDict({
            'reference_other11': nn.Linear(11, d, bias=False),
            **{k: nn.Linear(n, d, bias=False) for k, n in zip(BLOCKS, DIMENSIONS)}})
        for projection in self.block_projections.values():
            nn.init.normal_(projection.weight, std=.02 / math.sqrt(projection.in_features))
        self.gate = nn.Sequential(nn.Linear(2 * d, c.classifier_width), nn.GELU(),
                                  nn.Linear(c.classifier_width, 2))
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

        def head(input_dim):
            return nn.Sequential(nn.Linear(input_dim, d), nn.GELU(), nn.Dropout(c.dropout),
                                 nn.Linear(d, c.classifier_width), nn.GELU(), nn.Dropout(c.dropout),
                                 nn.Linear(c.classifier_width, 1))

        self.heads = nn.ModuleDict({k: head(2 * d if k == 'late_concatenation_mlp' else d)
                                    for k in DIAGNOSTIC})
        mask = torch.zeros(TOTAL, dtype=torch.bool)
        mask[ix] = True
        self.register_buffer('feature_mask', mask)
        scalar_mask = torch.zeros(32, dtype=torch.bool)
        scalar_mask[list(range(20)) + [28]] = True
        self.register_buffer('scalar_mask', scalar_mask, persistent=False)

    @property
    def core(self):
        return self.base.fusion

    def descriptor_tokens(self, values, missing):
        """32 descriptor tokens; each active block adds its projection to its slot."""
        if values.ndim != 2 or values.shape[1] != TOTAL or missing.shape != values.shape or missing.dtype != torch.bool:
            raise ValueError(f'Expected raw descriptor/missingness arrays [batch,{TOTAL}]')
        values = values.masked_fill(~self.feature_mask, 0)
        missing = missing & self.feature_mask
        if not torch.isfinite(values).all():
            raise ValueError('Non-finite active descriptors')
        tokenizer = self.core.descriptor_tokenizer
        if self.spec['layout'] == 'legacy_32_scalar_tokens':
            return tokenizer(values[:, :32], missing[:, :32])
        tokens = tokenizer(values[:, :32].masked_fill(~self.scalar_mask, 0),
                           missing[:, :32] & self.scalar_mask)
        spans = schema()[1]
        selections = {'reference_other11': (20, list(OTHER)),
                      **{k: (SLOTS[k], list(range(*spans[k]))) for k in BLOCKS}}
        active = set(self.spec['active_indices'])
        for key, (slot, indices) in selections.items():
            if not active.intersection(indices):
                continue
            if not set(indices) <= active:
                raise ValueError('Partial descriptor block not allowed')
            contribution = self.block_projections[key](values[:, indices])
            flag = missing[:, indices].any(1).to(values.dtype)
            tokens[:, slot] = tokens[:, slot] + contribution + flag[:, None] * tokenizer.missing[slot]
        return tokens

    @staticmethod
    def mean_molecular(m, valid):
        return m.masked_fill(~valid.unsqueeze(-1), 0).sum(1) / valid.sum(1, keepdim=True)

    def gates(self, m, d, valid):
        return self.gate(torch.cat((self.mean_molecular(m, valid), d.mean(1)), 1)).sigmoid()

    def fuse_tokens(self, m, d, valid):
        """Token-level fusion for the non-local mechanisms."""
        method = self.spec['mechanism']
        core = self.core
        if method in DIAGNOSTIC:
            if method == 'molecular_only_mlp':
                fused = self.mean_molecular(m, valid)
            elif method == 'descriptor_only_mlp':
                fused = d.mean(1)
            else:
                fused = torch.cat((self.mean_molecular(m, valid), d.mean(1)), 1)
            return CePFiOutput(self.heads[method](fused).squeeze(-1), fused)
        if method != 'joint_transformer_no_cross':
            md, _ = core.molecular_attends_descriptors(m, d, d, need_weights=False)
            dm, _ = core.descriptors_attend_molecular(d, m, m, key_padding_mask=~valid, need_weights=False)
            if method == 'gated_cross_attention':
                gates = self.gates(m, d, valid)
                md = md * gates[:, 0, None, None]
                dm = dm * gates[:, 1, None, None]
            u = core.molecular_norm(m + core.dropout(md)) + core.modality[0]
            v = core.descriptor_norm(d + core.dropout(dm)) + core.modality[1]
        else:
            u = core.molecular_norm(m) + core.modality[0]
            v = core.descriptor_norm(d) + core.modality[1]
        u = u.masked_fill(~valid.unsqueeze(-1), 0)
        combined = torch.cat((core.cls.expand(len(m), -1, -1), u, v), 1)
        mask = torch.cat((torch.ones(len(m), 1, dtype=torch.bool, device=m.device), valid,
                          torch.ones(len(m), 32, dtype=torch.bool, device=m.device)), 1)
        fused = core.fusion(combined, src_key_padding_mask=~mask)[:, 0]
        return CePFiOutput(core.classifier(fused).squeeze(-1), fused)

    def specification(self):
        condition = {**self.spec, 'active_indices': self.feature_mask.nonzero().flatten().tolist()}
        return {'variant': 'block32_fusion_v1', 'condition': condition, 'config': asdict(self.core.config)}

    def parameter_counts(self):
        def count(module):
            return sum(p.numel() for p in module.parameters())

        c = self.core
        w = c.config.width
        method = self.spec['mechanism']
        active = set(self.spec['active_indices'])
        molecular = 0 if method == 'descriptor_only_mlp' else count(self.base.projections['peptideclm']) + w
        descriptor = 0
        if method != 'molecular_only_mlp':
            descriptor = 32 * w
            if self.spec['layout'] == 'legacy_32_scalar_tokens':
                descriptor += 2 * len(active.intersection(range(32))) * w
            else:
                scalar = len(active.intersection((*range(20), 28)))
                descriptor += 2 * scalar * w
                if active.intersection(OTHER):
                    descriptor += count(self.block_projections['reference_other11']) + w
                for key, (start, end) in schema()[1].items():
                    if active.intersection(range(start, end)):
                        descriptor += count(self.block_projections[key]) + w
        if method in DIAGNOSTIC:
            remainder = count(self.heads[method])
        else:
            remainder = (count(c.molecular_norm) + count(c.descriptor_norm) + c.modality.numel()
                         + c.cls.numel() + count(c.fusion) + count(c.classifier))
            if method != 'joint_transformer_no_cross':
                remainder += count(c.molecular_attends_descriptors) + count(c.descriptors_attend_molecular)
            if method == 'gated_cross_attention':
                remainder += count(self.gate)
        return {'registered': count(self),
                'active_parameter_upper_bound': molecular + descriptor + remainder,
                'active_molecular_frontend': molecular, 'active_descriptor_frontend': descriptor,
                'active_raw_coordinates': len(active)}


# ----------------------------------------------------- registry-wide streams


class MultiStreamModel(Block32FusionModel):
    """Replaces the single-stream frontend with one projection per registered encoder.

    All registered encoders get a projection, in registry order, for every
    configuration; only the active ones receive data. CelFi activates
    `esmc_300m` alone.
    """

    def __init__(self, spec, registry_order, dimensions, config=None):
        if spec.get("mechanism") not in PRIMARY:
            raise ValueError("Only primary fusion mechanisms are supported here")
        if spec.get("layout") != "block32_v1":
            raise ValueError("The block32 descriptor layout is fixed")
        registry_order = tuple(registry_order)
        if (not registry_order or len(set(registry_order)) != len(registry_order)
                or set(dimensions) != set(registry_order)
                or any(not isinstance(dimensions[k], int) or dimensions[k] <= 0 for k in registry_order)):
            raise ValueError("Invalid frozen encoder registry")
        active = tuple(k for k in registry_order if k in set(spec.get("active_streams", ())))
        if not 1 <= len(active) <= 2 or len(active) != len(set(spec["active_streams"])):
            raise ValueError("A configuration activates one or two registered encoders")
        super().__init__(spec, config)
        self.registry_order = registry_order
        self.dimensions = {k: int(dimensions[k]) for k in registry_order}
        self.active_streams = active
        width = self.core.config.width
        # Built after the inherited modules, in registry order, for every arm alike.
        self.stream_projections = nn.ModuleDict(
            {k: nn.Linear(self.dimensions[k], width) for k in registry_order})
        self.stream_identity = nn.Parameter(torch.empty(len(registry_order), width))
        nn.init.normal_(self.stream_identity, std=.02)

    def project_streams(self, streams, valid):
        if set(streams) != set(self.active_streams) or set(valid) != set(self.active_streams):
            raise ValueError("Exactly the active encoder streams must be supplied")
        projected, masks = [], []
        for index, key in enumerate(self.registry_order):
            if key not in self.active_streams:
                continue
            tokens, mask = streams[key], valid[key]
            if (tokens.ndim != 3 or tokens.shape[-1] != self.dimensions[key]
                    or mask.shape != tokens.shape[:2] or mask.dtype != torch.bool):
                raise ValueError(f"Encoder input/mask mismatch for {key}")
            if not mask.any(1).all() or not torch.isfinite(tokens[mask]).all():
                raise ValueError("Every active encoder needs finite nonempty content tokens")
            tokens = tokens.masked_fill(~mask.unsqueeze(-1), 0)
            value = self.stream_projections[key](tokens) + self.stream_identity[index]
            projected.append(value.masked_fill(~mask.unsqueeze(-1), 0))
            masks.append(mask)
        return torch.cat(projected, 1), torch.cat(masks, 1)

    def forward(self, streams, descriptors, valid, missing=None):
        molecular, mask = self.project_streams(streams, valid)
        if descriptors.shape[0] != molecular.shape[0] or descriptors.dtype != molecular.dtype:
            raise ValueError("Descriptor batch/dtype mismatch")
        missing = torch.zeros_like(descriptors, dtype=torch.bool) if missing is None else missing
        if any(t.device != molecular.device for t in (descriptors, missing, mask)):
            raise ValueError("Input devices differ")
        return self.fuse_tokens(molecular, self.descriptor_tokens(descriptors, missing), mask)

    def specification(self):
        inherited = super().specification()
        return {"variant": "combined_winners_v1",
                "condition": {**inherited["condition"], "active_streams": list(self.active_streams)},
                "registry_order": list(self.registry_order), "dimensions": dict(self.dimensions),
                "config": asdict(self.core.config)}

    def parameter_counts(self):
        counts = super().parameter_counts()
        width = self.core.config.width
        active = sum(p.numel() for k in self.active_streams for p in self.stream_projections[k].parameters())
        active += len(self.active_streams) * width
        inherited_frontend = counts.pop("active_molecular_frontend")
        total = counts["active_parameter_upper_bound"] - inherited_frontend + active
        return {**counts, "registered": sum(p.numel() for p in self.parameters()),
                "active_parameter_upper_bound": total, "active_encoder_frontend": active,
                "inactive_inherited_single_stream_frontend": inherited_frontend,
                "active_streams": list(self.active_streams)}


# ------------------------------------------- site A: descriptor-to-residue FiLM


class DescriptorFilmModel(MultiStreamModel):
    """Identity-initialized FiLM from pooled descriptor tokens onto residue states.

    The conditioner's last layer starts at zero, so the model starts as the
    unconditioned one and any modulation is learned.
    """

    def __init__(self, spec, registry_order, dimensions, config=None):
        if type(spec.get("film")) is not bool:
            raise ValueError("Explicit boolean FiLM flag required")
        if spec.get("mechanism") not in ("gated_cross_attention", "joint_transformer_no_cross"):
            raise ValueError("Only the two prespecified cross-attention levels are allowed")
        super().__init__(spec, registry_order, dimensions, config)
        width = self.core.config.width
        # Every arm constructs this last, preserving paired inherited weights and RNG.
        self.conditioner = nn.Sequential(nn.Linear(width, 32), nn.GELU(), nn.Linear(32, 2 * width))
        nn.init.zeros_(self.conditioner[-1].weight)
        nn.init.zeros_(self.conditioner[-1].bias)

    def modulation(self, descriptors):
        return self.conditioner(descriptors.mean(1)).chunk(2, dim=-1)

    def fuse_tokens(self, m, d, valid):
        if not self.spec["film"]:
            return super().fuse_tokens(m, d, valid)
        core = self.core
        delta, beta = self.modulation(d)
        if self.spec["mechanism"] == "gated_cross_attention":
            md, _ = core.molecular_attends_descriptors(m, d, d, need_weights=False)
            dm, _ = core.descriptors_attend_molecular(d, m, m, key_padding_mask=~valid, need_weights=False)
            gates = self.gates(m, d, valid)
            u = core.molecular_norm(m + core.dropout(md * gates[:, 0, None, None]))
            v = core.descriptor_norm(d + core.dropout(dm * gates[:, 1, None, None])) + core.modality[1]
        else:
            u = core.molecular_norm(m)
            v = core.descriptor_norm(d) + core.modality[1]
        u = ((1 + delta[:, None]) * u + beta[:, None] + core.modality[0])
        u = u.masked_fill(~valid.unsqueeze(-1), 0)
        combined = torch.cat((core.cls.expand(len(m), -1, -1), u, v), 1)
        mask = torch.cat((torch.ones(len(m), 1, dtype=torch.bool, device=m.device), valid,
                          torch.ones(len(m), 32, dtype=torch.bool, device=m.device)), 1)
        fused = core.fusion(combined, src_key_padding_mask=~mask)[:, 0]
        return CePFiOutput(core.classifier(fused).squeeze(-1), fused)

    def specification(self):
        return {**super().specification(), "variant": "descriptor_film_v1", "film_bottleneck": 32}

    def parameter_counts(self):
        counts = super().parameter_counts()
        n = sum(p.numel() for p in self.conditioner.parameters())
        active = n if self.spec["film"] else 0
        return {**counts, "registered": sum(p.numel() for p in self.parameters()),
                "active_parameter_upper_bound": counts["active_parameter_upper_bound"] + active,
                "active_film_parameters": active, "inactive_film_parameters": n - active}

    @torch.inference_mode()
    def modulation_diagnostics(self, values, missing, device):
        """Site-A gain and shift statistics over a set of descriptor rows."""
        if not self.spec["film"]:
            return {"enabled": False}
        chunks = []
        self.eval()
        for start in range(0, len(values), 32):
            d = self.descriptor_tokens(torch.as_tensor(values[start:start + 32], device=device),
                                       torch.as_tensor(missing[start:start + 32], device=device))
            delta, beta = self.modulation(d)
            chunks.append(torch.cat((delta, beta), -1).cpu())
        delta, beta = torch.cat(chunks).chunk(2, -1)
        return {"enabled": True, "delta_gamma_rms": delta.square().mean().sqrt().item(),
                "beta_rms": beta.square().mean().sqrt().item(),
                "gamma_min": (1 + delta).min().item(), "gamma_max": (1 + delta).max().item()}


# ------------------------------------------------------- residue-local branch


def clear_padding(tokens, valid):
    if tokens.ndim != 3 or valid.shape != tokens.shape[:2] or valid.dtype != torch.bool:
        raise ValueError("Expected nonempty residue tokens and boolean validity mask")
    return tokens.masked_fill(~valid.unsqueeze(-1), 0)


def masked_mean(tokens, valid):
    if not valid.any(1).all():
        raise ValueError("Masked pooling requires at least one residue per example")
    return clear_padding(tokens, valid).sum(1) / valid.sum(1, keepdim=True)


def _count(module):
    return sum(p.numel() for p in module.parameters())


class ResidueBlock(nn.Module):
    """Depthwise residue CNN. Kernel 1 reads only the center of the kernel-3 bank."""

    def __init__(self, width, bottleneck=32, dropout=.1):
        super().__init__()
        self.bottleneck = bottleneck
        self.input_norm = nn.LayerNorm(width)
        self.input_projection = nn.Linear(width, bottleneck)
        self.depthwise = nn.Conv1d(bottleneck, bottleneck, 3, groups=bottleneck)
        self.output_projection = nn.Linear(bottleneck, width)
        self.output_norm = nn.LayerNorm(width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, tokens, valid, kernel):
        if type(kernel) is not int or kernel not in (1, 3):
            raise ValueError("Only kernels 1 and 3 are prespecified")
        if not valid.any(1).all():
            raise ValueError("Local blocks require nonempty sequences")
        value = clear_padding(self.input_norm(clear_padding(tokens, valid)), valid)
        value = clear_padding(f_nn.gelu(self.input_projection(value)), valid)
        weight = self.depthwise.weight if kernel == 3 else self.depthwise.weight[:, :, 1:2]
        value = f_nn.conv1d(value.transpose(1, 2), weight, self.depthwise.bias,
                            padding=kernel // 2, groups=self.bottleneck).transpose(1, 2)
        value = clear_padding(f_nn.gelu(value), valid)
        value = self.output_norm(self.output_projection(value))
        return clear_padding(self.dropout(value), valid)

    def active_parameters(self, kernel):
        return _count(self) - (2 * self.bottleneck if kernel == 1 else 0)


class GlobalLocalFiLM(nn.Module):
    """Site B: the global summary conditions pooled or per-residue local features."""

    def __init__(self, width, bottleneck=32):
        super().__init__()
        self.width = width
        self.conditioner = nn.Sequential(nn.Linear(width, bottleneck), nn.GELU(),
                                         nn.Linear(bottleneck, 2 * width))
        nn.init.zeros_(self.conditioner[-1].weight)
        nn.init.zeros_(self.conditioner[-1].bias)

    def forward(self, local, global_summary, mode, valid=None):
        if mode not in ("off", "scale_shift", "shift_only"):
            raise ValueError("Invalid global/local FiLM mode")
        if (local.ndim not in (2, 3) or local.shape[-1] != self.width
                or global_summary.shape != (len(local), self.width)):
            raise ValueError("Global/local feature shape mismatch")
        if local.ndim == 3:
            if valid is None:
                raise ValueError("Token-wise FiLM requires a residue mask")
            local = clear_padding(local, valid)
        if mode == "off":
            return local
        delta, beta = self.conditioner(global_summary).chunk(2, -1)
        if mode == "shift_only":
            delta = torch.zeros_like(delta)
        if local.ndim == 3:
            delta, beta = delta[:, None], beta[:, None]
        result = (1 + delta) * local + beta
        return clear_padding(result, valid) if local.ndim == 3 else result

    def active_parameters(self, mode):
        if mode == "off":
            return 0
        n = _count(self)
        if mode == "shift_only":
            n -= self.width * (self.conditioner[-1].in_features + 1)
        return n


class LocalBranchModel(DescriptorFilmModel):
    """Adds the residue CNN, site-B FiLM and the merge back into the CLS summary."""

    def __init__(self, spec, registry_order, dimensions, config=None, branch_config=None):
        if (spec.get("film") is not True or spec.get("mechanism") != "joint_transformer_no_cross"
                or spec.get("active_streams") != ["esmc_300m"]):
            raise ValueError("CelFi fixes the adopted frontend and descriptor FiLM")
        branch = dict(DEFAULT_BRANCH if branch_config is None else branch_config)
        if (set(branch) != set(DEFAULT_BRANCH)
                or any(type(branch[k]) is not int or branch[k] <= 0 for k in
                       ("local_bottleneck", "film_bottleneck", "upstream_layers", "upstream_feedforward"))
                or not 0 <= branch["dropout"] < 1):
            raise ValueError("Invalid branch configuration")
        super().__init__(spec, registry_order, dimensions, config)
        self.branch_config = branch
        width = self.core.config.width
        # Construct all optional modules in the same order for every arm.
        self.local_block = ResidueBlock(width, branch["local_bottleneck"], branch["dropout"])
        self.global_local_film = GlobalLocalFiLM(width, branch["film_bottleneck"])
        self.local_merge = nn.Linear(width, width, bias=False)
        nn.init.normal_(self.local_merge.weight, std=.02)

    def joint_tokens(self, residues, descriptors, valid):
        """The same site-A operations, retaining the sequence instead of selecting CLS."""
        core = self.core
        delta, beta = self.modulation(descriptors)
        peptide = ((1 + delta[:, None]) * core.molecular_norm(residues)
                   + beta[:, None] + core.modality[0])
        peptide = clear_padding(peptide, valid)
        descriptor = core.descriptor_norm(descriptors) + core.modality[1]
        combined = torch.cat((core.cls.expand(len(residues), -1, -1), peptide, descriptor), 1)
        mask = torch.cat((torch.ones(len(residues), 1, dtype=torch.bool, device=residues.device),
                          valid, torch.ones(len(residues), 32, dtype=torch.bool,
                                            device=residues.device)), 1)
        return core.fusion(combined, src_key_padding_mask=~mask)

    def classify(self, representation):
        return CePFiOutput(self.core.classifier(representation).squeeze(-1), representation)

    def specification(self):
        return {**super().specification(), "variant": self.VARIANT,
                "branch_config": dict(self.branch_config)}

    def branch_counts(self):
        kernel, mode = self.spec["kernel"], self.spec["global_local_film"]
        return {"active_local_block": self.local_block.active_parameters(kernel) if kernel else 0,
                "active_global_local_film": self.global_local_film.active_parameters(mode),
                "active_local_merge": self.local_merge.weight.numel() if kernel else 0}

    def parameter_counts(self):
        parent = super().parameter_counts()
        branches = self.branch_counts()
        return {**parent, **branches, "registered": sum(p.numel() for p in self.parameters()),
                "active_parameter_upper_bound": parent["active_parameter_upper_bound"] + sum(branches.values())}


class PostJointLocalModel(LocalBranchModel):
    """The adopted topology: the residue CNN reads the joint Transformer's outputs."""

    VARIANT = "post_transformer_local_v1"

    def __init__(self, spec, registry_order, dimensions, config=None, branch_config=None):
        if (spec.get("placement") != "post_joint" or type(spec.get("kernel")) is not int
                or spec.get("kernel") not in (0, 1, 3)
                or spec.get("sequence_transformer") is not False
                or spec.get("global_local_film") not in ("off", "scale_shift", "shift_only")
                or (not spec["kernel"] and spec["global_local_film"] != "off")):
            raise ValueError("Invalid post-Transformer condition")
        super().__init__(spec, registry_order, dimensions, config, branch_config)

    def fuse_tokens(self, m, d, valid):
        if not self.spec["kernel"]:
            return super().fuse_tokens(m, d, valid)
        joint = self.joint_tokens(m, d, valid)
        global_summary = joint[:, 0]
        # Exclude both CLS and all descriptor tokens. Padding is cleared inside the block.
        residues = joint[:, 1:1 + m.shape[1]]
        local = masked_mean(self.local_block(residues, valid, self.spec["kernel"]), valid)
        local = self.global_local_film(local, global_summary, self.spec["global_local_film"])
        return self.classify(global_summary + self.local_merge(local))


# ------------------------------------------------------------------- CelFi


class AuxiliaryMixin:
    """Optional auxiliary pooled token. CelFi sets `auxiliary="none"`.

    The adapter and modality embedding are still constructed, under a forked
    RNG so that the inherited weights are identical whether or not the
    auxiliary token is enabled.
    """

    VARIANT = VARIANT

    def __init__(self, spec, registry_order, dimensions, config=None, branch_config=None):
        super().__init__(spec, registry_order, dimensions, config, branch_config)
        self.base_parameter_counts = super().parameter_counts()
        self.auxiliary = spec["auxiliary"]
        if self.auxiliary not in ("none", "esm2", "peptideclm"):
            raise ValueError("Unknown auxiliary encoder")
        if self.auxiliary != "none":
            self.active_streams = (*self.active_streams, self.auxiliary)
        width = self.core.config.width
        # Restore the inherited CPU RNG exactly after constructing optional modules.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(torch.initial_seed() ^ 1708)
            self.auxiliary_adapter = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, width))
            self.auxiliary_modality = nn.Parameter(torch.empty(width))
            nn.init.normal_(self.auxiliary_modality, std=.02)

    def specification(self):
        return {**super().specification(), "variant": VARIANT, "condition": self.spec}

    @classmethod
    def from_specification(cls, obj):
        if obj["variant"] != VARIANT:
            raise ValueError("Wrong checkpoint variant")
        return cls(obj["condition"], obj["registry_order"], obj["dimensions"],
                   CePFiV1Config(**obj["config"]), obj["branch_config"])

    def parameter_counts(self):
        counts = self.base_parameter_counts
        extra = 0 if self.auxiliary == "none" else (
            sum(p.numel() for p in self.auxiliary_adapter.parameters()) + self.auxiliary_modality.numel()
        )
        return {**counts, "registered": sum(p.numel() for p in self.parameters()),
                "active_auxiliary": extra, "active_streams": list(self.active_streams),
                "active_parameter_upper_bound": counts["active_parameter_upper_bound"] + extra}

    def forward(self, streams, descriptors, valid, missing=None):
        if self.auxiliary == "none":
            return super().forward(streams, descriptors, valid, missing)
        if set(streams) != set(self.active_streams) or set(valid) != set(self.active_streams):
            raise ValueError("Encoder streams differ from the frozen arm")
        tokens, mask = streams[KEY], valid[KEY]
        if (tokens.ndim != 3 or tokens.shape[-1] != self.dimensions[KEY]
                or mask.shape != tokens.shape[:2] or mask.dtype != torch.bool
                or not mask.any(1).all() or not torch.isfinite(tokens[mask]).all()):
            raise ValueError("Invalid residue input")
        raw_aux = streams[self.auxiliary]
        if (raw_aux.shape != (len(tokens), 1, 512) or not valid[self.auxiliary].all()
                or not torch.isfinite(raw_aux).all()):
            raise ValueError("Expected one finite auxiliary token per peptide")
        residues = self.stream_projections[KEY](clear_padding(tokens, mask))
        residues = clear_padding(residues + self.stream_identity[self.registry_order.index(KEY)], mask)
        missing = torch.zeros_like(descriptors, dtype=torch.bool) if missing is None else missing
        d = self.descriptor_tokens(descriptors, missing)
        aux = self.auxiliary_adapter(raw_aux) + self.auxiliary_modality
        if self.spec["placement"] == "pre_descriptor":
            residues = self.prepare_residues(residues, mask)
        joint = self.joint_with_auxiliary(residues, d, mask, aux)
        summary = joint[:, 0]
        if self.spec["placement"] == "post_joint" and self.spec["kernel"]:
            local_tokens = joint[:, 1:1 + mask.shape[1]]
            local = masked_mean(self.local_block(local_tokens, mask, self.spec["kernel"]), mask)
            local = self.global_local_film(local, summary, self.spec["global_local_film"])
            summary = summary + self.local_merge(local)
        return self.classify(summary)

    def joint_with_auxiliary(self, residues, descriptors, mask, aux):
        core = self.core
        delta, beta = self.modulation(descriptors)
        peptide = (1 + delta[:, None]) * core.molecular_norm(residues) + beta[:, None] + core.modality[0]
        peptide = clear_padding(peptide, mask)
        desc = core.descriptor_norm(descriptors) + core.modality[1]
        combined = torch.cat((core.cls.expand(len(residues), -1, -1), peptide, desc, aux), 1)
        mask = torch.cat((torch.ones_like(mask[:, :1]), mask,
                          torch.ones_like(combined[:, -33:, 0], dtype=torch.bool)), 1)
        return core.fusion(combined, src_key_padding_mask=~mask)


class CelFiModel(AuxiliaryMixin, PostJointLocalModel):
    """The manuscript's model: `post_cnn3_film__aac20_cksaap_ctdc_qso`."""
