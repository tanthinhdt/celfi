"""Extract frozen ESM-C 300M residue states and store them as an immutable cache.

The encoder is never fine-tuned and never sees a label, a fold or a pooled
statistic: these states are a pure function of each sequence, so one cache
serves every fold and both partitions. BOS and EOS are stripped, leaving
exactly one state per residue, stored as float32.

The architecture comes from the vendor module, but the weights are loaded from
a local file whose sha256 is checked against `config.ENCODER`, so the bytes
behind every state are the published ones. Truncation is refused rather than
silently applied.
"""

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from celfi.config import ENCODER, KEY


def weights_path(explicit=None):
    """Locate the ESM-C weight file: argument, then `CELFI_ESMC_WEIGHTS`."""
    candidate = explicit or os.environ.get("CELFI_ESMC_WEIGHTS")
    if not candidate:
        raise RuntimeError(
            "Set CELFI_ESMC_WEIGHTS (or pass --weights) to the ESM-C 300M checkpoint. "
            f"Download {ENCODER['weights_file']} from {ENCODER['model']} at revision "
            f"{ENCODER['revision']}. License: {ENCODER['license']}.")
    path = Path(candidate)
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def verify_weights(path):
    """Refuse weights whose bytes are not the pinned ones."""
    with open(path, "rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != ENCODER["weights_sha256"]:
        raise ValueError(
            f"{path} has sha256 {digest}, expected {ENCODER['weights_sha256']}. "
            "These are not the pinned ESM-C 300M weights.")
    return digest


def load_encoder(weights, device="cpu"):
    """The pinned ESM-C 300M backbone in eval mode, with gradients disabled."""
    import torch
    from esm.models.esmc import ESMC
    from esm.tokenization import get_esmc_model_tokenizers

    verify_weights(weights)
    arch, tokenizer = ENCODER["architecture"], get_esmc_model_tokenizers()
    with torch.device(device):
        model = ESMC(d_model=arch["d_model"], n_heads=arch["n_heads"], n_layers=arch["n_layers"],
                     tokenizer=tokenizer, use_flash_attn=False).eval()
    try:
        state = torch.load(weights, map_location=device, weights_only=True)
    except Exception as error:  # noqa: BLE001 - never fall back to arbitrary code
        raise ValueError(f"ESM-C weights are not a plain tensor state dict: {weights} ({error})") from error
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False), tokenizer


def encode(records, weights, device="cpu"):
    """One float32 array of residue states per record, BOS/EOS excluded."""
    import torch

    model, tokenizer = load_encoder(weights, device)
    arrays = []
    with torch.inference_mode():
        for record in records:
            ids = tokenizer(record["sequence"], add_special_tokens=True, return_tensors="pt")["input_ids"]
            if ids.shape[0] != 1 or ids.shape[1] != len(record["sequence"]) + 2:
                raise ValueError("ESM-C tokenization is not BOS + residues + EOS")
            if (ids == tokenizer.unk_token_id).any():
                raise ValueError(f"Unknown residue token in {record['record_id']}")
            hidden = model(sequence_tokens=ids.to(device)).embeddings.cpu().float()
            if hidden.shape != (1, ids.shape[1], ENCODER["dimension"]):
                raise ValueError(f"Unexpected ESM-C state shape {tuple(hidden.shape)}")
            arrays.append(hidden[0, 1:-1].numpy().copy())
    if any(len(a) != len(r["sequence"]) for a, r in zip(arrays, records)):
        raise ValueError("Residue counts do not match the sequences")
    return arrays


def publish(directory, records, arrays, extra=None):
    """Write the packed, self-describing cache. Refuses to overwrite one."""
    from celfi.data import identity

    directory = Path(directory)
    if directory.exists():
        raise FileExistsError(f"{directory} exists; frozen caches are immutable")
    directory.mkdir(parents=True)
    counts = [len(a) for a in arrays]
    stored = [{"record_id": r["record_id"], "sequence": r["sequence"]} for r in records]
    (directory / "inputs.json").write_text(json.dumps(stored, indent=2) + "\n")
    np.save(directory / "tokens.npy", np.concatenate(arrays).astype(np.float32, copy=False))
    np.save(directory / "offsets.npy", np.cumsum([0, *counts], dtype=np.int64))
    files = {name: identity(directory / name)
             for name in ("inputs.json", "tokens.npy", "offsets.npy")}
    manifest = {"schema_version": 1, "encoder_key": KEY, "model": ENCODER["model"],
                "revision": ENCODER["revision"], "dimension": ENCODER["dimension"],
                "layer": ENCODER["layer"], "pooling": ENCODER["pooling"],
                "kind": "content_tokens", "dtype": "float32", "truncation": "reject",
                "input_contract": "canonical_residue_sequence_v1",
                "special_tokens": "BOS/EOS and padding excluded from the stored content tokens",
                "weights_sha256": ENCODER["weights_sha256"], "license": ENCODER["license"],
                "records": len(records), "shape": [sum(counts), ENCODER["dimension"]],
                "token_counts": {"total": sum(counts), "min": min(counts), "max": max(counts)},
                "fits_labels_or_pools": False, "files": files, **(extra or {})}
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
