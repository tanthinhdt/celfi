"""The frozen CelFi configuration, exactly as published.

Every number here was fixed before the CPP1708 test set was scored. The arm
name `post_cnn3_film__aac20_cksaap_ctdc_qso` is how this configuration appears
in the research workspace and in the saved evidence under `results/`.
"""

from pathlib import Path

from celfi.model import CePFiV1Config, CelFiModel
from celfi.schema import active_indices
from celfi.training import TrainingConfig

#: Repository root, resolved from this file rather than the working directory.
ROOT = Path(__file__).resolve().parents[1]
#: Benchmark tables and the rebuilt split.
DATA = ROOT / "data" / "cpp1708"
#: Derived caches: descriptors and frozen encoder states.
CACHE = ROOT / "cache"

#: Published arm name for this configuration.
ARM = "post_cnn3_film__aac20_cksaap_ctdc_qso"
#: Descriptor blocks: AAC20 plus three literature blocks.
BLOCKS = ("aac20", "cksaap", "ctdc", "qso")
#: Residue encoder stream key.
KEY = "esmc_300m"
#: Frozen ESM-C 300M identity.
ENCODER = {"model": "EvolutionaryScale/esmc-300m-2024-12",
           "revision": "a19d363f07313a10a64d08a2d6b41376a73df5c8",
           "dimension": 960, "layer": "last_hidden_state", "pooling": "none",
           "weights_file": "data/weights/esmc_300m_2024_12_v0.pth",
           "weights_sha256": "323dff9fbf3fef297a74f4f18b6528e6f2e599b0bcf72b6927516804015becea",
           "architecture": {"d_model": 960, "n_heads": 15, "n_layers": 30},
           "license": "EvolutionaryScale Cambrian Open License; non-commercial research use"}

#: Encoder registry. Every entry gets a projection; CelFi activates `esmc_300m`.
REGISTRY_ORDER = ("pclm2_small", "pclm2_large", "esmc_300m", "esmc_600m")
#: Registered encoder widths.
DIMENSIONS = {"pclm2_small": 512, "pclm2_large": 1024, "esmc_300m": 960, "esmc_600m": 1152}

#: Fusion-core dimensions.
MODEL = {"molecular_dim": 128, "descriptor_dim": 32, "width": 128, "heads": 4,
         "transformer_layers": 2, "feedforward_dim": 512, "classifier_width": 64,
         "dropout": 0.1}
#: Residue-branch widths.
BRANCH = {"local_bottleneck": 32, "film_bottleneck": 32, "dropout": 0.1,
          "upstream_layers": 1, "upstream_feedforward": 512}
#: Optimizer and stopping settings.
TRAIN = {"learning_rate": 0.001, "weight_decay": 0.0001, "batch_size": 32,
         "max_epochs": 100, "patience": 10, "min_delta": 0.0001,
         "gradient_clip": 1.0, "inner_fraction": 0.2}

#: Primary seed, then the four robustness seeds.
SEEDS = (11, 22, 33, 44, 55)
PRIMARY_SEED = SEEDS[0]
#: Outer development folds.
FOLDS = 5
#: Expected split sizes; loaders refuse anything else.
EXPECTED = {"development": 1607, "test": 174, "test_absent": 156}
#: Bootstrap budget for test intervals.
BOOTSTRAP = {"draws": 20000, "seed": 20261128}


def spec():
    """The frozen model condition, including the 1,707 active descriptor columns."""
    indices = active_indices("aac20", ("cksaap", "ctdc", "qso"))
    if len(indices) != 1707:
        raise ValueError("The active descriptor mask changed")
    return {"mechanism": "joint_transformer_no_cross", "layout": "block32_v1",
            "active_streams": [KEY], "film": True, "active_indices": indices,
            "kernel": 3, "global_local_film": "scale_shift",
            "sequence_transformer": False, "placement": "post_joint", "auxiliary": "none"}


def training_config():
    return TrainingConfig(**TRAIN)


def build_model():
    """A freshly initialized CelFi model. Seed before calling to fix the weights."""
    return CelFiModel(spec(), REGISTRY_ORDER, DIMENSIONS, CePFiV1Config(**MODEL), BRANCH)
