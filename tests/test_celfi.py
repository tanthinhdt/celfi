"""Checks that the released code reproduces the published descriptor schema,
metric rules, architecture sizes and saved development selection.

Run with `python3 -m pytest tests -q`. Tests that need the rebuilt split or the
reference tables skip themselves when those are absent, so the suite is useful
immediately after cloning and more thorough once the pipeline has been set up.
"""

import csv
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from celfi import config as C  # noqa: E402
from celfi.metrics import all_metrics, auroc, mcc_from_confusion, select_threshold  # noqa: E402
from celfi.splits import grouped_inner_split  # noqa: E402

RESULTS = ROOT / "results" / "cpp1708"


def tables_present():
    directory = Path(__import__("os").environ.get(
        "CELFI_REFERENCE_TABLES", ROOT / "celfi" / "reference_tables"))
    return (directory / "Grantham.txt").is_file() and (directory / "Schneider-Wrede.txt").is_file()


needs_tables = pytest.mark.skipif(
    not tables_present(), reason="run scripts/fetch_reference_tables.py first")


# ----------------------------------------------------------- descriptor schema


@needs_tables
def test_schema_has_the_published_layout():
    from celfi.schema import TOTAL, schema

    names, spans = schema()
    assert TOTAL == 2683
    assert len(names) == len(set(names)) == 2683
    assert spans["qso"] == (44, 92)
    assert spans["cksaap"] == (892, 2492)
    assert spans["ctdc"] == (2592, 2631)


@needs_tables
def test_celfi_activates_1707_columns():
    from celfi.schema import active_indices

    indices = active_indices("aac20", ("cksaap", "ctdc", "qso"))
    assert len(indices) == 1707
    assert indices[:20] == list(range(20))
    assert C.spec()["active_indices"] == indices


@needs_tables
def test_descriptor_row_is_finite_and_sized():
    from celfi.schema import TOTAL, values

    row = values("GRKKRRQRRRPQ")
    assert row.shape == (TOTAL,)
    assert np.isfinite(row).all()
    # Reserved blocks are never computed.
    assert row[2631:2683].sum() == 0.0


@needs_tables
@pytest.mark.parametrize("sequence", ["GRKKRRQ", "x" * 10, "GRKKRRQRRRPQ" * 10])
def test_bad_sequences_are_refused(sequence):
    from celfi.schema import canonical

    if sequence == "GRKKRRQ":
        assert canonical(sequence) == sequence  # 7 residues is inside 5..50
    else:
        with pytest.raises(ValueError):
            canonical(sequence)


# ------------------------------------------------------------------- metrics


def test_auroc_matches_a_hand_computed_case():
    assert auroc([0, 0, 1, 1], [0.1, 0.2, 0.3, 0.4]) == 1.0
    assert auroc([0, 0, 1, 1], [0.4, 0.3, 0.2, 0.1]) == 0.0
    # Ties get mid-ranks.
    assert auroc([0, 1], [0.5, 0.5]) == 0.5


def test_mcc_edge_cases():
    assert mcc_from_confusion(5, 5, 0, 0) == 1.0
    # Every prediction wrong.
    assert mcc_from_confusion(0, 0, 5, 5) == -1.0
    # A degenerate confusion matrix (nothing predicted negative) scores 0.0,
    # not NaN: the denominator vanishes.
    assert mcc_from_confusion(5, 0, 5, 0) == 0.0
    assert mcc_from_confusion(0, 5, 0, 5) == 0.0


def test_threshold_rule_prefers_the_value_nearest_half_on_ties():
    labels = [np.array([0, 1]), np.array([0, 1])]
    scores = [np.array([0.0, 1.0]), np.array([0.0, 1.0])]
    threshold, mean_mcc, curve = select_threshold(labels, scores)
    assert mean_mcc == 1.0
    assert threshold == 0.5
    assert len(curve) == 99


def test_saved_development_selection_reproduces():
    """The released metric code must reproduce the published selection exactly."""
    saved = json.loads((RESULTS / "selection.json").read_text())
    rows = list(csv.DictReader((RESULTS / "development_oof.csv").open(newline="")))
    assert len(rows) == 1607
    y = np.array([int(r["label"]) for r in rows])
    p = np.array([float(r["probability"]) for r in rows])
    folds = np.array([int(r["fold"]) for r in rows])

    aucs = [auroc(y[folds == k], p[folds == k]) for k in range(5)]
    assert aucs == pytest.approx(saved["fold_auroc"], abs=0)
    assert float(np.mean(aucs)) == pytest.approx(saved["mean_fold_auroc"], abs=0)

    threshold, mean_mcc, _ = select_threshold([y[folds == k] for k in range(5)],
                                              [p[folds == k] for k in range(5)])
    assert threshold == saved["threshold"] == 0.43
    assert mean_mcc == saved["mean_fold_mcc"]

    metrics = all_metrics(y, p, threshold)
    for key in ("auroc", "average_precision", "mcc", "accuracy", "sensitivity", "specificity"):
        assert metrics[key] == pytest.approx(saved["at_selected_threshold"][key], abs=1e-12)


def test_saved_test_metrics_reproduce():
    """Published test metrics must follow from the saved per-record predictions."""
    predictions = list(csv.DictReader((RESULTS / "test_scores" / "predictions.csv").open(newline="")))
    rows = [r for r in predictions if r["seed"] == str(C.PRIMARY_SEED)]
    assert len(rows) == 174
    y = np.array([int(r["label"]) for r in rows])
    p = np.array([float(r["probability"]) for r in rows])
    metrics = all_metrics(y, p, 0.43)

    published = next(r for r in csv.DictReader((RESULTS / "test_report" / "metrics.csv").open(newline=""))
                     if r["seed"] == str(C.PRIMARY_SEED)
                     and r["track"] == "published_test_full"
                     and r["threshold_policy"] == "dev_fold_mean_mcc")
    for key in ("auroc", "mcc", "accuracy", "sensitivity", "specificity"):
        assert metrics[key] == pytest.approx(float(published[key]), abs=1e-12)
    for key in ("tp", "tn", "fp", "fn"):
        assert metrics[key] == int(published[key])


# -------------------------------------------------------------- partitioning


def test_grouped_inner_split_keeps_groups_whole_and_is_deterministic():
    rng = np.random.default_rng(0)
    groups = np.array([f"g{i // 4}" for i in range(200)])
    labels = np.array([int(g[1:]) % 2 for g in groups])
    mask = grouped_inner_split(groups, labels, seed=11, fraction=0.2)
    assert mask.sum() > 0
    for group in np.unique(groups):
        assert len(set(mask[groups == group])) == 1
    again = grouped_inner_split(groups, labels, seed=11, fraction=0.2)
    assert (mask == again).all()
    assert set(labels[mask]) == {0, 1}
    del rng


# -------------------------------------------------------------- architecture


@needs_tables
def test_model_sizes_and_reproducible_initialization():
    import torch

    from celfi.training import seed_everything

    seed_everything(11)
    first = C.build_model()
    seed_everything(11)
    second = C.build_model()
    a, b = first.state_dict(), second.state_dict()
    assert list(a) == list(b)
    assert all(torch.equal(a[k], b[k]) for k in a)

    counts = first.parameter_counts()
    assert counts["registered"] == 1_813_542
    assert counts["active_parameter_upper_bound"] == 804_961
    assert counts["active_raw_coordinates"] == 1707
    assert counts["active_streams"] == ["esmc_300m"]
    assert counts["active_auxiliary"] == 0
    assert first.VARIANT == "cpp1708_local_global_auxiliary_v1"


@needs_tables
def test_forward_pass_shapes_and_masking():
    import torch

    from celfi.training import seed_everything

    seed_everything(11)
    model = C.build_model().eval()
    n, length = 3, 12
    tokens = torch.randn(n, length, C.DIMENSIONS[C.KEY])
    mask = torch.ones(n, length, dtype=torch.bool)
    mask[1, 7:] = False
    descriptors = torch.randn(n, 2683)
    with torch.inference_mode():
        out = model({C.KEY: tokens}, descriptors, {C.KEY: mask})
    assert out.logits.shape == (n,)
    assert out.fused.shape == (n, C.MODEL["width"])
    assert torch.isfinite(out.logits).all()

    # Padding must not change a prediction: pad row 1 further and rescore.
    longer = torch.cat([tokens, torch.randn(n, 5, C.DIMENSIONS[C.KEY])], 1)
    longer_mask = torch.cat([mask, torch.zeros(n, 5, dtype=torch.bool)], 1)
    with torch.inference_mode():
        padded = model({C.KEY: longer}, descriptors, {C.KEY: longer_mask})
    assert torch.allclose(out.logits, padded.logits, atol=1e-5)


@needs_tables
def test_configuration_is_frozen():
    spec = C.spec()
    assert spec["mechanism"] == "joint_transformer_no_cross"
    assert spec["layout"] == "block32_v1"
    assert (spec["kernel"], spec["global_local_film"]) == (3, "scale_shift")
    assert spec["film"] is True and spec["auxiliary"] == "none"
    assert C.SEEDS == (11, 22, 33, 44, 55) and C.PRIMARY_SEED == 11
    assert C.TRAIN["batch_size"] == 32 and C.TRAIN["learning_rate"] == 0.001
    assert C.ARM == "post_cnn3_film__aac20_cksaap_ctdc_qso"


# ---------------------------------------------------------------- split data


def test_split_manifest_declares_the_published_counts():
    manifest = json.loads((ROOT / "data" / "cpp1708" / "manifest.json").read_text())
    assert manifest["development"]["records"] == 1607
    assert manifest["test"]["records"] == 174
    assert manifest["targets"]["test_absent_from_our_pool"]["records"] == 156
    assert manifest["identity_cutoff"] == 0.8


def test_record_index_is_consistent_with_the_manifest():
    for partition, expected in (("development", 1607), ("test", 174)):
        rows = list(csv.DictReader(
            (ROOT / "data" / "cpp1708" / f"{partition}_index.csv").open(newline="")))
        assert len(rows) == expected
        assert len({r["record_id"] for r in rows}) == expected
        assert all(len(r["sequence_sha256"]) == 64 for r in rows)
        assert all(5 <= int(r["length"]) <= 50 for r in rows)
        assert all(r["label"] in ("0", "1") for r in rows)
    development = list(csv.DictReader(
        (ROOT / "data" / "cpp1708" / "development_index.csv").open(newline="")))
    folds = {}
    for row in development:
        assert folds.setdefault(row["group_id"], row["fold"]) == row["fold"]


@pytest.mark.skipif(not (ROOT / "data" / "cpp1708" / "development.csv").is_file(),
                    reason="run scripts/rebuild_dataset.py first")
def test_rebuilt_split_loads_and_verifies():
    from celfi.data import load_split

    rows, manifest = load_split("development")
    assert len(rows) == 1607
    assert sum(int(r["label"]) for r in rows) == manifest["development"]["positive"]
    test, _ = load_split("test")
    assert len(test) == 174
