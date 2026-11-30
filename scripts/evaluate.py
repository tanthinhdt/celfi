#!/usr/bin/env python3
"""Score the frozen refits on the CPP1708 test set, exactly once.

Reads `scoring_plan.json`, loads each frozen refit, verifies it against its own
saved evidence, and predicts the test records in a single pass per refit. The
threshold and duration come from the development stage and are not touched
here. Results are reported on both published targets:

* the **full** 174-record test set, and
* the **156-record subset** that excludes records whose sequence also appears in
  the project's historical development pool.

Metrics are given at the development-selected threshold and at a fixed 0.5,
with whole-group bootstrap 95% intervals for the primary refit. The intervals
condition on the fixed refits, so they describe test-sampling variability, not
variability over retraining.

    python3 scripts/evaluate.py --run runs/development

The script refuses to overwrite an existing `test_scores/` directory: scoring
the same frozen refits again is a repeated test use and should be a deliberate
act, not an accident.
"""

import argparse
import csv
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from celfi import config as C  # noqa: E402
from celfi.bootstrap import group_intervals  # noqa: E402
from celfi.data import identity, load_inputs, write_json  # noqa: E402
from celfi.metrics import all_metrics  # noqa: E402
from celfi.model import CelFiModel  # noqa: E402
from celfi.training import load, predict  # noqa: E402

FIELDS = ("record_id", "label", "group_id", "absent_from_our_development_pool")
SUBSET = "historical_overlap_excluded"


def targets(rows):
    absent = np.array([r["absent_from_our_development_pool"] == "1" for r in rows])
    return {"full": np.ones(len(rows), dtype=bool), SUBSET: absent}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True, help="run directory from train.py")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--draws", type=int, default=C.BOOTSTRAP["draws"])
    args = parser.parse_args()
    run, device = args.run, args.device

    frozen = json.loads((run / "scoring_plan.json").read_text())
    if frozen["selection"] != identity(run / "selection.json"):
        raise ValueError("The development selection changed after the plan was frozen")
    threshold = frozen["threshold"]
    output = run / "test_scores"
    if output.exists():
        raise FileExistsError(f"{output} exists: these refits have already scored the test set")

    models = {}
    for seed, expected in frozen["refits"].items():
        folder = run / "refits" / seed
        if identity(folder / "evidence.json") != expected:
            raise ValueError(f"Frozen refit evidence changed for seed {seed}")
        proof = json.loads((folder / "evidence.json").read_text())
        model, scaler, metadata = load(folder / "checkpoint.pt", CelFiModel, device)
        if (any(proof[k] != value for k, value in metadata.items())
                or metadata["refit"]["validation_indices"]
                or metadata["threshold"] != threshold
                or metadata["epochs"] != frozen["epochs"]):
            raise ValueError(f"Checkpoint for seed {seed} differs from its frozen evidence")
        models[seed] = (model, scaler)
    print(f"verified {len(models)} frozen refits at threshold {threshold:.2f}")

    rows, matrix, _, streams, inputs = load_inputs("test")
    labels = np.array([int(r["label"]) for r in rows])
    groups = np.array([r["group_id"] for r in rows])
    masks = targets(rows)
    probabilities, predictions = {}, []
    for seed, (model, scaler) in models.items():
        p = predict(model, scaler, streams, matrix, np.arange(len(rows)), device)
        if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
            raise ValueError(f"Invalid test probabilities for seed {seed}")
        probabilities[seed] = p
        predictions.extend({"seed": seed, **{k: row[k] for k in FIELDS}, "probability": float(v)}
                           for row, v in zip(rows, p))

    primary = str(C.PRIMARY_SEED)
    if primary not in probabilities:
        raise ValueError(
            f"The primary seed {primary} is not among this run's refits "
            f"({', '.join(sorted(probabilities))}); refit it before scoring.")
    report = {"arm": C.ARM, "threshold": threshold, "epochs": frozen["epochs"],
              "primary_seed": C.PRIMARY_SEED, "inputs": inputs,
              "scoring_passes_per_refit": 1, "targets": {}, "robustness": {},
              "caveat": ("Previously scored CPP1708 published test set. The threshold was frozen "
                         "on grouped development out-of-fold predictions. Negative-label "
                         "provenance in this benchmark is unspecified. Intervals condition on "
                         "the fixed refits and carry no multiplicity adjustment.")}
    for name, mask in masks.items():
        y, p, g = labels[mask], probabilities[primary][mask], groups[mask]
        report["targets"][name] = {
            "records": int(mask.sum()), "positive": int(y.sum()),
            "at_selected_threshold": all_metrics(y, p, threshold),
            "at_0_5": all_metrics(y, p, .5),
            "intervals": group_intervals(y, g, p, threshold, draws=args.draws,
                                         seed=C.BOOTSTRAP["seed"])}
    for seed, p in probabilities.items():
        report["robustness"][seed] = {
            name: all_metrics(labels[mask], p[mask], threshold) for name, mask in masks.items()}

    with tempfile.TemporaryDirectory(prefix=".scoring_", dir=run) as temp:
        stage = Path(temp) / "complete"
        stage.mkdir()
        with (stage / "predictions.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, ("seed", *FIELDS, "probability"), lineterminator="\r\n")
            writer.writeheader()
            writer.writerows(predictions)
        write_json(stage / "report.json",
                   {**report, "predictions": identity(stage / "predictions.csv")})
        stage.rename(output)

    for name, block in report["targets"].items():
        selected, fixed = block["at_selected_threshold"], block["at_0_5"]
        ci = block["intervals"]
        print(f"\n{name} ({block['records']} records, {block['positive']} positive)")
        print(f"  AUROC {selected['auroc']:.4f}  95% CI "
              f"[{ci['auroc']['interval'][0]:.4f}, {ci['auroc']['interval'][1]:.4f}]")
        print(f"  MCC   {selected['mcc']:.4f}  95% CI "
              f"[{ci['mcc']['interval'][0]:.4f}, {ci['mcc']['interval'][1]:.4f}]"
              f"   (MCC at 0.5: {fixed['mcc']:.4f})")
        print(f"  accuracy {selected['accuracy']:.4f}  sensitivity {selected['sensitivity']:.4f}  "
              f"specificity {selected['specificity']:.4f}")
    print(f"\nwrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
