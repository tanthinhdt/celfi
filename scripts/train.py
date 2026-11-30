#!/usr/bin/env python3
"""Fit CelFi on the CPP1708 development pool, then freeze the scoring plan.

Three stages, in this order:

1. **Duration selection.** For each of the five grouped outer folds, hold out
   whole similarity groups from the fitting part (seed `11 + fold`, 20%) and
   select the epoch count by inner BCE; then refit on the whole outer fitting
   set for that many epochs and predict the held-out fold.
2. **Threshold selection.** Pool the out-of-fold predictions and pick the one
   threshold that maximizes mean fold MCC over 0.01..0.99, with the project tie
   rule. Nothing after this point may change it.
3. **Full refits.** Refit from scratch on all 1,607 development records for the
   median of the five selected durations: seed 11 is primary, seeds 22/33/44/55
   are robustness refits, and all five share the selected threshold.

Every checkpoint is saved, reloaded and re-predicted; the maximum replay
difference is recorded and a difference above the tolerance aborts the run. The
test set is not read anywhere in this script.

    python3 scripts/train.py --device cuda --output runs/my_run
"""

import argparse
import csv
import json
from pathlib import Path
import platform
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from celfi import config as C  # noqa: E402
from celfi.data import identity, load_inputs, write_json  # noqa: E402
from celfi.metrics import all_metrics, auroc, select_threshold  # noqa: E402
from celfi.model import CelFiModel  # noqa: E402
from celfi.splits import grouped_inner_split  # noqa: E402
from celfi.training import fit_partition, load, predict, save  # noqa: E402

#: Largest acceptable save/reload prediction difference.
TOLERANCE = 2e-6


def runtime(device):
    return {"python": sys.version, "torch": str(torch.__version__), "numpy": np.__version__,
            "host": platform.node(), "device": device,
            "gpu": torch.cuda.get_device_name(device) if str(device).startswith("cuda") else None}


def replay(model, scaler, matrix, streams, indices, checkpoint, metadata, device):
    """Reload a just-saved checkpoint and confirm it predicts the same values."""
    expected = predict(model, scaler, streams, matrix, indices, device)
    saved, saved_scaler, provenance = load(checkpoint, CelFiModel, device)
    if provenance != metadata or saved.parameter_counts() != model.parameter_counts():
        raise ValueError("Checkpoint provenance or parameter-count replay differs")
    observed = predict(saved, saved_scaler, streams, matrix, indices, device)
    delta = float(np.max(np.abs(expected - observed)))
    if not np.isfinite(observed).all() or delta > TOLERANCE:
        raise ValueError(f"Saved predictions differ by {delta}")
    return observed, delta


def checkpoint(folder, model, scaler, matrix, streams, indices, metadata, device, held=None):
    """Atomically publish one verified checkpoint directory."""
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".fitting_", dir=folder.parent) as temp:
        staging = Path(temp) / "complete"
        staging.mkdir()
        path = staging / "checkpoint.pt"
        save(path, model, scaler, metadata)
        probabilities, error = replay(model, scaler, matrix, streams, indices, path, metadata, device)
        proof = {**metadata, "checkpoint": identity(path), "maximum_replay_error": error,
                 "parameter_counts": model.parameter_counts()}
        if held is not None:
            proof["held"] = [{"record_id": row["record_id"], "label": int(row["label"]),
                              "probability": float(p)} for row, p in zip(held, probabilities)]
        write_json(staging / "evidence.json", proof)
        try:
            staging.rename(folder)
        except OSError as error:
            raise FileExistsError(
                f"{folder} appeared while this fit was running. Another process is "
                f"writing to this run directory; use a separate --output per run. "
                f"Nothing was overwritten.") from error
    return proof


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="cpu", help="cpu or cuda[:N] (default: cpu)")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "development",
                        help="run directory to create")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(C.SEEDS),
                        help=f"full-refit seeds (default: {' '.join(map(str, C.SEEDS))})")
    args = parser.parse_args()
    device, run = args.device, args.output
    run.mkdir(parents=True, exist_ok=True)

    rows, matrix, names, streams, inputs = load_inputs("development")
    labels = np.array([int(r["label"]) for r in rows])
    groups = np.array([r["group_id"] for r in rows])
    folds = np.array([int(r["fold"]) for r in rows])
    train = C.training_config()
    spec = C.spec()
    plan = {"arm": C.ARM, "spec": {**spec, "active_indices": len(spec["active_indices"])},
            "registry_order": list(C.REGISTRY_ORDER), "dimensions": C.DIMENSIONS,
            "model": C.MODEL, "branch_config": C.BRANCH, "train": C.TRAIN,
            "seeds": list(args.seeds), "primary_seed": C.PRIMARY_SEED, "folds": C.FOLDS,
            "inputs": inputs, "runtime": runtime(device), "test_used": False}
    frozen_keys = ("arm", "spec", "registry_order", "dimensions", "model", "branch_config",
                   "train", "primary_seed", "folds", "inputs")
    if (run / "plan.json").is_file():
        previous = json.loads((run / "plan.json").read_text())
        changed = [k for k in frozen_keys
                   if previous.get(k) != json.loads(json.dumps(plan[k]))]
        if changed:
            raise ValueError(
                f"This run directory was started under a different configuration "
                f"({', '.join(changed)} differ). Use a new --output.")
        print("resuming an existing run; its frozen plan still matches")
    else:
        write_json(run / "plan.json", plan)
    print(f"{len(rows)} development records, {int(labels.sum())} positive; "
          f"{len(spec['active_indices'])} active descriptor columns")

    # ---- stage 1: per-fold duration selection
    oof = np.full(len(rows), np.nan)
    epochs, fold_evidence = [], {}
    for fold in range(C.FOLDS):
        folder = run / "development" / f"fold_{fold}"
        outer = np.flatnonzero(folds != fold)
        held = np.flatnonzero(folds == fold)
        if folder.exists():
            proof = json.loads((folder / "evidence.json").read_text())
            print(f"fold {fold}: reusing verified checkpoint "
                  f"({proof['selection']['selected_epochs']} epochs)")
        else:
            started = time.perf_counter()
            inner = grouped_inner_split(groups[outer], labels[outer], seed=11 + fold,
                                        fraction=train.inner_fraction)
            if set(groups[outer[~inner]]) & set(groups[outer[inner]]) or set(groups[outer]) & set(groups[held]):
                raise ValueError("Grouped fitting leakage")
            _, _, selection = fit_partition(streams, matrix, names, labels, outer[~inner],
                                            C.PRIMARY_SEED, C.build_model,
                                            validation=outer[inner], config=train, device=device)
            model, scaler, refit = fit_partition(streams, matrix, names, labels, outer,
                                                 C.PRIMARY_SEED, C.build_model,
                                                 epochs=selection["selected_epochs"],
                                                 config=train, device=device)
            proof = checkpoint(folder, model, scaler, matrix, streams, held,
                               {"arm": C.ARM, "seed": C.PRIMARY_SEED, "fold": fold,
                                "runtime": runtime(device), "selection": selection,
                                "refit": refit, "test_used": False,
                                "elapsed_seconds": time.perf_counter() - started},
                               device, held=[rows[i] for i in held])
            print(f"fold {fold}: {selection['selected_epochs']} epochs, "
                  f"replay error {proof['maximum_replay_error']:.2e}")
        oof[held] = [item["probability"] for item in proof["held"]]
        epochs.append(proof["selection"]["selected_epochs"])
        fold_evidence[f"fold_{fold}"] = identity(folder / "evidence.json")
    if not np.isfinite(oof).all():
        raise ValueError("Incomplete out-of-fold predictions")

    # ---- stage 2: one threshold from the pooled out-of-fold predictions
    fold_labels = [labels[folds == k] for k in range(C.FOLDS)]
    fold_scores = [oof[folds == k] for k in range(C.FOLDS)]
    aucs = [auroc(y, p) for y, p in zip(fold_labels, fold_scores)]
    threshold, mean_mcc, curve = select_threshold(fold_labels, fold_scores)
    full_refit_epochs = int(np.median(epochs))
    selection = {"arm": C.ARM, "fold_auroc": aucs, "mean_fold_auroc": float(np.mean(aucs)),
                 "selected_epochs": epochs, "full_refit_epochs": full_refit_epochs,
                 "threshold": threshold, "mean_fold_mcc": mean_mcc, "threshold_curve": curve,
                 "at_selected_threshold": all_metrics(labels, oof, threshold),
                 "at_0_5": all_metrics(labels, oof, .5), "fold_evidence": fold_evidence}
    if (run / "selection.json").exists():
        if json.loads((run / "selection.json").read_text()) != json.loads(json.dumps(selection)):
            raise ValueError("The recorded development selection changed")
    else:
        write_json(run / "selection.json", selection)
        with (run / "development_oof.csv").open("w", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\r\n")
            writer.writerow(["record_id", "label", "fold", "probability"])
            writer.writerows((r["record_id"], r["label"], r["fold"], format(p, ".17g"))
                             for r, p in zip(rows, oof))
    print(f"\nmean fold AUROC {selection['mean_fold_auroc']:.6f}; threshold {threshold:.2f} "
          f"(mean fold MCC {mean_mcc:.6f}); refit duration {full_refit_epochs} epoch(s)")

    # ---- stage 3: full refits on all development records
    refits = {}
    for seed in args.seeds:
        folder = run / "refits" / str(seed)
        if folder.exists():
            print(f"refit seed {seed}: reusing verified checkpoint")
        else:
            model, scaler, refit = fit_partition(streams, matrix, names, labels,
                                                 np.arange(len(rows)), seed, C.build_model,
                                                 epochs=full_refit_epochs, config=train, device=device)
            proof = checkpoint(folder, model, scaler, matrix, streams, np.arange(len(rows)),
                               {"arm": C.ARM, "seed": seed, "epochs": full_refit_epochs,
                                "threshold": threshold, "runtime": runtime(device),
                                "refit": refit, "test_used": False}, device)
            print(f"refit seed {seed}: replay error {proof['maximum_replay_error']:.2e}")
        refits[str(seed)] = identity(folder / "evidence.json")

    frozen = {"selection": identity(run / "selection.json"), "refits": refits,
              "development_oof": identity(run / "development_oof.csv"),
              "threshold": threshold, "epochs": full_refit_epochs}
    path = run / "scoring_plan.json"
    if path.exists():
        if json.loads(path.read_text()) != json.loads(json.dumps(frozen)):
            raise ValueError("The scoring plan changed after it was frozen")
    else:
        write_json(path, frozen)
    print(f"\nfroze {path}. The threshold and duration are now fixed.\n"
          f"Next: scripts/evaluate.py --run {run}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
