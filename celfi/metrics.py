"""Exact evaluation metrics and the project threshold rule (numpy only).

AUROC is Mann-Whitney U with mid-ranks, average precision is the step-wise
sum, and `select_threshold` maximizes mean fold MCC over the 0.01..0.99 grid
with the project tie rule: ties favour the threshold nearest 0.5, then the
smaller value.
"""

from __future__ import annotations

import math

import numpy as np


# ----------------------------------------------------------------- metrics


def auroc(y, score) -> float:
    """Mann-Whitney U with mid-ranks for ties."""
    y = np.asarray(y)
    score = np.asarray(score, dtype=float)
    pos, neg = int((y == 1).sum()), int((y == 0).sum())
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score), dtype=float)
    sorted_scores = score[order]
    i = 0
    while i < len(sorted_scores):
        j = i
        while j + 1 < len(sorted_scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2.0) / (pos * neg))


def average_precision(y, score) -> float:
    """Step-wise AP: sum over thresholds of (recall increase) * precision."""
    y = np.asarray(y)
    score = np.asarray(score, dtype=float)
    total_pos = int((y == 1).sum())
    if total_pos == 0:
        return float("nan")
    order = np.argsort(-score, kind="mergesort")
    y_sorted = y[order]
    s_sorted = score[order]
    tp = fp = 0
    prev_recall = 0.0
    ap = 0.0
    i = 0
    while i < len(y_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        block = y_sorted[i:j + 1]
        tp += int((block == 1).sum())
        fp += int((block == 0).sum())
        recall = tp / total_pos
        precision = tp / (tp + fp)
        ap += (recall - prev_recall) * precision
        prev_recall = recall
        i = j + 1
    return float(ap)


def confusion(y, prob, threshold):
    y = np.asarray(y)
    pred = (np.asarray(prob, dtype=float) >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    return tp, tn, fp, fn


def mcc_from_confusion(tp, tn, fp, fn) -> float:
    denom = math.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    if denom == 0.0:
        return 0.0
    return (tp * tn - fp * fn) / denom


def threshold_metrics(y, prob, threshold) -> dict:
    tp, tn, fp, fn = confusion(y, prob, threshold)
    n = tp + tn + fp + fn
    return {
        "threshold": round(float(threshold), 2),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "mcc": mcc_from_confusion(tp, tn, fp, fn),
        "accuracy": (tp + tn) / n if n else float("nan"),
        "sensitivity": tp / (tp + fn) if (tp + fn) else float("nan"),
        "specificity": tn / (tn + fp) if (tn + fp) else float("nan"),
    }


def all_metrics(y, prob, threshold) -> dict:
    out = threshold_metrics(y, prob, threshold)
    out["auroc"] = auroc(y, prob)
    out["average_precision"] = average_precision(y, prob)
    out["n"] = len(y)
    out["positive"] = int(np.asarray(y).sum())
    out["negative"] = int(len(y) - np.asarray(y).sum())
    return out


THRESHOLD_GRID = [round(0.01 * k, 2) for k in range(1, 100)]


def select_threshold(fold_labels, fold_probs):
    """Maximize mean fold MCC; ties favor nearest 0.5, then the smaller value."""
    best = None
    curve = []
    for t in THRESHOLD_GRID:
        per_fold = [mcc_from_confusion(*confusion(y, p, t))
                    for y, p in zip(fold_labels, fold_probs)]
        mean_mcc = float(np.mean(per_fold))
        curve.append({"threshold": t, "mean_fold_mcc": mean_mcc,
                      "per_fold_mcc": [round(v, 6) for v in per_fold]})
        key = (-mean_mcc, abs(t - 0.5), t)
        if best is None or key < best[0]:
            best = (key, t, mean_mcc)
    return best[1], best[2], curve
