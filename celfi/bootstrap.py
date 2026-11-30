"""Whole-group bootstrap intervals for test metrics.

Resampling is over whole similarity groups, not records, so a near-duplicate
cluster is drawn or dropped together and the interval is not narrowed by
within-cluster repetition. Intervals are percentile intervals and condition on
the fixed refits: they describe sampling variability of the test records, not
variability over retraining.
"""

import numpy as np


def prepare(y, p):
    """Pre-sort labels and scores once so many weight vectors can be scored cheaply."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    order = np.argsort(p, kind="stable")
    starts = np.r_[0, 1 + np.flatnonzero(np.diff(p[order]) != 0)]
    return order, starts, y[order]


def weighted_auroc(prepared, weights):
    """Tie-aware weighted AUROC for a batch of weight vectors."""
    order, starts, y = prepared
    w = np.atleast_2d(weights)[:, order]
    pos = np.add.reduceat(w * y, starts, axis=1)
    neg = np.add.reduceat(w * (1.0 - y), starts, axis=1)
    total_pos, total_neg = pos.sum(1), neg.sum(1)
    if not (total_pos > 0).all() or not (total_neg > 0).all():
        raise ValueError("A bootstrap draw lost a class; AUROC is undefined")
    return (pos * (np.cumsum(neg, axis=1) - .5 * neg)).sum(1) / (total_pos * total_neg)


def weighted_mcc(y, p, threshold, weights):
    """Weighted MCC at a fixed threshold. A zero denominator scores 0.0."""
    y = np.asarray(y, dtype=float)
    hit = (np.asarray(p) >= threshold).astype(float)
    w = np.atleast_2d(weights)
    tp = (w * (hit * y)).sum(1)
    fp = (w * (hit * (1.0 - y))).sum(1)
    fn = (w * ((1.0 - hit) * y)).sum(1)
    tn = (w * ((1.0 - hit) * (1.0 - y))).sum(1)
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return np.where(den > 0, (tp * tn - fp * fn) / np.where(den > 0, den, 1.0), 0.0)


def point_metrics(y, p, threshold):
    """AUROC and MCC with unit weights, through the same estimators."""
    ones = np.ones((1, len(y)))
    return {"auroc": float(weighted_auroc(prepare(y, p), ones)[0]),
            "mcc": float(weighted_mcc(y, p, threshold, ones)[0])}


def group_intervals(y, groups, p, threshold, draws=20000, seed=20261128, chunk=2000):
    """Percentile 95% intervals for AUROC and MCC, resampling whole groups."""
    y = np.asarray(y)
    unique, inverse = np.unique(np.asarray(groups), return_inverse=True)
    n_groups = len(unique)
    prepared = prepare(y, p)
    rng = np.random.default_rng(seed)
    auc, mcc = [], []
    for start in range(0, draws, chunk):
        size = min(chunk, draws - start)
        weights = rng.multinomial(n_groups, np.full(n_groups, 1 / n_groups), size=size)[:, inverse]
        auc.append(weighted_auroc(prepared, weights))
        mcc.append(weighted_mcc(y, p, threshold, weights))
    point = point_metrics(y, p, threshold)
    out = {}
    for metric, arrays in (("auroc", auc), ("mcc", mcc)):
        values = np.concatenate(arrays)
        out[metric] = {"point": point[metric],
                       "interval": np.quantile(values, [.025, .975]).tolist()}
    return {**out, "draws": draws, "seed": seed, "groups": int(n_groups),
            "resampling_unit": "whole similarity group"}
