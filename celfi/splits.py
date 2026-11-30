"""Grouped partitioning. Similarity groups are never split across a boundary.

A group is a cluster of sequences at >= 0.80 local Smith-Waterman identity
(normalized by the longer sequence), with same-residue homopolymers merged.
Both functions keep whole groups together, so no near-duplicate sequence can
sit on both sides of a fold or inner-validation boundary.
"""

from collections import Counter, defaultdict

import numpy as np

#: Fraction of a fitting partition held out for early stopping.
INNER_VALIDATION_FRACTION = 0.2


def grouped_inner_split(groups, labels, seed, fraction=INNER_VALIDATION_FRACTION):
    """Hold out whole groups from a fitting partition as inner validation.

    Groups, not records, are assigned, so no similarity group is split across
    the inner boundary. Each class's groups are shuffled and consumed
    independently, so the inner split carries both classes at roughly the
    partition's own class balance however the groups fall.

    The frozen development split contains no mixed-label group; a group that
    somehow carried both labels is assigned by its majority label, and the
    returned mask is still a union of whole groups.

    Deterministic given `seed`. Returns a boolean mask over the input rows,
    True for inner validation.
    """
    groups = np.asarray(groups, dtype=object)
    labels = np.asarray(labels, dtype=int)
    if len(groups) != len(labels):
        raise ValueError("groups and labels must have the same length")
    if not 0.0 < fraction < 1.0:
        raise ValueError(f"fraction must be in (0, 1), got {fraction}")

    members = defaultdict(list)
    for index, group in enumerate(groups):
        members[group].append(index)

    by_class = defaultdict(list)
    for group, indices in members.items():
        majority = Counter(labels[i] for i in indices).most_common(1)[0][0]
        by_class[majority].append(group)

    rng = np.random.default_rng(seed)
    mask = np.zeros(len(groups), dtype=bool)
    for label in sorted(by_class):
        candidates = sorted(by_class[label])
        rng.shuffle(candidates)
        target = fraction * sum(len(members[g]) for g in candidates)
        taken = 0
        for group in candidates:
            if taken >= target:
                break
            mask[members[group]] = True
            taken += len(members[group])
    return mask


def grouped_folds(groups, labels, folds=5, seed=20261122):
    """Assign whole similarity groups to outer folds, balanced on size and class.

    This is the rule that produced the frozen `fold` column of the published
    development table; `scripts/rebuild_dataset.py` reuses it and verifies the
    result against the recorded manifest hash.
    """
    groups, labels = np.asarray(groups), np.asarray(labels)
    assignment = np.full(len(groups), -1, dtype=int)
    rng = np.random.default_rng(seed)
    unique = list(rng.permutation(np.unique(groups)))
    sizes = {g: int((groups == g).sum()) for g in unique}
    positives = {g: int(labels[groups == g].sum()) for g in unique}
    held = {k: 0 for k in range(folds)}
    held_positive = {k: 0 for k in range(folds)}
    for group in sorted(unique, key=lambda g: (-sizes[g], -positives[g], str(g))):
        fold = min(range(folds), key=lambda k: (held[k], held_positive[k], k))
        assignment[groups == group] = fold
        held[fold] += sizes[group]
        held_positive[fold] += positives[group]
    if (assignment < 0).any():
        raise ValueError("Fold assignment left records unplaced")
    for fold in range(folds):
        mask = assignment == fold
        if not mask.any() or set(np.unique(labels[mask]).tolist()) != {0, 1}:
            raise ValueError(f"Fold {fold} lacks a class")
    for group in np.unique(groups):
        if len(set(assignment[groups == group].tolist())) != 1:
            raise ValueError(f"Group {group} straddles folds")
    return assignment
