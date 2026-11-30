"""The frozen 2,683-column descriptor schema and CelFi's active-column mask.

The matrix is label-free and partition-free: every value is a pure function of
one sequence, so a single cache is shared by all folds. Columns 0..31 are the
reference descriptors of `celfi.descriptors`; the remaining columns are the
literature blocks below, in this exact order. Two blocks (`paac`, `apaac`) are
reserved names that are never computed, so their columns stay zero; they are
kept because the published column layout -- and therefore every saved
checkpoint's descriptor interface -- depends on their positions.

CelFi activates AAC20 (columns 0..19) plus the CKSAAP, CTDC and QSO blocks:
1,707 of the 2,683 columns.
"""

from functools import lru_cache

import numpy as np

from celfi import features as F
from celfi.descriptors import DESCRIPTOR_NAMES, extract_reference32

#: Blocks that are actually computed, in column order.
PRIMARY = ("charge_density", "mlcpp_pcp10", "qso", "dpc", "dde", "cksaap", "cksaagp", "ctdc")
#: Column widths for every block, computed and reserved alike.
DIMENSIONS = (2, 10, 48, 400, 400, 1600, 100, 39, 24, 28)
#: All block names, including the two reserved ones.
BLOCKS = (*PRIMARY, "paac", "apaac")
#: Descriptor token slot that carries each block's projected contribution.
SLOTS = dict(zip(BLOCKS, (21, 22, 23, 24, 25, 26, 27, 29, 30, 31)))
#: Reference columns that the `reference_other11` projection covers.
OTHER = (20, 21, 22, 23, 24, 25, 26, 27, 29, 30, 31)
#: Total descriptor columns.
TOTAL = 2683


def canonical(sequence):
    if not isinstance(sequence, str) or not 5 <= len(sequence) <= 50 or any(a not in F.AA for a in sequence):
        raise ValueError("Expected canonical 20-AA sequence of length 5..50")
    return sequence


def calculate(block, sequence, reference=None):
    """One block's named values for one sequence."""
    sequence = canonical(sequence)
    if block == "charge_density":
        reference = extract_reference32(sequence) if reference is None else reference
        return {"reference_ph7_per_residue": float(reference[23]) / len(sequence),
                "signed_kr_de_per_residue": (sequence.count('K') + sequence.count('R')
                                             - sequence.count('D') - sequence.count('E')) / len(sequence)}
    if block == "mlcpp_pcp10":
        return F.pcp_mlcpp(sequence)
    if block not in PRIMARY:
        raise ValueError("Reserved blocks are never extracted")
    return getattr(F, block)(sequence)


@lru_cache(maxsize=1)
def schema():
    """The 2,683 column names and each block's half-open column span."""
    names = list(DESCRIPTOR_NAMES)
    spans = {}
    for block, dim in zip(BLOCKS, DIMENSIONS):
        start = len(names)
        keys = list(calculate(block, F.AA)) if block in PRIMARY else [
            f"reserved_uncomputed_{i}" for i in range(dim)]
        if len(keys) != dim:
            raise ValueError(f"Wrong feature dimension: {block}")
        names.extend(f"{block}::{key}" for key in keys)
        spans[block] = (start, start + dim)
    if len(names) != TOTAL or len(set(names)) != TOTAL:
        raise ValueError("Wrong/duplicate feature schema")
    return tuple(names), spans


def values(sequence, reference=None):
    """The full 2,683-column descriptor row for one sequence."""
    sequence = canonical(sequence)
    reference = extract_reference32(sequence) if reference is None else np.asarray(reference, dtype=np.float64)
    if reference.shape != (32,) or not np.isfinite(reference).all():
        raise ValueError("Invalid reference32")
    names, spans = schema()
    out = np.zeros(TOTAL, dtype=np.float64)
    out[:32] = reference
    for block in PRIMARY:
        data = calculate(block, sequence, reference)
        start, end = spans[block]
        if tuple(f"{block}::{key}" for key in data) != names[start:end]:
            raise ValueError("Descriptor column order changed")
        out[start:end] = list(data.values())
    if not np.isfinite(out).all():
        raise ValueError("Non-finite raw descriptor")
    return out


def active_indices(base, blocks=()):
    """Sorted active column indices for a descriptor configuration."""
    indices = list(range(20)) if base in ('aac20', 'aac20_entropy') else []
    if base == 'aac20_entropy':
        indices.append(28)
    _, spans = schema()
    for block in blocks:
        indices.extend(OTHER if block == 'reference_other11' else range(*spans[block]))
    return sorted(set(indices))
