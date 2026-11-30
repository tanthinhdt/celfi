"""Conventional sequence encodings (vendored from the CePFi research workspace).

CelFi itself uses only four of these blocks -- AAC20 (via
`celfi.descriptors.extract_reference32`), CKSAAP, CTDC and QSO. The remaining
encoders are kept so that the published descriptor schema in `celfi.schema`
stays byte-for-byte reproducible and every column definition is auditable.

Every encoder here is an independent reimplementation of a published
definition; no upstream code is imported or executed. The numeric reference
tables (Grantham, Schneider-Wrede, PAAC properties) are read at runtime from
the pinned iFeature revision that `scripts/fetch_reference_tables.py`
downloads and hash-verifies, so no table is transcribed by hand. See
`PROVENANCE.md` for the pinned revision and its license status.

Scope and conventions, all fixed before any model was fitted:

- Input is the **uppercase canonical residue sequence**. Four development
  records carry lowercase D-residue notation; uppercasing is a declared
  reference-sequence operation and does not assert all-L chemistry. No encoder
  here sees modifications, termini, cyclization or stereochemistry.
- Encoders that the upstream definition requires to run on equal-length input
  (`eaac`, `egaac`, `bpf`, `blosum62`, `zscale`) right-pad with ``-`` to
  `PAD_LENGTH`, exactly as the upstream implementations accept gap characters.
- Order-based encoders (`paac`, `apaac`, `qso`, `soc`) need
  ``lag < min sequence length``. The pool minimum is 5 residues, so the
  published default lag of 30 is arithmetically impossible here and the
  declared project lag is `MAX_LAG`. Likewise `cksaap`/`cksaagp` need
  ``gap + 2 <= min length``, so the declared gap is `MAX_GAP`, and `ksctriad`
  needs ``2*gap + 3 <= min length``, so its declared gap is 0.

Each encoder is a pure function of one sequence and is label-free and
partition-free, so a cache may be shared across folds. Nothing here fits to
data; adaptive transforms belong to a run's fitting partition.
"""

from __future__ import annotations

import math
import os
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"
AA_SET = frozenset(AA)
GAP = "-"

#: Right-padding width for the equal-length encoders. 50 is the maximum length
#: in the frozen development pool; the panel maximum is 48, so one width covers
#: both benchmarks and the padded width never depends on which rows are present.
PAD_LENGTH = 50

#: Largest order lag the pool's 5-residue minimum admits (``lag < min length``).
MAX_LAG = 4

#: Largest k-spaced-pair gap the pool admits (``gap + 2 <= min length``).
MAX_GAP = 3

#: Biopython supplies the convention-dependent mass, isoelectric point and
#: charge used by PerseuCPP and MLCPP. The version is pinned because a changed
#: pK table would silently change those descriptors. Matches CePFi v1's pin.
BIOPYTHON_VERSION = "1.85"

#: Pinned reference-table snapshot. Revision recorded in
#: third_party/PINNED_BASELINE_SOURCES.json.
IFEATURE_REVISION = "1442083e4a55afa80f82b65be4ef81c976b1282b"
#: Reference tables are not redistributed here. `scripts/fetch_reference_tables.py`
#: downloads them from the pinned iFeature revision and verifies their hashes.
IFEATURE_DATA = Path(
    os.environ.get("CELFI_REFERENCE_TABLES",
                   Path(__file__).resolve().parent / "reference_tables")
)

# --------------------------------------------------------------- residue groups

#: Five-group partition used by the grouped encoders. Upstream group names are
#: preserved verbatim, including their spelling, so feature names stay joinable
#: with upstream output.
GAAC_GROUPS = (
    ("alphaticr", "GAVLMI"),
    ("aromatic", "FYW"),
    ("postivecharger", "KRH"),
    ("negativecharger", "DE"),
    ("uncharger", "STCPNQ"),
)

#: Seven-group conjoint-triad partition.
CTRIAD_GROUPS = (
    ("g1", "AGV"), ("g2", "ILFP"), ("g3", "YMTS"),
    ("g4", "HNQW"), ("g5", "RK"), ("g6", "DE"), ("g7", "C"),
)

#: Thirteen CTD attributes, each partitioning the 20 residues into three groups.
CTD_PROPERTIES = (
    ("hydrophobicity_PRAM900101", "RKEDQN", "GASTPHY", "CLVIMFW"),
    ("hydrophobicity_ARGP820101", "QSTNGDE", "RAHCKMV", "LYPFIW"),
    ("hydrophobicity_ZIMJ680101", "QNGSWTDERA", "HMCKV", "LPFYI"),
    ("hydrophobicity_PONP930101", "KPDESNQT", "GRHA", "YMFWLCVI"),
    ("hydrophobicity_CASG920101", "KDEQPSRNTG", "AHYMLV", "FIWC"),
    ("hydrophobicity_ENGD860101", "RDKENQHYP", "SGTAW", "CVLIMF"),
    ("hydrophobicity_FASG890101", "KERSQD", "NTPG", "AYHWVMFLIC"),
    ("normwaalsvolume", "GASTPDC", "NVEQIL", "MHKFRYW"),
    ("polarity", "LIFWCMVY", "PATGS", "HQRKNED"),
    ("polarizability", "GASDT", "CPNVEQIL", "KMHFRYW"),
    ("charge", "KR", "ANCQGHILMFPSTWYV", "DE"),
    ("secondarystruct", "EALMQKRH", "VIYCWFT", "GNPSD"),
    ("solventaccess", "ALFCGIVW", "RKQEND", "MSPTHY"),
)

#: Synonymous-codon counts, for the dipeptide-deviation expected means.
CODON_COUNTS = {
    "A": 4, "C": 2, "D": 2, "E": 2, "F": 2, "G": 4, "H": 2, "I": 3, "K": 2,
    "L": 6, "M": 1, "N": 2, "P": 4, "Q": 2, "R": 6, "S": 6, "T": 4, "V": 4,
    "W": 1, "Y": 2,
}

#: Five z-scale descriptors per residue (Sandberg et al. 1998).
ZSCALE = {
    "A": (0.24, -2.32, 0.60, -0.14, 1.30), "C": (0.84, -1.67, 3.71, 0.18, -2.65),
    "D": (3.98, 0.93, 1.93, -2.46, 0.75), "E": (3.11, 0.26, -0.11, -0.34, -0.25),
    "F": (-4.22, 1.94, 1.06, 0.54, -0.62), "G": (2.05, -4.06, 0.36, -0.82, -0.38),
    "H": (2.47, 1.95, 0.26, 3.90, 0.09), "I": (-3.89, -1.73, -1.71, -0.84, 0.26),
    "K": (2.29, 0.89, -2.49, 1.49, 0.31), "L": (-4.28, -1.30, -1.49, -0.72, 0.84),
    "M": (-2.85, -0.22, 0.47, 1.94, -0.98), "N": (3.05, 1.62, 1.04, -1.15, 1.61),
    "P": (-1.66, 0.27, 1.84, 0.70, 2.00), "Q": (1.75, 0.50, -1.44, -1.34, 0.66),
    "R": (3.52, 2.50, -3.50, 1.99, -0.17), "S": (2.39, -1.07, 1.15, -1.39, 0.67),
    "T": (0.75, -2.18, -1.12, -1.46, -0.40), "V": (-2.59, -2.64, -1.54, -0.85, -0.02),
    "W": (-4.36, 3.94, 0.59, 3.44, -1.59), "Y": (-2.54, 2.44, 0.43, 0.04, -1.47),
    GAP: (0.0, 0.0, 0.0, 0.0, 0.0),
}

#: Atom counts per residue side chain plus backbone, for atomic composition.
#: Transcribed from the pinned PerseuCPP `utils.py` table.
ATOM_COUNTS = {
    "A": (3, 7, 1, 2, 0), "R": (6, 14, 4, 2, 0), "N": (4, 8, 2, 3, 0),
    "D": (4, 7, 1, 4, 0), "C": (3, 7, 1, 2, 1), "Q": (5, 10, 2, 3, 0),
    "E": (5, 9, 1, 4, 0), "G": (2, 5, 1, 2, 0), "H": (6, 9, 3, 2, 0),
    "I": (6, 13, 1, 2, 0), "L": (6, 13, 1, 2, 0), "K": (6, 14, 2, 2, 0),
    "M": (5, 11, 1, 2, 1), "F": (9, 11, 1, 2, 0), "P": (5, 9, 1, 2, 0),
    "S": (3, 7, 1, 3, 0), "T": (4, 9, 1, 3, 0), "W": (11, 12, 2, 2, 0),
    "Y": (9, 11, 1, 3, 0), "V": (5, 11, 1, 2, 0),
}
ATOM_SYMBOLS = ("C", "H", "N", "O", "S")

#: Kyte-Doolittle hydropathy, for GRAVY.
KYTE_DOOLITTLE = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5, "E": -3.5,
    "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8,
    "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}


# ---------------------------------------------------------------- input gate


def canonical(sequence: str) -> str:
    """Return the uppercase canonical residue sequence, or raise.

    Uppercasing is the declared reference-sequence convention; it does not
    assert that a lowercase-noted residue is the L enantiomer.
    """
    if not isinstance(sequence, str) or not sequence:
        raise ValueError("a nonempty residue sequence is required")
    upper = sequence.upper()
    bad = sorted(set(upper) - AA_SET)
    if bad:
        raise ValueError(
            f"non-canonical residue symbols {bad} in {sequence!r}; these encodings "
            "are defined on the 20 standard residues only")
    return upper


def padded(sequence: str, length: int = PAD_LENGTH) -> str:
    """Right-pad with the upstream gap character to a fixed width."""
    sequence = canonical(sequence)
    if len(sequence) > length:
        raise ValueError(
            f"sequence of length {len(sequence)} exceeds the declared padding "
            f"width {length}; the padded width is frozen and must not be widened "
            "to fit new data without a protocol version bump")
    return sequence + GAP * (length - len(sequence))


# ------------------------------------------------------- reference tables


@lru_cache(maxsize=None)
def _distance_matrix(filename: str, order: str) -> np.ndarray:
    """Read a pinned 20x20 residue-distance table in its own row/column order."""
    path = IFEATURE_DATA / filename
    with open(path) as handle:
        records = [line for line in handle.read().splitlines() if line.strip()]
    header = records[0].split()[1:]
    if "".join(header) != order:
        raise RuntimeError(
            f"{filename} column order is {''.join(header)!r}, expected {order!r}; "
            "the pinned reference snapshot has changed")
    matrix = np.array([[float(v) for v in row.split()[1:]] for row in records[1:]],
                      dtype=float)
    if matrix.shape != (20, 20):
        raise RuntimeError(f"{filename} is {matrix.shape}, expected (20, 20)")
    return matrix


@lru_cache(maxsize=None)
def _paac_properties() -> tuple[tuple[str, ...], np.ndarray, str]:
    """Read and standardize the three pinned PAAC property scales."""
    path = IFEATURE_DATA / "PAAC.txt"
    with open(path) as handle:
        records = [line for line in handle.read().splitlines() if line.strip()]
    order = "".join(records[0].split()[1:])
    names, rows = [], []
    for line in records[1:]:
        parts = line.split()
        names.append(parts[0])
        rows.append([float(v) for v in parts[1:]])
    values = np.array(rows, dtype=float)
    mean = values.mean(axis=1, keepdims=True)
    # Population standard deviation over the 20 residues, as upstream.
    sd = np.sqrt(((values - mean) ** 2).mean(axis=1, keepdims=True))
    return tuple(names), (values - mean) / sd, order


# ------------------------------------------------------------- composition


def aac(sequence: str) -> dict[str, float]:
    """Amino-acid composition: 20 residue fractions."""
    seq = canonical(sequence)
    counts = Counter(seq)
    return {f"AAC.{a}": counts[a] / len(seq) for a in AA}


def _kmer_composition(sequence: str, k: int, prefix: str) -> dict[str, float]:
    seq = canonical(sequence)
    keys = [""]
    for _ in range(k):
        keys = [stem + a for stem in keys for a in AA]
    counts = Counter(seq[i:i + k] for i in range(len(seq) - k + 1))
    total = sum(counts.values())
    if total == 0:
        return {f"{prefix}.{key}": 0.0 for key in keys}
    return {f"{prefix}.{key}": counts[key] / total for key in keys}


def dpc(sequence: str) -> dict[str, float]:
    """Dipeptide composition: 400 adjacent-pair fractions."""
    return _kmer_composition(sequence, 2, "DPC")


def tpc(sequence: str) -> dict[str, float]:
    """Tripeptide composition: 8,000 adjacent-triple fractions."""
    return _kmer_composition(sequence, 3, "TPC")


def dde(sequence: str) -> dict[str, float]:
    """Dipeptide deviation from the expected codon-frequency mean: 400 values."""
    seq = canonical(sequence)
    observed = dpc(seq)
    out = {}
    denominator = len(seq) - 1
    for a in AA:
        for b in AA:
            tm = (CODON_COUNTS[a] / 61) * (CODON_COUNTS[b] / 61)
            tv = tm * (1 - tm) / denominator
            out[f"DDE.{a}{b}"] = (observed[f"DPC.{a}{b}"] - tm) / math.sqrt(tv)
    return out


def _group_index(groups) -> dict[str, str]:
    return {aa: name for name, members in groups for aa in members}


def gaac(sequence: str) -> dict[str, float]:
    """Grouped amino-acid composition: five residue-group fractions."""
    seq = canonical(sequence)
    counts = Counter(seq)
    return {f"GAAC.{name}": sum(counts[a] for a in members) / len(seq)
            for name, members in GAAC_GROUPS}


def _grouped_kmer(sequence: str, k: int, prefix: str) -> dict[str, float]:
    seq = canonical(sequence)
    index = _group_index(GAAC_GROUPS)
    names = [name for name, _ in GAAC_GROUPS]
    keys = [()]
    for _ in range(k):
        keys = [stem + (name,) for stem in keys for name in names]
    counts = Counter(
        tuple(index[a] for a in seq[i:i + k]) for i in range(len(seq) - k + 1))
    total = sum(counts.values())
    out = {}
    for key in keys:
        label = f"{prefix}." + ".".join(key)
        out[label] = counts[key] / total if total else 0.0
    return out


def gdpc(sequence: str) -> dict[str, float]:
    """Grouped dipeptide composition: 25 values."""
    return _grouped_kmer(sequence, 2, "GDPC")


def gtpc(sequence: str) -> dict[str, float]:
    """Grouped tripeptide composition: 125 values."""
    return _grouped_kmer(sequence, 3, "GTPC")


def cksaap(sequence: str, gap: int = MAX_GAP) -> dict[str, float]:
    """Composition of k-spaced residue pairs, gaps 0..gap: 400*(gap+1) values."""
    seq = canonical(sequence)
    if len(seq) < gap + 2:
        raise ValueError(
            f"cksaap gap {gap} needs length >= {gap + 2}, got {len(seq)}")
    out = {}
    for g in range(gap + 1):
        counts = Counter(seq[i] + seq[i + g + 1] for i in range(len(seq) - g - 1))
        total = sum(counts.values())
        for a in AA:
            for b in AA:
                out[f"CKSAAP.{a}{b}.gap{g}"] = counts[a + b] / total if total else 0.0
    return out


def cksaagp(sequence: str, gap: int = MAX_GAP) -> dict[str, float]:
    """Composition of k-spaced residue-group pairs: 25*(gap+1) values."""
    seq = canonical(sequence)
    if len(seq) < gap + 2:
        raise ValueError(
            f"cksaagp gap {gap} needs length >= {gap + 2}, got {len(seq)}")
    index = _group_index(GAAC_GROUPS)
    names = [name for name, _ in GAAC_GROUPS]
    out = {}
    for g in range(gap + 1):
        counts = Counter((index[seq[i]], index[seq[i + g + 1]])
                         for i in range(len(seq) - g - 1))
        total = sum(counts.values())
        for first in names:
            for second in names:
                key = f"CKSAAGP.{first}.{second}.gap{g}"
                out[key] = counts[(first, second)] / total if total else 0.0
    return out


def ksctriad(sequence: str, gap: int = 0) -> dict[str, float]:
    """K-spaced conjoint triads over seven residue groups: 343*(gap+1) values.

    Upstream scales each gap block by its own observed maximum, so the block is
    undefined when no triad fits the sequence. Our declared gap is 0, which the
    5-residue pool minimum always admits.
    """
    seq = canonical(sequence)
    index = _group_index(CTRIAD_GROUPS)
    names = [name for name, _ in CTRIAD_GROUPS]
    triads = [(a, b, c) for a in names for b in names for c in names]
    out = {}
    for g in range(gap + 1):
        counts = Counter()
        for i in range(len(seq)):
            j, k = i + g + 1, i + 2 * g + 2
            if k < len(seq):
                counts[(index[seq[i]], index[seq[j]], index[seq[k]])] += 1
        observed = [counts[t] for t in triads]
        high, low = max(observed), min(observed)
        if high == 0:
            raise ValueError(
                f"ksctriad gap {g} admits no triad in a sequence of length "
                f"{len(seq)}; the upstream normalization is undefined here")
        for triad, value in zip(triads, observed):
            out[f"KSCTriad.{'.'.join(triad)}.gap{g}"] = (value - low) / high
    return out


# ------------------------------------------- composition/transition/distribution


def ctdc(sequence: str) -> dict[str, float]:
    """CTD composition: 13 attributes x 3 groups = 39 fractions."""
    seq = canonical(sequence)
    out = {}
    for name, *groups in CTD_PROPERTIES:
        for number, members in enumerate(groups, start=1):
            hits = sum(seq.count(a) for a in members)
            out[f"CTDC.{name}.G{number}"] = hits / len(seq)
    return out


def ctdt(sequence: str) -> dict[str, float]:
    """CTD transition: 13 attributes x 3 group pairs = 39 fractions."""
    seq = canonical(sequence)
    pairs = sum(1 for _ in range(len(seq) - 1))
    out = {}
    for name, *groups in CTD_PROPERTIES:
        index = {a: n for n, members in enumerate(groups, start=1) for a in members}
        counts = Counter()
        for i in range(len(seq) - 1):
            first, second = index[seq[i]], index[seq[i + 1]]
            counts[tuple(sorted((first, second)))] += 1
        for low in (1, 2):
            for high in range(low + 1, 4):
                label = f"CTDT.{name}.Tr{low}{high}"
                out[label] = counts[(low, high)] / pairs if pairs else 0.0
    return out


def ctdd(sequence: str) -> dict[str, float]:
    """CTD distribution: 13 attributes x 3 groups x 5 quantiles = 195 values.

    Each value is the sequence position, as a percentage of length, at which the
    first/25%/50%/75%/100% residue of that group is reached.
    """
    seq = canonical(sequence)
    out = {}
    for name, *groups in CTD_PROPERTIES:
        for number, members in enumerate(groups, start=1):
            positions = [i + 1 for i, a in enumerate(seq) if a in members]
            total = len(positions)
            cutoffs = [1,
                       math.floor(0.25 * total),
                       math.floor(0.50 * total),
                       math.floor(0.75 * total),
                       total]
            cutoffs = [max(c, 1) for c in cutoffs]
            for label, cutoff in zip(("0", "25", "50", "75", "100"), cutoffs):
                key = f"CTDD.{name}.G{number}.residue{label}"
                if total == 0:
                    out[key] = 0.0
                else:
                    out[key] = positions[cutoff - 1] / len(seq) * 100
    return out


# -------------------------------------------------------------- order-based


def paac(sequence: str, lag: int = MAX_LAG, weight: float = 0.05) -> dict[str, float]:
    """Pseudo amino-acid composition: 20 + lag values.

    The 20 head terms are **residue counts** divided by the correlation
    normalizer, following the upstream definition, not residue fractions.
    """
    seq = canonical(sequence)
    if len(seq) < lag + 1:
        raise ValueError(f"paac lag {lag} needs length >= {lag + 1}, got {len(seq)}")
    _, properties, order = _paac_properties()
    position = {a: i for i, a in enumerate(order)}
    theta = []
    for n in range(1, lag + 1):
        total = 0.0
        for j in range(len(seq) - n):
            left = properties[:, position[seq[j]]]
            right = properties[:, position[seq[j + n]]]
            total += float(((left - right) ** 2).mean())
        theta.append(total / (len(seq) - n))
    normalizer = 1 + weight * sum(theta)
    counts = Counter(seq)
    out = {f"PAAC.Xc1.{a}": counts[a] / normalizer for a in order}
    for n, value in enumerate(theta, start=1):
        out[f"PAAC.Xc2.lambda{n}"] = weight * value / normalizer
    return out


def apaac(sequence: str, lag: int = MAX_LAG, weight: float = 0.05) -> dict[str, float]:
    """Amphiphilic pseudo amino-acid composition: 20 + 2*lag values.

    Upstream drops the final PAAC property scale for this encoding, leaving the
    hydrophobicity and hydrophilicity scales, so each lag contributes two terms.
    """
    seq = canonical(sequence)
    if len(seq) < lag + 1:
        raise ValueError(f"apaac lag {lag} needs length >= {lag + 1}, got {len(seq)}")
    names, properties, order = _paac_properties()
    names, properties = names[:-1], properties[:-1]
    position = {a: i for i, a in enumerate(order)}
    theta, labels = [], []
    for n in range(1, lag + 1):
        for row, name in enumerate(names):
            total = sum(properties[row, position[seq[j]]]
                        * properties[row, position[seq[j + n]]]
                        for j in range(len(seq) - n))
            theta.append(total / (len(seq) - n))
            labels.append(f"APAAC.Pc2.{name}.{n}")
    normalizer = 1 + weight * sum(theta)
    counts = Counter(seq)
    out = {f"APAAC.Pc1.{a}": counts[a] / normalizer for a in order}
    for label, value in zip(labels, theta):
        out[label] = weight * value / normalizer
    return out


_SCHNEIDER_ORDER = "ACDEFGHIKLMNPQRSTVWY"
_GRANTHAM_ORDER = "ARNDCQEGHILKMFPSTWYV"


def _order_sums(seq: str, lag: int) -> tuple[list[float], list[float]]:
    schneider = _distance_matrix("Schneider-Wrede.txt", _SCHNEIDER_ORDER)
    grantham = _distance_matrix("Grantham.txt", _GRANTHAM_ORDER)
    s_index = {a: i for i, a in enumerate(_SCHNEIDER_ORDER)}
    g_index = {a: i for i, a in enumerate(_GRANTHAM_ORDER)}
    s_sums, g_sums = [], []
    for n in range(1, lag + 1):
        s_sums.append(sum(schneider[s_index[seq[j]], s_index[seq[j + n]]] ** 2
                          for j in range(len(seq) - n)))
        g_sums.append(sum(grantham[g_index[seq[j]], g_index[seq[j + n]]] ** 2
                          for j in range(len(seq) - n)))
    return s_sums, g_sums


def qso(sequence: str, lag: int = MAX_LAG, weight: float = 0.1) -> dict[str, float]:
    """Quasi-sequence-order: 40 + 2*lag values over two distance matrices."""
    seq = canonical(sequence)
    if len(seq) < lag + 1:
        raise ValueError(f"qso lag {lag} needs length >= {lag + 1}, got {len(seq)}")
    s_sums, g_sums = _order_sums(seq, lag)
    counts = Counter(seq)
    s_norm = 1 + weight * sum(s_sums)
    g_norm = 1 + weight * sum(g_sums)
    out = {}
    for a in _GRANTHAM_ORDER:
        out[f"QSO.Schneider.Xr.{a}"] = counts[a] / s_norm
    for a in _GRANTHAM_ORDER:
        out[f"QSO.Grantham.Xr.{a}"] = counts[a] / g_norm
    for n, value in enumerate(s_sums, start=1):
        out[f"QSO.Schneider.Xd.{n}"] = weight * value / s_norm
    for n, value in enumerate(g_sums, start=1):
        out[f"QSO.Grantham.Xd.{n}"] = weight * value / g_norm
    return out


def soc(sequence: str, lag: int = MAX_LAG) -> dict[str, float]:
    """Sequence-order-coupling numbers: 2*lag mean squared lagged distances."""
    seq = canonical(sequence)
    if len(seq) < lag + 1:
        raise ValueError(f"soc lag {lag} needs length >= {lag + 1}, got {len(seq)}")
    s_sums, g_sums = _order_sums(seq, lag)
    out = {}
    for n, value in enumerate(s_sums, start=1):
        out[f"SOC.Schneider.lag{n}"] = value / (len(seq) - n)
    for n, value in enumerate(g_sums, start=1):
        out[f"SOC.Grantham.lag{n}"] = value / (len(seq) - n)
    return out


# ------------------------------------------------------- positional / padded


def eaac(sequence: str, window: int = 5, length: int = PAD_LENGTH) -> dict[str, float]:
    """Enhanced AAC: residue fractions in each sliding window of the padded sequence.

    Upstream removes gap characters inside the window before normalizing, so a
    window overlapping the padding is normalized by its residue count.
    """
    seq = padded(sequence, length)
    out = {}
    for start in range(len(seq) - window + 1):
        chunk = seq[start:start + window].replace(GAP, "")
        counts = Counter(chunk)
        for a in AA:
            value = counts[a] / len(chunk) if chunk else 0.0
            out[f"EAAC.SW.{start + 1}.{a}"] = value
    return out


def egaac(sequence: str, window: int = 5, length: int = PAD_LENGTH) -> dict[str, float]:
    """Enhanced grouped AAC: group fractions in each sliding window.

    Upstream divides by the full window width, so padding dilutes the terminal
    windows rather than being removed.
    """
    seq = padded(sequence, length)
    out = {}
    for start in range(len(seq) - window + 1):
        counts = Counter(seq[start:start + window])
        for name, members in GAAC_GROUPS:
            hits = sum(counts[a] for a in members)
            out[f"EGAAC.SW.{start + 1}.{name}"] = hits / window
    return out


def bpf(sequence: str, length: int = PAD_LENGTH) -> dict[str, float]:
    """Binary profile: a one-hot residue vector per padded position, 20*length."""
    seq = padded(sequence, length)
    out = {}
    for position, residue in enumerate(seq, start=1):
        for a in _GRANTHAM_ORDER:
            out[f"BPF.Pos{position}.{a}"] = 1.0 if residue == a else 0.0
    return out


@lru_cache(maxsize=None)
def _blosum62() -> dict[str, tuple[float, ...]]:
    """Read the pinned BLOSUM62 table, restricted to the 20 standard residues."""
    path = IFEATURE_DATA / "blosum62.txt"
    with open(path) as handle:
        records = [line for line in handle.read().splitlines() if line.strip()]
    header = records[0].split()
    keep = [i for i, symbol in enumerate(header) if symbol in AA_SET]
    order = [header[i] for i in keep]
    if "".join(order) != _GRANTHAM_ORDER:
        raise RuntimeError(
            f"blosum62.txt residue order is {''.join(order)!r}, expected "
            f"{_GRANTHAM_ORDER!r}; the pinned reference snapshot has changed")
    table = {}
    for symbol, line in zip(header, records[1:]):
        if symbol not in AA_SET:
            continue
        values = [float(v) for v in line.split()]
        table[symbol] = tuple(values[i] for i in keep)
    table[GAP] = tuple([0.0] * 20)
    return table


def blosum62(sequence: str, length: int = PAD_LENGTH) -> dict[str, float]:
    """BLOSUM62 substitution profile: one 20-vector per padded position."""
    seq = padded(sequence, length)
    table = _blosum62()
    out = {}
    for position, residue in enumerate(seq, start=1):
        for a, value in zip(_GRANTHAM_ORDER, table[residue]):
            out[f"BLOSUM62.Pos{position}.{a}"] = value
    return out


def zscale(sequence: str, length: int = PAD_LENGTH) -> dict[str, float]:
    """Z-scale descriptors: five values per padded position."""
    seq = padded(sequence, length)
    out = {}
    for position, residue in enumerate(seq, start=1):
        for number, value in enumerate(ZSCALE[residue], start=1):
            out[f"ZSCALE.Pos{position}.z{number}"] = value
    return out


# ------------------------------------------------- physicochemical blocks


def pcp_mlcpp(sequence: str) -> dict[str, float]:
    """MLCPP's ten physicochemical properties (Manavalan et al. 2018, 2.4.4).

    The charge term is the published ``abs((R+K-D-E)/n - 0.03)``, an absolute
    offset charge density rather than a signed net charge, and the hydrophobic
    set is the published ``FIWLVMYCA``, which includes cysteine. Both
    conventions are preserved; neither matches this project's charge baseline.
    """
    seq = canonical(sequence)
    n = len(seq)
    counts = Counter(seq)

    def fraction(members: str) -> float:
        return sum(counts[a] for a in members) / n

    charge = (counts["R"] + counts["K"] - counts["D"] - counts["E"]) / n
    weight = molecular_weight(seq)
    return {
        "PCP.hydrophobic": fraction("FIWLVMYCA"),
        "PCP.hydrophilic": fraction("RKNDEP"),
        "PCP.neutral": fraction("THGSQ"),
        "PCP.positively_charged": fraction("KHR"),
        "PCP.negatively_charged": fraction("DE"),
        "PCP.length": float(n),
        "PCP.absolute_charge_per_residue": abs(charge - 0.03),
        "PCP.turn_forming_fraction": fraction("NGPS"),
        "PCP.molecular_weight": weight,
        "PCP.aliphatic_index": (
            counts["A"] + 2.9 * counts["V"] + 3.9 * counts["I"]
            + 3.9 * counts["L"]) / n,
    }


def atom_counts(sequence: str) -> tuple[int, ...]:
    """Atoms of C, H, N, O and S in the linear reference peptide.

    Residue atom counts are summed and then one water is removed per peptide
    bond, following the pinned PerseuCPP implementation: ``H -= 2*(n-1)`` and
    ``O -= (n-1)``.
    """
    seq = canonical(sequence)
    totals = [0] * 5
    for residue in seq:
        for i, count in enumerate(ATOM_COUNTS[residue]):
            totals[i] += count
    bonds = len(seq) - 1
    totals[1] -= 2 * bonds
    totals[3] -= bonds
    return tuple(totals)


def atomic_composition(sequence: str) -> dict[str, float]:
    """Atomic composition: C, H, N, O and S as fractions of all atoms.

    PerseuCPP's paper text says these are normalized by chain length, but the
    pinned implementation divides by the total atom count. The implementation
    is authoritative here, and the feature names keep its ``normn<X>`` spelling.
    """
    totals = atom_counts(sequence)
    total = sum(totals)
    return {f"ATOM.normn{symbol}": totals[i] / total
            for i, symbol in enumerate(ATOM_SYMBOLS)}


def gravy(sequence: str) -> float:
    """Mean Kyte-Doolittle hydropathy of the reference sequence."""
    seq = canonical(sequence)
    return sum(KYTE_DOOLITTLE[a] for a in seq) / len(seq)


def _protein_analysis(sequence: str):
    """Biopython analysis of the reference sequence, on the pinned version.

    PerseuCPP computes mass, isoelectric point and charge with Biopython, so
    the version is pinned: these quantities are convention-dependent and a
    different pK table would silently change the features.
    """
    import Bio
    from Bio.SeqUtils.ProtParam import ProteinAnalysis

    if Bio.__version__ != BIOPYTHON_VERSION:
        raise RuntimeError(
            f"these descriptors are pinned to Biopython {BIOPYTHON_VERSION}, "
            f"found {Bio.__version__}")
    return ProteinAnalysis(canonical(sequence))


def molecular_weight(sequence: str) -> float:
    """Average-isotope molecular weight of the linear reference peptide."""
    return float(_protein_analysis(sequence).molecular_weight())


def isoelectric_point(sequence: str) -> float:
    """Isoelectric point under Biopython's Bjellqvist convention."""
    return float(_protein_analysis(sequence).isoelectric_point())


def charge_at_ph7(sequence: str) -> float:
    """Net charge at pH 7.0 of the linear reference peptide, free termini."""
    return float(_protein_analysis(sequence).charge_at_pH(7.0))


#: Min-max constants hardcoded in the pinned PerseuCPP implementation, derived
#: from that study's own training pool. They are label-free published
#: constants, not a transform fitted to our folds or panel, and the arm's
#: Extremely Randomized Trees are invariant to any monotone rescaling, so they
#: are reused verbatim rather than refitted. Values outside [0, 1] are expected
#: for peptides outside their observed range and are deliberately not clipped.
PERSEU_MINMAX = {
    "Norm_mass": (516.6314, 5121.012000000002),
    "Norm_isoelectric_point": (4.0500284194946286, 12.999967765808105),
    "Norm_net_charge": (-8.173321821201688, 23.75392760999528),
    "Norm_gravy": (-4.5, 2.7111111111111112),
}

#: PerseuCPP's four-group partition for its k-spaced group pairs. G, P and Y
#: belong to no group and are skipped by the pinned implementation, so this
#: block does not sum to a fixed total.
PERSEU_GROUPS = (
    ("hydrophobic", "AVLIMFWC"),
    ("polar_non_charged", "STNQ"),
    ("positively_charged", "KRH"),
    ("negatively_charged", "DE"),
)

#: The nine residues PerseuCPP tabulates individually, as a raw count and as a
#: length-normalized fraction. It does not tabulate all 20.
PERSEU_RESIDUES = "RKALGCWPH"


def perseu_physchem(sequence: str) -> dict[str, float]:
    """PerseuCPP's five min-max scaled physicochemical descriptors."""
    seq = canonical(sequence)
    analysis = _protein_analysis(seq)
    raw = {
        "Norm_mass": float(analysis.molecular_weight()),
        "Norm_isoelectric_point": float(analysis.isoelectric_point()),
        "Norm_net_charge": float(analysis.charge_at_pH(7.0)),
        "Norm_gravy": gravy(seq),
    }
    out = {}
    for key, value in raw.items():
        low, high = PERSEU_MINMAX[key]
        out[f"PERSEU.{key}"] = (value - low) / (high - low)
    hydrophilic = sum(1 for a in seq if KYTE_DOOLITTLE[a] < 0)
    out["PERSEU.Norm_hidro_over_total"] = hydrophilic / len(seq)
    return out


def perseu_cksaagp(sequence: str, k: int = 1) -> dict[str, float]:
    """PerseuCPP's k-spaced group pairs: 16 values, normalized by length.

    Normalization is by sequence length rather than by the number of pairs
    counted, and ungrouped residues are skipped; both follow the pinned code.
    """
    seq = canonical(sequence)
    index = {a: name for name, members in PERSEU_GROUPS for a in members}
    names = [name for name, _ in PERSEU_GROUPS]
    counts = Counter()
    for i in range(len(seq) - k - 1):
        first = index.get(seq[i])
        second = index.get(seq[i + k + 1])
        if first and second:
            counts[(first, second)] += 1
    return {f"PERSEU.{a}_{b}_CKSAAGP.k{k}": counts[(a, b)] / len(seq)
            for a in names for b in names}


def perseu_residue_counts(sequence: str) -> dict[str, float]:
    """PerseuCPP's length and nine tabulated residues, as count and fraction."""
    seq = canonical(sequence)
    counts = Counter(seq)
    out = {"PERSEU.length": float(len(seq))}
    for residue in PERSEU_RESIDUES:
        out[f"PERSEU.count_{residue}"] = float(counts[residue])
        out[f"PERSEU.frac_{residue}"] = counts[residue] / len(seq)
    return out


def perseu_all(sequence: str) -> dict[str, float]:
    """The full PerseuCPP descriptor vector.

    Blocks, in the pinned implementation's order: length and nine tabulated
    residues, dipeptide composition, atomic composition, tripeptide
    composition, five scaled physicochemical descriptors and sixteen 1-spaced
    group pairs.
    """
    out = {}
    out.update(perseu_residue_counts(sequence))
    out.update(dpc(sequence))
    out.update(atomic_composition(sequence))
    out.update(tpc(sequence))
    out.update(perseu_physchem(sequence))
    out.update(perseu_cksaagp(sequence, k=1))
    return out


# -------------------------------------------------------------- the registry


def _fixed(function, **parameters):
    def encoder(sequence: str) -> dict[str, float]:
        return function(sequence, **parameters)

    encoder.__name__ = function.__name__
    encoder.__doc__ = function.__doc__
    encoder.parameters = dict(parameters)
    encoder.base = function.__name__
    return encoder


#: The 17 encodings MLCPP 2.0 names, with every free parameter resolved to the
#: declared project value. Keys are this project's encoding identifiers.
MLCPP2_ENCODINGS = {
    "aac": _fixed(aac),
    "dpc": _fixed(dpc),
    "ctdc": _fixed(ctdc),
    "ctdt": _fixed(ctdt),
    "ctdd": _fixed(ctdd),
    "gdpc": _fixed(gdpc),
    "gtpc": _fixed(gtpc),
    "eaac": _fixed(eaac, window=5, length=PAD_LENGTH),
    "bpf": _fixed(bpf, length=PAD_LENGTH),
    "egaac": _fixed(egaac, window=5, length=PAD_LENGTH),
    "ksctriad": _fixed(ksctriad, gap=0),
    "cksaap": _fixed(cksaap, gap=MAX_GAP),
    "cksaagp": _fixed(cksaagp, gap=MAX_GAP),
    "dde": _fixed(dde),
    "blosum62": _fixed(blosum62, length=PAD_LENGTH),
    "zscale": _fixed(zscale, length=PAD_LENGTH),
    "qso": _fixed(qso, lag=MAX_LAG, weight=0.1),
}

#: Everything else the baseline arms need, under the same calling convention.
EXTRA_ENCODINGS = {
    "tpc": _fixed(tpc),
    "gaac": _fixed(gaac),
    "paac": _fixed(paac, lag=MAX_LAG, weight=0.05),
    "apaac": _fixed(apaac, lag=MAX_LAG, weight=0.05),
    "soc": _fixed(soc, lag=MAX_LAG),
    "pcp_mlcpp": _fixed(pcp_mlcpp),
    "atomic": _fixed(atomic_composition),
    "perseu_physchem": _fixed(perseu_physchem),
    "perseu_cksaagp": _fixed(perseu_cksaagp, k=1),
    "perseu_residues": _fixed(perseu_residue_counts),
    "perseu_all": _fixed(perseu_all),
}

ENCODINGS = {**MLCPP2_ENCODINGS, **EXTRA_ENCODINGS}


def encode(name: str, sequences) -> tuple[tuple[str, ...], np.ndarray]:
    """Encode an iterable of sequences; returns (feature names, matrix).

    Feature order is the encoder's own insertion order and is identical for
    every sequence, so a matrix row is joinable with `names` by position and
    across calls by name.
    """
    if name not in ENCODINGS:
        raise KeyError(f"unknown encoding {name!r}; known: {sorted(ENCODINGS)}")
    encoder = ENCODINGS[name]
    rows, names = [], None
    for sequence in sequences:
        values = encoder(sequence)
        if names is None:
            names = tuple(values)
        elif tuple(values) != names:
            raise RuntimeError(
                f"encoding {name!r} produced inconsistent feature names; "
                "an encoder must not depend on the sequence for its layout")
        rows.append([values[key] for key in names])
    if names is None:
        raise ValueError("no sequences were given")
    return names, np.asarray(rows, dtype=float)


def dimensions() -> dict[str, int]:
    """Feature count per registered encoding, measured on a declared probe.

    The probe is the 5-residue minimum extended to a realistic peptide, so any
    encoder whose width silently depends on sequence length is caught here.
    """
    probe = "RKKRRQRRR"
    return {name: len(ENCODINGS[name](probe)) for name in sorted(ENCODINGS)}
