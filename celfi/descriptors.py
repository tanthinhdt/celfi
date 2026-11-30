"""The 32 reference-sequence descriptors and the fitting-only descriptor scaler.

CelFi activates the first 20 of these columns (AAC20) plus three literature
blocks; see `celfi.schema`. The scaler is fitted on a fitting partition only,
never on held-out or test records.
"""

from dataclasses import dataclass
import math

import numpy as np

AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
DESCRIPTOR_NAMES = tuple(f"aac_{aa}" for aa in AA_ORDER) + (
    "length", "reference_molecular_weight", "reference_pi", "reference_charge_ph7",
    "gravy_kyte_doolittle", "aromatic_fraction_fwy", "aliphatic_index",
    "instability_index", "residue_entropy_bits", "basic_fraction_krh",
    "acidic_fraction_de", "hydrophobic_fraction_avilmfwy")
DESCRIPTOR_SPEC = {
    "id": "cepfi_v1_reference32", "names": list(DESCRIPTOR_NAMES),
    "biopython_version": "1.85", "charge_ph": 7.0, "monoisotopic": False,
    "chemistry": "canonical residue identities, linear reference peptide, free termini",
    "case_policy": "Case preserved in source; uppercasing for reference descriptors only",
    "aliphatic_index": "100 * (frac_A + 2.9*frac_V + 3.9*(frac_I+frac_L))",
    "entropy": "-sum(frac_aa * log2(frac_aa)); zero terms omitted",
    "hydrophobic_residues": "AVILMFWY", "pi_convention": "Biopython IsoelectricPoint/Bjellqvist",
}


def reference_sequence(sequence):
    if not isinstance(sequence, str) or not sequence:
        raise ValueError("A nonempty residue sequence is required")
    if any(letter not in AA_ORDER + AA_ORDER.lower() for letter in sequence):
        raise ValueError("Reference descriptors require canonical residue letters without whitespace")
    return sequence.upper()


def extract_reference32(sequence):
    """Describe the declared reference sequence, never infer modified-molecule chemistry."""
    import Bio
    from Bio.SeqUtils.ProtParam import ProteinAnalysis

    if Bio.__version__ != DESCRIPTOR_SPEC["biopython_version"]:
        raise RuntimeError("CePFi v1 descriptors require pinned Biopython 1.85")
    sequence = reference_sequence(sequence)
    analysis = ProteinAnalysis(sequence, monoisotopic=False)
    length = len(sequence)
    fractions = {aa: sequence.count(aa) / length for aa in AA_ORDER}
    values = [fractions[aa] for aa in AA_ORDER] + [
        length, analysis.molecular_weight(), analysis.isoelectric_point(),
        analysis.charge_at_pH(7.0), analysis.gravy(), analysis.aromaticity(),
        100 * (fractions["A"] + 2.9 * fractions["V"] + 3.9 * (fractions["I"] + fractions["L"])),
        analysis.instability_index(),
        -sum(p * math.log2(p) for p in fractions.values() if p > 0),
        sum(fractions[aa] for aa in "KRH"), sum(fractions[aa] for aa in "DE"),
        sum(fractions[aa] for aa in "AVILMFWY"),
    ]
    values = np.asarray(values, dtype=np.float64)
    if len(values) != 32 or not np.isfinite(values).all():
        raise ValueError("Descriptor computation produced invalid values")
    return values


@dataclass
class DescriptorScaler:
    median: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    names: tuple

    @classmethod
    def fit(cls, values, names=DESCRIPTOR_NAMES):
        values = np.asarray(values, dtype=np.float64)
        names = tuple(names)
        if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] != len(names):
            raise ValueError("Invalid descriptor fitting matrix")
        if np.isinf(values).any() or np.isnan(values).all(axis=0).any():
            raise ValueError("Infinite or entirely missing fitting features are not estimable")
        if len(names) != len(set(names)):
            raise ValueError("Duplicate descriptor names")
        median = np.nanmedian(values, axis=0)
        filled = np.where(np.isnan(values), median, values)
        mean, scale = filled.mean(axis=0), filled.std(axis=0, ddof=0)
        scale[scale == 0] = 1.0
        return cls(median, mean, scale, names)

    def transform(self, values, names=DESCRIPTOR_NAMES):
        values = np.asarray(values, dtype=np.float64)
        if tuple(names) != self.names or values.ndim != 2 or values.shape[1] != len(self.names):
            raise ValueError("Descriptor schema/order differs from fitted scaler")
        if np.isinf(values).any():
            raise ValueError("Infinite descriptors are invalid, not missing")
        missing = np.isnan(values)
        z = (np.where(missing, self.median, values) - self.mean) / self.scale
        if not np.isfinite(z).all():
            raise ValueError("Non-finite standardized descriptors")
        return z.astype(np.float32), missing

    def to_dict(self):
        return {"names": list(self.names), "median": self.median.tolist(),
                "mean": self.mean.tolist(), "scale": self.scale.tolist()}

    @classmethod
    def from_dict(cls, state):
        names = tuple(state["names"])
        arrays = [np.asarray(state[key], dtype=float) for key in ("median", "mean", "scale")]
        if (not names or len(set(names)) != len(names)
                or any(a.shape != (len(names),) or not np.isfinite(a).all() for a in arrays)
                or (arrays[2] <= 0).any()):
            raise ValueError("Invalid saved descriptor preprocessing state")
        return cls(*arrays, names)
