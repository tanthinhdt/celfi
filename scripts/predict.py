#!/usr/bin/env python3
"""Predict CPP probability for new peptide sequences with a trained checkpoint.

Sequences must be 5..50 residues over the 20 standard amino acids: that is the
input contract the descriptors and the frozen encoder were built under, and
anything else is refused rather than silently coerced. Descriptors are computed
on the fly and standardized with the scaler stored inside the checkpoint, so
predictions do not depend on which other sequences you pass in the same call.

    export CELFI_ESMC_WEIGHTS=/path/to/esmc_300m_2024_12_v0.pth
    python3 scripts/predict.py --checkpoint runs/development/refits/11/checkpoint.pt \\
        --sequences GRKKRRQRRRPQ RQIKIWFQNRRMKWKK

    python3 scripts/predict.py --checkpoint ... --fasta peptides.fasta --output out.csv

The reported `label` uses the checkpoint's own frozen threshold when it has
one; `--threshold` overrides it. A probability near the threshold should be
read as what it is: an uncertain score from a model fitted on 1,607 records.
"""

import argparse
import csv
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from celfi.embeddings import encode, weights_path  # noqa: E402
from celfi.model import CelFiModel  # noqa: E402
from celfi.schema import canonical, values  # noqa: E402
from celfi.training import load, predict  # noqa: E402


def read_fasta(path):
    """Minimal FASTA reader: returns (name, sequence) pairs."""
    entries, name, chunks = [], None, []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if name is not None:
                entries.append((name, "".join(chunks)))
            name, chunks = line[1:].strip() or f"seq{len(entries) + 1}", []
        else:
            chunks.append(line)
    if name is not None:
        entries.append((name, "".join(chunks)))
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--sequences", nargs="+", help="residue sequences on the command line")
    parser.add_argument("--fasta", type=Path, help="FASTA file of peptides")
    parser.add_argument("--weights", help="ESM-C 300M .pth (default: $CELFI_ESMC_WEIGHTS)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threshold", type=float, help="override the checkpoint's threshold")
    parser.add_argument("--output", type=Path, help="write CSV here instead of stdout")
    args = parser.parse_args()

    if not args.sequences and not args.fasta:
        parser.error("pass --sequences and/or --fasta")
    entries = [(f"seq{i}", s) for i, s in enumerate(args.sequences or [], start=1)]
    if args.fasta:
        entries += read_fasta(args.fasta)

    records, problems = [], []
    for name, sequence in entries:
        sequence = sequence.strip().upper()
        try:
            canonical(sequence)
        except ValueError as error:
            problems.append(f"{name}: {error}")
            continue
        records.append({"record_id": name, "sequence": sequence})
    if problems:
        print("refused:\n  " + "\n  ".join(problems), file=sys.stderr)
    if not records:
        return 1

    model, scaler, metadata = load(args.checkpoint, CelFiModel, args.device)
    threshold = args.threshold if args.threshold is not None else metadata.get("threshold")
    matrix = np.stack([values(r["sequence"]) for r in records])
    streams = {"esmc_300m": encode(records, weights_path(args.weights), args.device)}
    probabilities = predict(model, scaler, streams, matrix, np.arange(len(records)), args.device)

    rows = [{"name": r["record_id"], "sequence": r["sequence"], "probability": round(float(p), 6),
             **({"label": int(p >= threshold)} if threshold is not None else {})}
            for r, p in zip(records, probabilities)]
    fields = list(rows[0])
    if args.output:
        with args.output.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fields, lineterminator="\r\n")
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote {args.output}")
    else:
        if threshold is not None:
            print(f"# threshold {threshold:.2f}")
        width = max(len(r["name"]) for r in rows)
        for row in rows:
            label = f"  {'CPP' if row.get('label') else 'non-CPP'}" if threshold is not None else ""
            print(f"{row['name']:<{width}}  {row['probability']:.6f}{label}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
