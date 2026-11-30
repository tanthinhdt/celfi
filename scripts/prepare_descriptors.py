#!/usr/bin/env python3
"""Compute the 2,683-column descriptor cache for every benchmark record.

Label-free and partition-free: each row is a pure function of one sequence, so
one cache serves every fold and both partitions. Standardization is *not* done
here -- the scaler is fitted per fitting partition during training.

    python3 scripts/prepare_descriptors.py
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from celfi.data import DESCRIPTOR_CACHE, all_records, identity  # noqa: E402
from celfi.schema import TOTAL, schema, values  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=DESCRIPTOR_CACHE)
    parser.add_argument("--force", action="store_true", help="overwrite an existing cache")
    args = parser.parse_args()

    if args.output.exists() and not args.force:
        print(f"{args.output} exists; pass --force to rebuild it.", file=sys.stderr)
        return 1

    records = all_records()
    names, _ = schema()
    print(f"computing {len(names)} descriptor columns for {len(records)} records")
    matrix = np.zeros((len(records), TOTAL), dtype=np.float64)
    for position, record in enumerate(records):
        matrix[position] = values(record["sequence"])
        if (position + 1) % 250 == 0:
            print(f"  {position + 1}/{len(records)}", flush=True)
    if not np.isfinite(matrix).all():
        raise ValueError("Non-finite descriptor values")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, values=matrix, names=np.array(names),
             record_ids=np.array([r["record_id"] for r in records]),
             sequences=np.array([r["sequence"] for r in records]))
    meta = {"schema_version": 1, "file": identity(args.output), "records": len(records),
            "columns": TOTAL, "dataset": "cpp1708",
            "definitions": "celfi/schema.py and celfi/features.py",
            "fits_labels_or_pools": False,
            "claim": ("frozen literature descriptor definitions applied to this benchmark's "
                      "sequence view; no label, fold or partition statistic enters these values")}
    args.output.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {args.output} ({meta['file']['bytes']} bytes)\n"
          "Next: scripts/extract_embeddings.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
