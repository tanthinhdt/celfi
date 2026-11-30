#!/usr/bin/env python3
"""Reconstruct the frozen CPP1708 split from the upstream GraphCPP release.

This repository ships the record index -- IDs, labels, similarity groups, fold
assignments and a sha256 per sequence -- but not the sequences themselves,
because the upstream release states no license. This script joins the
sequences back in from your own download and then verifies the result against
the recorded split manifest, so the rebuilt tables are byte-identical to the
ones every published number was computed on.

Download the three files from the pinned commit first:

    base=https://raw.githubusercontent.com/attilaimre99/GraphCPP/628c4fb9b9fc345f37bc2844ea2ed63efef6eea8/dataset/raw/2024-07-14-15-40-08
    mkdir -p upstream/graphcpp
    for f in train val test; do curl -fsSL "$base/$f.csv" -o "upstream/graphcpp/cpp1708_$f.csv"; done

Then:

    python3 scripts/rebuild_dataset.py --source upstream/graphcpp

Record IDs are `cpp1708:<subset>:<NNNNN>`, numbered from 1 in the row order of
each upstream file, which is how the curated table assigned them.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DATA = ROOT / "data" / "cpp1708"
SUBSETS = ("train", "val", "test")
#: sha256 of each upstream file at the pinned commit.
UPSTREAM = {
    "cpp1708_train.csv": "16295b4e7d54ccb20c0502048f02a1d157ceb29fbebb018b0b5871a84b5c515d",
    "cpp1708_val.csv": "229cc4ead639e6ba8689a41aea1fec46977889779150df0c45c75d6a361621cf",
    "cpp1708_test.csv": "799cea7af6196c3024c4c36015d477b103e9d9fa90cfe4d79cc2175805ca0e90",
}
COLUMNS = {
    "development": ["record_id", "sequence", "length", "label", "group_id", "fold",
                    "published_subset"],
    "test": ["record_id", "sequence", "length", "label", "group_id",
             "absent_from_our_development_pool"],
}


def file_sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_upstream(source, strict=True):
    """Map every upstream record ID to its uppercase sequence."""
    sequences = {}
    for subset in SUBSETS:
        path = Path(source) / f"cpp1708_{subset}.csv"
        if not path.is_file():
            raise FileNotFoundError(
                f"{path} is missing. See this script's docstring for the download commands.")
        digest = file_sha256(path)
        if digest != UPSTREAM[path.name]:
            message = (f"{path.name} has sha256 {digest}, expected {UPSTREAM[path.name]}; "
                       "this is not the pinned upstream revision")
            if strict:
                raise ValueError(message)
            print(f"WARNING: {message}", file=sys.stderr)
        with path.open(newline="") as stream:
            for index, row in enumerate(csv.DictReader(stream), start=1):
                sequences[f"cpp1708:{subset}:{index:05d}"] = row["sequence"].strip().upper()
    return sequences


def rebuild(partition, sequences):
    """Write one partition's table from the shipped index plus upstream sequences."""
    index = list(csv.DictReader((DATA / f"{partition}_index.csv").open(newline="")))
    columns = COLUMNS[partition]
    target = DATA / f"{partition}.csv"
    missing, mismatched = [], []
    rows = []
    for record in index:
        sequence = sequences.get(record["record_id"])
        if sequence is None:
            missing.append(record["record_id"])
            continue
        if (hashlib.sha256(sequence.encode("ascii")).hexdigest() != record["sequence_sha256"]
                or len(sequence) != int(record["length"])):
            mismatched.append(record["record_id"])
            continue
        rows.append([record["record_id"] if c == "record_id" else
                     sequence if c == "sequence" else record[c] for c in columns])
    if missing or mismatched:
        raise ValueError(
            f"{partition}: {len(missing)} records absent from the upstream files and "
            f"{len(mismatched)} with a different sequence. First few: "
            f"{(missing + mismatched)[:5]}")
    with target.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\r\n")
        writer.writerow(columns)
        writer.writerows(rows)
    return target, len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True,
                        help="directory holding cpp1708_{train,val,test}.csv")
    parser.add_argument("--allow-other-revision", action="store_true",
                        help="warn instead of failing when an upstream file's hash differs")
    args = parser.parse_args()

    manifest = json.loads((DATA / "manifest.json").read_text())
    sequences = read_upstream(args.source, strict=not args.allow_other_revision)
    print(f"read {len(sequences)} upstream records")

    failures = []
    for partition in ("development", "test"):
        path, count = rebuild(partition, sequences)
        expected = manifest["files"][path.name]
        actual = {"sha256": file_sha256(path), "bytes": path.stat().st_size}
        ok = actual == expected
        print(f"{path.name}: {count} rows, sha256 {actual['sha256'][:12]}... "
              f"{'matches' if ok else 'DOES NOT MATCH'} the frozen manifest")
        if not ok:
            failures.append(path.name)
    if failures:
        print(f"\nFAILED: {', '.join(failures)} differ from the frozen split.", file=sys.stderr)
        return 1
    print("\nThe rebuilt split is byte-identical to the frozen one. "
          "Next: scripts/prepare_descriptors.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
