"""Load the benchmark split and the two derived caches, by record identity.

Nothing here computes features. Each loader joins a cache to the requested rows
on `record_id` **and** sequence, so a cache built for other records, or for the
same IDs with different sequences, is rejected rather than silently reused.
"""

import csv
import hashlib
import json

import numpy as np

from celfi.config import CACHE, DATA, ENCODER, EXPECTED, KEY
from celfi.schema import TOTAL, schema


def identity(path):
    """Content identity of a file: sha256 and size."""
    with open(path, "rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"sha256": digest, "bytes": path.stat().st_size}


def read_csv(path):
    with open(path, newline="") as stream:
        return list(csv.DictReader(stream))


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as stream:
        json.dump(obj, stream, indent=2, allow_nan=False)
        stream.write("\n")


def manifest():
    return json.loads((DATA / "manifest.json").read_text())


def load_split(partition="development"):
    """The frozen rows of one partition, verified against the split manifest.

    Run `scripts/rebuild_dataset.py` first: this repository ships the record
    index (IDs, labels, groups, folds) but not the sequences, which are
    reconstructed from the upstream GraphCPP release.
    """
    if partition not in ("development", "test"):
        raise ValueError("Unknown CPP1708 partition")
    path = DATA / f"{partition}.csv"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} is missing. Run scripts/rebuild_dataset.py to reconstruct the "
            "frozen split from the pinned upstream release.")
    saved = manifest()
    if identity(path) != saved["files"][path.name]:
        raise ValueError(f"CPP1708 {partition} identity differs from the manifest")
    rows = read_csv(path)
    if len(rows) != EXPECTED[partition] or len({r["record_id"] for r in rows}) != len(rows):
        raise ValueError(f"Unexpected CPP1708 {partition} membership")
    for row in rows:
        if len(row["sequence"]) != int(row["length"]):
            raise ValueError(f"Sequence length disagrees for {row['record_id']}")
    if partition == "development":
        groups = {}
        for row in rows:
            if groups.setdefault(row["group_id"], row["fold"]) != row["fold"]:
                raise ValueError("Group straddles folds")
        if {r["fold"] for r in rows} != set("01234"):
            raise ValueError("Unexpected fold labels")
    elif sum(r["absent_from_our_development_pool"] == "1" for r in rows) != EXPECTED["test_absent"]:
        raise ValueError("The historical-overlap subset changed")
    return rows, saved


def all_records():
    """Development then test: the order every derived cache is built in."""
    development, _ = load_split("development")
    test, _ = load_split("test")
    return development + test


def cache_indices(rows, ids, sequences):
    """Positions of `rows` inside a cache, checking the sequence of each one."""
    lookup = {key: i for i, key in enumerate(ids)}
    if len(lookup) != len(ids) or len(sequences) != len(ids):
        raise ValueError("Cache has duplicate IDs or malformed metadata")
    missing = {r["record_id"] for r in rows} - set(lookup)
    if missing:
        raise ValueError(f"{len(missing)} requested records are absent from the cache")
    indices = [lookup[r["record_id"]] for r in rows]
    if any(sequences[i] != r["sequence"] for i, r in zip(indices, rows)):
        raise ValueError("Cache sequence identities differ")
    return indices


#: Descriptor cache written by `scripts/prepare_descriptors.py`.
DESCRIPTOR_CACHE = CACHE / "descriptors" / "cpp1708.npz"
#: Frozen residue-state cache written by `scripts/extract_embeddings.py`.
TOKEN_CACHE = CACHE / "embeddings" / KEY


def load_descriptors(rows):
    """The 2,683-column descriptor matrix for `rows`, in their order."""
    path = DESCRIPTOR_CACHE
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing. Run scripts/prepare_descriptors.py.")
    saved = json.loads(path.with_suffix(".json").read_text())
    if identity(path) != saved["file"]:
        raise ValueError("Descriptor cache drift")
    names, _ = schema()
    with np.load(path, allow_pickle=False) as data:
        if tuple(data["names"]) != names:
            raise ValueError("Descriptor schema mismatch")
        ix = cache_indices(rows, data["record_ids"].tolist(), data["sequences"].tolist())
        values = data["values"][ix].copy()
    if values.shape != (len(rows), TOTAL) or not np.isfinite(values).all():
        raise ValueError("Malformed descriptor matrix")
    return values, names, identity(path.with_suffix(".json"))


def load_tokens(rows):
    """Frozen ESM-C residue states for `rows`: one state per residue, no pooling."""
    directory = TOKEN_CACHE
    path = directory / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing. Run scripts/extract_embeddings.py.")
    saved = json.loads(path.read_text())
    contract = {"encoder_key": KEY, "model": ENCODER["model"], "revision": ENCODER["revision"],
                "dimension": ENCODER["dimension"], "layer": ENCODER["layer"],
                "pooling": ENCODER["pooling"], "kind": "content_tokens", "dtype": "float32",
                "truncation": "reject", "input_contract": "canonical_residue_sequence_v1"}
    if any(saved[key] != value for key, value in contract.items()):
        raise ValueError("Frozen encoder contract differs")
    for name, expected in saved["files"].items():
        if identity(directory / name) != expected:
            raise ValueError(f"Corrupt encoder cache member: {name}")
    stored = json.loads((directory / "inputs.json").read_text())
    ix = cache_indices(rows, [r["record_id"] for r in stored], [r["sequence"] for r in stored])
    values = np.load(directory / "tokens.npy", mmap_mode="r", allow_pickle=False)
    offsets = np.load(directory / "offsets.npy", allow_pickle=False)
    if (values.dtype != np.float32 or values.shape[1] != ENCODER["dimension"]
            or offsets.dtype != np.int64 or offsets.shape != (len(stored) + 1,)
            or offsets[0] != 0 or offsets[-1] != len(values) or (np.diff(offsets) <= 0).any()):
        raise ValueError("Malformed packed residue states")
    selected = [values[offsets[i]:offsets[i + 1]] for i in ix]
    if any(len(x) != len(r["sequence"]) or not np.isfinite(x).all() for x, r in zip(selected, rows)):
        raise ValueError("Invalid residue states: one state per residue is required")
    return {KEY: selected}, identity(path)


def load_inputs(partition="development"):
    """Everything one partition needs: rows, descriptors, names, streams, identities."""
    rows, _ = load_split(partition)
    matrix, names, descriptor_identity = load_descriptors(rows)
    streams, token_identity = load_tokens(rows)
    return rows, matrix, names, streams, {"descriptors": descriptor_identity,
                                          "encoder": token_identity}
