#!/usr/bin/env python3
"""Download the pinned residue-distance tables the QSO block needs.

The tables are published literature values (Grantham 1974, Schneider-Wrede
1994) distributed in the iFeature repository, which states no license at the
pinned revision, so they are fetched here rather than redistributed. Only the
numeric tables are read; no upstream code is downloaded or executed.

    python3 scripts/fetch_reference_tables.py

Every file's sha256 is checked against the pinned value and a mismatch is
refused, so a changed upstream table cannot silently change a descriptor.
"""

import argparse
import hashlib
from pathlib import Path
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "celfi" / "reference_tables"
REVISION = "1442083e4a55afa80f82b65be4ef81c976b1282b"
BASE = f"https://raw.githubusercontent.com/Superzchen/iFeature/{REVISION}/data"

#: Tables CelFi's four descriptor blocks require.
REQUIRED = {
    "Grantham.txt": "0601da1c368d0d530af61cf083695d018e9c4ae47233e6d08f02399c55820d10",
    "Schneider-Wrede.txt": "41df88a840bfcb188448707ea8cd96df9bbc7ee5deb6edef8c8807aabbe1ef56",
}
#: Needed only by encoders in `celfi.features` that CelFi does not use.
OPTIONAL = {
    "PAAC.txt": "23c4878a9356ab8d095a2da76205357d18804c3224c53ca9801218cdb4a66519",
    "blosum62.txt": "2ec620f13186e9279fa85f3fdb0c63801254a26521cf86285c51cc8c5ac50be3",
}


def fetch(name, expected, destination):
    target = destination / name
    if target.is_file():
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        if digest == expected:
            print(f"{name}: already present and verified")
            return True
        print(f"{name}: present but sha256 is {digest[:12]}..., refetching", file=sys.stderr)
    url = f"{BASE}/{name}"
    with urllib.request.urlopen(url, timeout=60) as response:  # noqa: S310 - pinned https URL
        payload = response.read()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != expected:
        print(f"{name}: FAILED, sha256 {digest} != pinned {expected}", file=sys.stderr)
        return False
    destination.mkdir(parents=True, exist_ok=True)
    target.write_bytes(payload)
    print(f"{name}: {len(payload)} bytes, sha256 verified")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--all", action="store_true",
                        help="also fetch tables only the unused encoders need")
    parser.add_argument("--destination", type=Path, default=DESTINATION)
    args = parser.parse_args()

    wanted = {**REQUIRED, **(OPTIONAL if args.all else {})}
    print(f"iFeature revision {REVISION} -> {args.destination}")
    results = [fetch(name, digest, args.destination) for name, digest in sorted(wanted.items())]
    if not all(results):
        print("\nSome tables could not be verified; descriptors would be wrong.", file=sys.stderr)
        return 1
    print("\nAll tables verified. Next: scripts/rebuild_dataset.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
