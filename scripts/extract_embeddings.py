#!/usr/bin/env python3
"""Extract and freeze ESM-C 300M residue states for every benchmark record.

The encoder is frozen: it is never fine-tuned and never sees a label or a fold,
so one cache serves every fold and both partitions. BOS and EOS are stripped,
leaving exactly one float32 state per residue.

    export CELFI_ESMC_WEIGHTS=/path/to/esmc_300m_2024_12_v0.pth
    python3 scripts/extract_embeddings.py --device cuda

The weights are not redistributed here: download them from the model
repository recorded in `celfi.config.ENCODER` at its pinned revision. They
carry the EvolutionaryScale Cambrian Open License (non-commercial research
use), which is separate from this repository's MIT license. The file's sha256
is checked before use.
"""

import argparse
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from celfi.data import TOKEN_CACHE, all_records  # noqa: E402
from celfi.embeddings import encode, publish, weights_path  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", help="ESM-C 300M .pth file (default: $CELFI_ESMC_WEIGHTS)")
    parser.add_argument("--device", default="cpu", help="cpu or cuda[:N] (default: cpu)")
    parser.add_argument("--output", type=Path, default=TOKEN_CACHE)
    parser.add_argument("--limit", type=int, help="dry run on the first N records; writes nothing")
    args = parser.parse_args()

    weights = weights_path(args.weights)
    records = all_records()
    if args.limit:
        records = records[:args.limit]
    print(f"encoding {len(records)} records on {args.device}")
    arrays = encode(records, weights, args.device)
    if args.limit:
        print(f"dry run complete: {[len(a) for a in arrays]} states, "
              f"width {arrays[0].shape[1]}; nothing written")
        return 0

    import numpy as np
    import torch

    manifest = publish(args.output, records, arrays,
                       extra={"environment": {"python": sys.version, "numpy": np.__version__,
                                              "torch": str(torch.__version__),
                                              "host": platform.node(), "device": args.device}})
    print(f"wrote {args.output}: shape {manifest['shape']}, "
          f"token counts {manifest['token_counts']}\nNext: scripts/train.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
