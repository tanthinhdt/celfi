# Provenance

Where every input and every published number in this repository comes from,
and what it does and does not support.

## Benchmark data

| Item | Value |
| --- | --- |
| Dataset | CPP1708 |
| Upstream source | [GraphCPP](https://doi.org/10.1111/bph.17388), commit [`628c4fb9b9fc`](https://github.com/attilaimre99/GraphCPP/tree/628c4fb9b9fc345f37bc2844ea2ed63efef6eea8/dataset/raw/2024-07-14-15-40-08) |
| Upstream files | `train.csv`, `val.csv`, `test.csv` (1,872 records in total) |
| Upstream license | None stated in the repository at that commit |
| Frozen development pool | 1,607 records (published train + val) |
| Frozen test set | 174 records, kept exactly as released |
| Second test target | 156 records, excluding historical development overlap |
| Grouping | local Smith-Waterman identity ≥ 0.80, normalized by the longer sequence, homopolymers merged |
| Folds | 5, grouped, seed 20261122 |

Exclusions applied before any model existed, and listed record by record in
[data/cpp1708/manifest.json](data/cpp1708/manifest.json): sequences outside the
20-letter residue view (77), sequences outside the 5–50 length contract (6),
duplicate sequence–label pairs (6), and two development records whose sequence
also appears in the published test set. The exclusions were applied to every
model equally.

Because upstream states no license, **sequences are not redistributed here.**
This repository ships the record index with a sha256 per sequence;
`scripts/rebuild_dataset.py` reconstructs the tables from your own download and
verifies them against the manifest hashes recorded below.

| Rebuilt file | sha256 | bytes |
| --- | --- | ---: |
| `development.csv` | `9dc8a3b35108013769075d2af7567e0c34cc241eab14007bb0c72b007b96372e` | 99,485 |
| `test.csv` | `b8d7073421b30e7e0cfb7a077a93832fff6bc2d7f5c18e29b6b5bede7742d8ea` | 9,741 |

The companion CPP1708 repository's current split has different membership from
the pinned commit used here; the commit, not the repository's present state, is
what these numbers refer to.

## Encoder

| Item | Value |
| --- | --- |
| Model | `EvolutionaryScale/esmc-300m-2024-12` |
| Revision | `a19d363f07313a10a64d08a2d6b41376a73df5c8` |
| Weight file | `data/weights/esmc_300m_2024_12_v0.pth`, sha256 `323dff9fbf3fef297a74f4f18b6528e6f2e599b0bcf72b6927516804015becea` |
| Representation | last hidden state, one state per residue, BOS/EOS and padding excluded, float32, no pooling |
| Role | **frozen**: never fine-tuned, never shown a label, fold or pooled statistic |
| License | EvolutionaryScale Cambrian Open License, non-commercial research use |

The architecture comes from the vendor module, but the weights are loaded from
a local file whose hash is checked against the value above, so the bytes behind
every state are the published ones. Truncation is refused, not applied.

## Descriptors

The 2,683-column schema in [celfi/schema.py](celfi/schema.py) holds the 32
reference descriptors plus ten literature blocks; two of those blocks (`paac`,
`apaac`) are reserved names that are never computed, and their columns stay
zero. They are kept because every saved checkpoint's descriptor interface
depends on the column positions. CelFi activates 1,707 of the columns: AAC20,
CKSAAP (gaps 0–3), CTDC (13 properties × 3 groups) and QSO (lags 1–4, weight
0.1).

The encoders in [celfi/features.py](celfi/features.py) are independent
reimplementations of published definitions, not upstream code. The numeric
reference tables (Grantham 1974, Schneider-Wrede 1994) are read from the
pinned [iFeature](https://github.com/Superzchen/iFeature) revision
`1442083e4a55afa80f82b65be4ef81c976b1282b`, which states no license, so
`scripts/fetch_reference_tables.py` downloads and hash-verifies them instead of
vendoring them. Biopython is pinned to 1.85 because a changed pK table would
silently change the charge and isoelectric-point descriptors.

Descriptor values are label-free and partition-free: each row is a pure
function of one sequence. Standardization is **not** part of the cache; the
scaler is fitted on each fitting partition alone.

## Protocol

1. Five grouped outer folds over the development pool, seed 11.
2. Per fold, whole similarity groups held out of the fitting part (seed
   `11 + fold`, 20%) select the epoch count by inner BCE; the model is then
   refit on the whole outer fitting set for that duration and predicts the
   held-out fold.
3. One threshold from the pooled out-of-fold predictions, maximizing mean fold
   MCC over 0.01–0.99 with ties favouring the value nearest 0.5. **Selected
   duration: 1 epoch (fold durations 1, 2, 1, 1, 1). Selected threshold: 0.43.
   Mean fold AUROC: 0.844579.**
4. Full refits from scratch on all 1,607 records for the median duration: seed
   11 primary, seeds 22/33/44/55 robustness, all sharing the threshold.
5. Each refit scores the test set in exactly one pass. Every checkpoint was
   saved, reloaded and re-predicted; the maximum replay difference across the
   published fits was **0.0**.

## Published results

From [results/cpp1708/](results/cpp1708/), seed 11 at threshold 0.43:

| Target | AUROC | MCC | MCC at 0.5 | Accuracy | Sensitivity | Specificity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full (174 records, 78 positive) | 0.9135 | 0.7125 | 0.7220 | 0.8563 | 0.8718 | 0.8438 |
| Subset (156 records, 60 positive) | 0.9069 | 0.7133 | — | 0.8590 | 0.8833 | 0.8438 |

[results/cpp1708/test_report/REPORT.md](results/cpp1708/test_report/REPORT.md)
compares these against 16 saved comparators — prior in-house models, eight
published-architecture refits, GraphCPP and PractiCPP refits, a ProtBERT–ESM-2
fusion reconstruction, and composition and charge floors — each on matched
record identities at its own saved development threshold. Those comparators
were refitted locally on this split; they are **not** the numbers those papers
report, which were obtained under different conditions.

### Limits

- **The test partition had been scored before** by other models in the parent
  research workspace. Treat this as repeated-use exploratory evidence.
- **Paired intervals in the saved report carry no multiplicity adjustment** and
  condition on fixed refits.
- **No model here is promoted by a test result.** The configuration was fixed
  on development evidence before test records were read.
- **Negative-label provenance is unspecified** in this benchmark, and the
  positive labels pool assays, cell types and concentrations.

## What is not in this release

Trained checkpoints (regenerate with `scripts/train.py`), the ablation and
interpretation studies that motivated the topology, the other candidate
benchmarks, and the parent research workspace's registry and reports.
