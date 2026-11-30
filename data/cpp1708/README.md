# CPP1708 benchmark split

The sequences are **not** in this directory. The upstream GraphCPP release
states no license, so this repository ships the record index only, and
`scripts/rebuild_dataset.py` joins your own download back in and verifies the
result against `manifest.json`.

| File | Contents |
| --- | --- |
| `development_index.csv` | 1,607 development records: ID, length, label, similarity group, fold, published subset, sha256 of the sequence |
| `test_index.csv` | 174 test records: ID, length, label, similarity group, the historical-overlap flag, sha256 of the sequence |
| `manifest.json` | The frozen split: counts, every exclusion listed by record ID, grouping and fold policy, and the sha256 of each rebuilt table |
| `development.csv`, `test.csv` | Written by the rebuild script. Not tracked by git. |

## Columns after rebuilding

`development.csv`: `record_id, sequence, length, label, group_id, fold, published_subset`

`test.csv`: `record_id, sequence, length, label, group_id, absent_from_our_development_pool`

- `label` — 1 for CPP, 0 for non-CPP, as released upstream.
- `group_id` — similarity cluster. Sequences at ≥ 0.80 local Smith-Waterman
  identity (normalized by the longer sequence) share a group, and groups are
  never split across a fold or inner-validation boundary. Development groups
  are prefixed `c`, test groups `t`.
- `fold` — one of 0–4, assigned whole groups at a time, balanced on size and
  class (seed 20261122).
- `published_subset` — whether the record came from the upstream `train` or
  `val` partition. Both form one development pool here.
- `absent_from_our_development_pool` — 1 for the 156 test records whose
  sequence does not appear in the parent project's historical development pool.
  These form the second reported test target.

Record IDs are `cpp1708:<subset>:<NNNNN>`, numbered from 1 in the row order of
the corresponding upstream file.

## Counts

| | Records | Positive | Negative |
| --- | ---: | ---: | ---: |
| Development | 1,607 | 781 | 826 |
| Test (full) | 174 | 78 | 96 |
| Test (overlap excluded) | 156 | 60 | 96 |

See [../../PROVENANCE.md](../../PROVENANCE.md) for the exclusions, the upstream
commit and the label caveats.
