# CelFi

Cell-penetrating peptide (CPP) prediction from a frozen protein language model
and conventional sequence descriptors, conditioned on each other by two FiLM
layers.

CelFi takes one peptide sequence (5–50 standard residues) and returns a CPP
probability. It combines **frozen ESM-C 300M residue states** with **1,707
conventional descriptor values** (AAC20, CKSAAP, CTDC, QSO). The descriptors
condition the residue states through a FiLM layer; a joint Transformer mixes
them; a depthwise residue CNN adds local structure; and the global CLS summary
conditions those pooled local features through a second FiLM layer before
classification. The protein language model is never fine-tuned: 1.81M
parameters are trained, of which ~0.80M are active in this configuration.

On the published CPP1708 test set (174 records), the primary seed-11 refit
reaches **AUROC 0.913** and **MCC 0.712** at the development-selected threshold
of 0.43. Read [the caveats](#how-to-read-the-numbers) before quoting those.

- [Architecture](docs/ARCHITECTURE.md) — the full data path, block-by-block
- [Provenance](PROVENANCE.md) — where the data, weights and numbers come from
- [Results](results/cpp1708/test_report/REPORT.md) — the saved benchmark report

## Install

Python 3.10+ and a PyTorch build matching your platform:

```sh
python3 -m venv .venv && . .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or a CUDA index
pip install -r requirements.txt
pip install -e .
```

Extracting residue states additionally needs the ESM-C SDK
(`pip install esm`) and the ESM-C 300M weights; see step 3 below.

## Reproduce the benchmark

The pipeline is four preparation steps and two model steps. Each step verifies
its inputs by sha256 and refuses to continue on any drift, so a mismatch stops
the run instead of quietly changing a number.

```sh
# 1. descriptor reference tables (published distance matrices, fetched not vendored)
python3 scripts/fetch_reference_tables.py

# 2. the benchmark split: join upstream sequences into the shipped record index
base=https://raw.githubusercontent.com/attilaimre99/GraphCPP/628c4fb9b9fc345f37bc2844ea2ed63efef6eea8/dataset/raw/2024-07-14-15-40-08
mkdir -p upstream/graphcpp
for f in train val test; do curl -fsSL "$base/$f.csv" -o "upstream/graphcpp/cpp1708_$f.csv"; done
python3 scripts/rebuild_dataset.py --source upstream/graphcpp

# 3. frozen encoder states (weights are not redistributed; see PROVENANCE.md)
export CELFI_ESMC_WEIGHTS=/path/to/esmc_300m_2024_12_v0.pth
python3 scripts/extract_embeddings.py --device cuda

# 4. the descriptor cache
python3 scripts/prepare_descriptors.py

# 5. fit: five-fold duration selection, one threshold, five full refits
python3 scripts/train.py --device cuda --output runs/development

# 6. score the test set once
python3 scripts/evaluate.py --run runs/development
```

Steps 1, 2 and 4 are CPU-only and take a few minutes. Step 3 is the only one
that really wants a GPU. Training is small: the selected duration is one to two
epochs over 1,607 records.

### What a rerun reproduces

Steps 1–4 are exactly reproducible: the rebuilt split is byte-identical to the
frozen one, and the descriptor matrix matches the published cache to 0.0.
Steps 5–6 reproduce the *procedure*, not bit-identical probabilities, because
CPU and GPU floating-point arithmetic differ and the early-stopping choice can
land on a different epoch for a fold. A full CPU rerun of this pipeline
selected the same threshold (0.43) and the same one-epoch refit duration, and
scored **AUROC 0.903 / MCC 0.663** on the full test target against the
published **0.9135 / 0.7125**. Expect that order of difference, and prefer the
saved evidence in [results/](results/cpp1708/) when quoting numbers.

### Predict new peptides

```sh
export CELFI_ESMC_WEIGHTS=/path/to/esmc_300m_2024_12_v0.pth
python3 scripts/predict.py --checkpoint runs/development/refits/11/checkpoint.pt \
    --sequences GRKKRRQRRRPQ RQIKIWFQNRRMKWKK
```

Trained checkpoints are **not** included in this repository. Run `train.py` to
produce them, or ask the authors.

## What is in here

| Path | Contents |
| --- | --- |
| [celfi/model.py](celfi/model.py) | The architecture, end to end |
| [celfi/config.py](celfi/config.py) | Every frozen hyperparameter and identity |
| [celfi/training.py](celfi/training.py) | Fitting, inference, checkpoint I/O |
| [celfi/schema.py](celfi/schema.py), [celfi/features.py](celfi/features.py), [celfi/descriptors.py](celfi/descriptors.py) | The 2,683-column descriptor schema and its definitions |
| [celfi/embeddings.py](celfi/embeddings.py) | Frozen ESM-C extraction and its cache format |
| [celfi/splits.py](celfi/splits.py) | Grouped folds and grouped inner splits |
| [celfi/metrics.py](celfi/metrics.py), [celfi/bootstrap.py](celfi/bootstrap.py) | Exact metrics, the threshold rule, group bootstrap |
| [data/cpp1708/](data/cpp1708/) | The record index and split manifest |
| [results/cpp1708/](results/cpp1708/) | Saved development selection and test evidence |
| [scripts/](scripts/) | The pipeline above |
| [tests/](tests/) | Checks that the released code reproduces the saved evidence |

Run the tests with `python3 -m pytest tests -q` once steps 1–2 are done. They
check the descriptor schema, the metric and threshold rules against the saved
development selection, the parameter counts, and that the model's
initialization is reproducible from a seed.

## The benchmark data

CPP1708 comes from the [GraphCPP](https://doi.org/10.1111/bph.17388) release at
pinned commit `628c4fb9b9fc`. That upstream repository states no license, so
**the sequences are not redistributed here.** What this repository ships is the
record index: IDs, labels, similarity groups, fold assignments and a sha256 per
sequence. `scripts/rebuild_dataset.py` joins your own upstream download back in
and verifies the result against the frozen split manifest, so the rebuilt
tables are byte-identical to the ones every number here was computed on.

The frozen split holds **1,607 development records** (the published train and
validation partitions) and **174 test records**, after removing sequences
outside the 20-letter residue view, sequences outside the 5–50 length contract,
duplicate sequence–label pairs, and development records whose sequence also
appears in the published test set. The published test set itself is kept
exactly as released. Grouping is by local Smith-Waterman identity ≥ 0.80
normalized by the longer sequence, with homopolymers merged; groups never
straddle a fold or an inner-validation boundary. Full counts and the complete
exclusion lists are in [data/cpp1708/manifest.json](data/cpp1708/manifest.json).

## How to read the numbers

These qualifications are part of the result, not disclaimers around it.

- **The test set had been scored before.** Earlier studies in the parent
  research workspace evaluated other models on this same published test
  partition, so this evaluation is a repeated, exploratory test use, not a
  single-use held-out estimate.
- **Two targets are reported.** The full 174 records, and a 156-record subset
  excluding records whose sequence also appears in the project's historical
  development pool. Both appear in the saved report.
- **Intervals condition on fixed refits.** The bootstrap resamples whole
  similarity groups of test records. It does not capture variability from
  retraining, and carries no multiplicity adjustment.
- **Negative-label provenance is unspecified** in this benchmark. A "non-CPP"
  label here does not certify a measured absence of uptake.
- **One threshold, chosen on development data only** (0.43, maximizing mean
  fold MCC), is frozen before test records are read. Metrics at a fixed 0.5 are
  reported alongside.
- **Uptake is not a single property.** Labels pool assays, cell types and
  concentrations, so a score is a prediction about this label definition, not
  about delivery in a particular experiment.

## License

Code in this repository: [MIT](LICENSE).

Two dependencies carry their own, different terms, and neither is
redistributed here:

- **ESM-C 300M weights** — EvolutionaryScale Cambrian Open License,
  **non-commercial research use**. Fetched by you in step 3.
- **CPP1708 sequences** and the **iFeature reference tables** — no license
  stated upstream. Fetched by you in steps 1–2.

## Citation

Please cite the CelFi manuscript (in review) and the GraphCPP dataset paper
(Imre et al., *British Journal of Pharmacology*, 2024,
[doi:10.1111/bph.17388](https://doi.org/10.1111/bph.17388)) for the benchmark.
