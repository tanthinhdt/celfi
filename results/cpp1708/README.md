# Saved CPP1708 evidence

The development selection and test evidence behind the published numbers,
copied unchanged from the run that produced them. Per-record files carry record
IDs, labels, groups and probabilities, but no sequences.

These files are kept exactly as generated, so they use the internal names of
the research workspace: **CelFi appears as "CePFi four descriptors" or
`post_cnn3_film__aac20_cksaap_ctdc_qso`**, and other rows named `CePFi` or
`cepfi_v3` are earlier in-house models, not CelFi. Nothing here was edited for
this release.

| File | Contents |
| --- | --- |
| `selection.json` | Per-fold AUROC, the five selected durations, the threshold curve over 0.01–0.99, the selected threshold and pooled development metrics |
| `development_oof.csv` | Out-of-fold probability for each of the 1,607 development records |
| `scoring_plan.json` | The frozen threshold, refit duration and checkpoint identities, as fixed before the test set was read |
| `test_scores/predictions.csv` | Test probability per record for all five refits (870 rows) |
| `test_scores/evidence.json` | Input identities and the single-pass scoring record |
| `test_report/REPORT.md` | The comparison report, including all 16 comparators and paired intervals |
| `test_report/metrics.csv` | One row per model, target and threshold policy, with confusion counts |
| `test_report/analysis.json` | The same results plus every interval, in full precision |
| `test_report/verification.json` | The report's own verification record |

## Headline numbers

Seed 11, threshold 0.43 (selected on development folds only):

| Target | AUROC | MCC | MCC at 0.5 |
| --- | ---: | ---: | ---: |
| Full test (174 records) | 0.9135 | 0.7125 | 0.7220 |
| Overlap-excluded (156 records) | 0.9069 | 0.7133 | — |

Development: mean fold AUROC 0.844579, mean fold MCC 0.5011 at the selected
threshold, refit duration 1 epoch.

Read [../../PROVENANCE.md](../../PROVENANCE.md) before quoting these. In
particular: this test partition had been scored by other models before, the
intervals condition on fixed refits and carry no multiplicity adjustment, and
the comparators are local refits rather than the numbers their papers report.

## Reproducing

`tests/test_celfi.py` recomputes the development selection and the primary
test metrics from the per-record files in this directory using the released
metric code, and asserts they match to 1e-12. Rerunning the fits themselves
needs `scripts/train.py`; CPU and GPU arithmetic differ slightly, so a rerun
reproduces the procedure and close numbers, not bit-identical probabilities.

Trained checkpoints are not included here.
