# TxPert diagnostic writeup

## Scope

This note records the TxPert diagnostic metric recomputations performed on
2026-09-18/19 after the DE metrics in the existing `final_resultset` appeared
incorrect. These were evaluation experiments on saved TxPert predictions,
not new TxPert training runs.

## Diagnostic experiments performed

- Read and followed `DistributedscNOT/txpert_metric_computation.md`.
- Evaluated the canonical five-fold splits for Adamson, Norman, Replogle RPE1,
  and Replogle K562, using folds 0–4 for every dataset.
- Used the saved TxPert prediction artifacts from
  `/scratch/saigum/perturbation-model-reproducibility-20260807.zip` and the
  free GPU 1 for metric computation.
- Used strict per-condition DE-gene resolution against the available feature
  identifiers and retained exactly the top 20 resolved DE genes for DE-specific
  metrics.
- Validated prediction dimensions, split membership, condition cell counts,
  DE mappings, and equality between ordinary and DE-specific PCC/delta-PCC
  metrics.
- Used a deterministic common 2,048-cell reference sample for p-values because
  exact all-pairs computation was infeasible at the larger cell counts.
- Kept all recomputed outputs outside the old `final_resultset`; no existing
  final-result files were overwritten.

## Five-fold mean results

PCC-DE and delta-PCC-DE are computed on each condition's resolved top-20 DE
genes. W2 is the reported Wasserstein-2 distance. Lower is better for MSE,
DE-MSE, W2, and sign-flip percentage; higher is better for PCC and delta-PCC.

| Dataset | MSE | DE-MSE | W2 distance | PCC-DE20 | delta-PCC-DE20 | signflip-DE |
|---|---:|---:|---:|---:|---:|---:|
| Adamson | 0.009996 | 0.310039 | 23.914284 | 0.958279 | 0.745276 | 0.138860 |
| Norman | 0.001744 | 0.143354 | 14.075580 | 0.919769 | 0.617274 | 0.294544 |
| Replogle RPE1 | 0.010205 | 0.104932 | 29.020413 | 0.729173 | 0.681574 | 0.184036 |
| Replogle K562 | 0.005299 | 0.114176 | 29.544217 | 0.930550 | 0.641849 | 0.206268 |

## Current gains

- The previously reported zero DE metrics for Norman and Adamson were
  replaced by nonzero, resolved top-20 DE metrics.
- The old Replogle DE fields were suspiciously close to the ordinary metrics;
  the recomputation now produces distinct DE-MSE, PCC-DE, and delta-PCC-DE
  values.
- All 20 dataset/fold evaluations completed successfully.
- Every scored predicted condition had exactly 20 resolved DE genes.
- No scored condition had a cell-count mismatch, no prediction fell outside
  its held-out split, and no fold had ordinary PCC equal to PCC-DE or ordinary
  delta-PCC equal to delta-PCC-DE.
- Norman currently has the lowest global MSE and W2 distance. Adamson has the
  strongest mean PCC-DE and delta-PCC-DE. Replogle K562 has strong PCC-DE,
  while Replogle RPE1 has the lowest PCC-DE of the four datasets.

## Current losses and caveats

- The saved prediction artifacts do not cover every held-out perturbation:
  Adamson is missing 2, 1, 1, 1, and 0 conditions across folds 0–4;
  Norman is missing 0, 1, 2, 0, and 1; Replogle RPE1 is missing 3, 2, 1,
  2, and 1; and Replogle K562 is missing 1, 1, 1, 0, and 2. These gaps are
  recorded in each fold's `validation.json`; they were not silently counted as
  successful predictions.
- Adamson has the highest DE-MSE and largest DE-MSE fold variability.
- Norman's DE sign-flip percentage remains relatively high despite its strong
  global MSE and W2 performance.
- Replogle RPE1 has the weakest PCC-DE (0.729173), and both Replogle datasets
  have substantially larger W2 distances than Norman.
- P-values are deterministic approximations based on the shared 2,048-cell
  reference sample, not exact all-pairs p-values.
- These results diagnose and correct metric reporting; they do not establish a
  new trained-model improvement over TxPert.

## Output artifacts

- Combined Norman/Replogle results:
  `DistributedscNOT/benchmark_runs/txpert_recomputed_20260918/`
- Adamson results:
  `DistributedscNOT/benchmark_runs/txpert_recomputed_20260918_adamson/`
- Old-versus-recomputed comparison:
  `DistributedscNOT/final_resultset/txpert_recomputed_20260918_comparison.md`
- Metric evaluator:
  `DistributedscNOT/benchmark_runs/evaluate_saved_txpert_checkpoints.py`
