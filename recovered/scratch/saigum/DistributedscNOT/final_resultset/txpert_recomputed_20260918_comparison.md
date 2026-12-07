<!-- RECOVERED from codex transcript /home2/saigum/.codex/sessions/2026/09/18/rollout-2026-09-18T15-20-36-01a0b3ec-d0a8-7122-aa72-8cb2d75d942c.jsonl ; original path /scratch/saigum/DistributedscNOT/final_resultset/txpert_recomputed_20260918_comparison.md (gnode071/gnode075 /scratch/saigum); replayed patches: add@2026-09-18T10:30:39, update@2026-09-18T10:39:20 -->
# TxPert metric recomputation — 2026-09-18

The existing `final_resultset` files were not overwritten. The recomputed outputs are available in:

- [Summary metrics](../benchmark_runs/txpert_recomputed_20260918/summary_metrics.csv)
- [Per-fold metrics](../benchmark_runs/txpert_recomputed_20260918/fold_metrics.csv)
- [Run metadata](../benchmark_runs/txpert_recomputed_20260918/run_metadata.json)
- [Adamson summary metrics](../benchmark_runs/txpert_recomputed_20260918_adamson/summary_metrics.csv)
- [Adamson per-fold metrics](../benchmark_runs/txpert_recomputed_20260918_adamson/fold_metrics.csv)
- [Adamson run metadata](../benchmark_runs/txpert_recomputed_20260918_adamson/run_metadata.json)

The table below compares selected DE metrics from the prior `final_resultset` against the recomputation.

| Dataset | Prior DE MSE | Recomputed DE MSE | Prior PCC-DE | Recomputed PCC-DE | Prior ΔPCC-DE | Recomputed ΔPCC-DE | Prior signflip-DE | Recomputed signflip-DE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Norman | 0.000000 | 0.143354 | 0.000000 | 0.919769 | 0.000000 | 0.617274 | 0.000000 | 0.294544 |
| Replogle RPE1 | 0.010205 | 0.104932 | 0.979480 | 0.729173 | 0.577175 | 0.681574 | 0.315377 | 0.184036 |
| Replogle K562 | 0.005299 | 0.114176 | 0.990406 | 0.930550 | 0.448534 | 0.641849 | 0.352874 | 0.206268 |
| Adamson | 0.000000 | 0.310039 | 0.000000 | 0.958279 | 0.000000 | 0.745276 | 0.000000 | 0.138860 |

Validation passed for all 20 folds: each scored predicted condition has exactly 20 resolved DE genes, no scored condition has a cell-count mismatch, and ordinary versus DE PCC/delta-PCC values are not identical. Saved-artifact conditions with no corresponding prediction are recorded per fold in `validation.json` and were not silently treated as scored.

P-values use a deterministic common 2,048-cell reference sample; this approximation and the GPU/runtime details are recorded in `run_metadata.json`.
