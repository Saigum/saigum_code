<!-- RECOVERED from transcript /home2/saigum/.claude/projects/-scratch-saigum-DistributedscNOT/03a0c672-5b10-4e09-9985-8d32a9784ae4.jsonl at 2026-10-10T13:39:24.548Z; original path /scratch/saigum/DistributedscNOT/incomplete_metric_triples.md on gnode071; history replayed in order: Write@2026-10-10T13:39:24.548Z; python-patch@2026-10-12T04:22:08.584Z; may differ from final version if later edited outside the transcripts. final version identical to ~/incomplete_metric_triples.md -->
# Incomplete comparison metrics

Rechecked on 2026-10-12 against `~/comparison_full.tex`, after the inference-only gap fill in `/scratch/saigum/DistributedscNOT/benchmark_runs/missing_metrics_inference_20261010/` and the State K562/RPE1 column replacement (see below). Per-fold values and source paths for every newly filled cell are in that directory's `out/new_cells.json`. The pre-update table is saved as `~/comparison_full.before_20261010.tex`.

This is the **(dataset, metric, model)** inventory. The required metrics are:
- MSE, DE MSE, PCC, DE PCC, ΔPCC, DE ΔPCC;
- sign-flip fraction and DE sign-flip fraction;
- one W2/EMD distance;
- six DEG recovery metrics: overlap, accuracy, precision, recall, F1 and Jaccard.

A W2/EMD slot counts as complete when **either** W2 or EMD is reported; the two values are not assumed equal. Average p-value, Sinkhorn, sliced Wasserstein and MMD are outside this inventory.

Each row means **every combination** of the listed datasets, metrics and models is incomplete. "All three" means Adamson, Replogle K562 Essential and Replogle RPE1 Essential.

| Dataset(s) | Metric(s) | Model(s) | Incomplete triples | Why still open |
|---|---|---|---:|---|
| Adamson | DE MSE; DE PCC; DE ΔPCC; DE sign-flip fraction | State, PT-RAG | 8 | The original predictions are on gnode075 (rijulsaigal scratch), which is not accessible; their stored DE fields equal the global values (top-20 truncation bug). |
| Replogle K562, Replogle RPE1 | DE MSE; DE PCC; DE ΔPCC; DE sign-flip fraction | PT-RAG | 8 | Never run on Replogle with a valid DE evaluator. Launcher ready, not yet run: `/scratch/saigum_2/run_ptrag_replogle_array.sbatch` (run root `/scratch/saigum_2/runs/ptrag_replogle_20261012`, setup generated). |
| Replogle K562, Replogle RPE1 | DEG overlap; accuracy; precision; recall; F1; Jaccard | OTGenePert | 12 | No OTGenePert K562/RPE1 checkpoints were found on gnode071 (none in `benchmark_runs/**/baseline`, nor in any zip). Training is not allowed, so this needs the weights. |
| Norman, new split | W2/EMD | State, PT-RAG | 2 | Held at the user's request. Verified per-fold values exist on gnode074, in `.../state_ptrag/results_rerun_20261007/runs/norman/fold_k/{state,ptrag}/metrics/per_condition.csv`. |
| **Total in displayed model columns** | | | **30** | (was 139, then 38) |

## Filled on 2026-10-10 (101 of the 139 slots)

All of these are inference only; nothing was trained. DEG recovery uses the **mean-based** definition: truth = `top_non_dropout_de_20`, and predicted = the |truth| genes with the largest |predicted mean − control mean|. The scorer is `score_de` / `effect_rank_de` from `~/ada_ws/scLAMBDA/scripts/evaluate_prediction_artifact_lowmem.py`.

- **TAR, Adamson/K562/RPE1:**
  - PCC is computed from deterministic predicted means (control mean + Δ). This construction reproduces the table's existing TAR column exactly.
  - W2/EMD come from shrink-0.3 generated cells, the same generator as the Norman TAR column.
  - DEG uses deterministic means.
  - Scope is TxPert-convention.
- **C0-TA, all four datasets:** DEG comes from reloading the saved checkpoints.
  - Adamson/K562/RPE1 use TxPert-convention scope and reproduce `c0_rescore/c0_target_aligned` metrics exactly.
  - Norman uses native scope on the new split and reproduces the native run's metrics within sampling noise.
- **scLAMBDA, all three:** DE sign-flip and DEG, from checkpoint inference in `benchmark_runs/sclambda_inference_20261010`. MSE, PCC and DE-MSE reproduce the existing values within 0.2%.
- **OTGenePert, Adamson:** DEG from the zipped checkpoints, native scope. The reloaded MSE, DE-MSE and W2 match `final_resultset` within sampling noise.
- **TxPert, Adamson:** DEG from the saved `test_results.pkl` in the reproducibility zip.
- **TAR, Norman:** DEG from shrink-0.3 cells, as for its other Norman metrics.
- **TxPert, Norman:** DEG from new-split checkpoint inference.
- **GEARS, Norman:** DEG from model inference. Sign-flip and DE sign-flip are taken from the existing `per_pert_deeper_metrics.csv` (1 − frac_correct_direction_all / _20), and the inference reproduces them.

## State column replaced on K562 and RPE1 (2026-10-12)

Every State cell in the K562 and RPE1 tables now comes from the 2026-10-11 retrain in `/scratch/saigum_2/runs/state_replogle_20261010` (`run_state_replogle_array.sbatch`: canonical five-fold splits identical to the other columns', 6000 steps, `compute_ptrag_metrics.py`). Its metrics use top-20 `rank_genes_groups_cov_all` DE genes (TxPert convention), mean-based DEG, and exact all-cell W2/EMD; 219/218 (K562) and 309/308 (RPE1) test conditions per fold. Replacing the whole column keeps it to one run. Average p-value (not computed) and MMD (all-cell estimate, not comparable with the bounded-sample MMD of other columns) are shown as `--`. Script: `scripts/replace_state_replogle.py`; per-fold values in `out/state_replogle_cells.json`; previous table at `~/comparison_full.before_state_replogle_20261012.tex`.

## Other changes to the Norman table

- **TxPert column replaced:** the previous values came from the **old** split (30–31 conditions). It is now rescored from the new-split checkpoints in `benchmark_runs/txpert_norman_newsplit_eval_20261010`. That run used the validation-selected `last.ckpt` and scored 20–21 conditions per fold; RHOXF2BB, KIAA1804 and IER5L are absent from TxPert's gene set.
- **OTGenePert column added.** Its earlier test fields were zero placeholders, caused by the ctrl+X / X+ctrl orientation bug. It is now rescored from `/scratch/saigum/otgenepert_norman_newsplit_checkpoints` using:
  - the relabelled single-gene h5ad, which reproduces the checkpoint's 4239-gene QC space;
  - the new split, with 19–21 conditions scored per fold.

  Folds 2–4 configs were rebuilt from fold 0 by substituting the fold index; that rule reproduces fold 1 exactly. Its average p-value is not computed.
- **Norman DE-key rule:** 47 single genes have DE keys in both orientations, and their gene sets differ. All Norman DEG and DE metrics now use the **X+ctrl** key, matching `relabel_mapping.json` and main.py.
- **GEARS DEG truth:** GEARS' processed h5ad has its own recomputed DE sets. Its DEG was rescored against the same truth as the other models.

## Whole-model and fold gaps on Norman (not counted above)

- **scLAMBDA:** there is no held-out new-split test artifact, and no column is shown.
- **Entmax + retrieval pretraining:** there is no new-split result, and no column is shown.
- **PT-RAG:** folds 2 and 4 failed during training. Its values use folds 0, 1 and 3.

## Known caveats

- **Entmax + retrieval pretraining DEG** (Adamson/K562/RPE1) is still the older **Welch-based** definition, so it is not comparable with the mean-based DEG in the other columns.
- **Lowmem evaluator bug:** `evaluate_prediction_artifact_lowmem.py` does not truncate `rank_genes_groups_cov_all` to the top 20, so its "DE" MSE/PCC/sign-flip equal the global values. Only its DEG fields (which use `top_non_dropout_de_20`) were used here. The table's TxPert K562/RPE1 DE values differ from their global values, so they are not affected.
- **PT-RAG GenePT coverage on Replogle:** 25 of 1092 K562 and 36 of 1543 RPE1 perturbation genes have no GenePT entry and will drop out of PT-RAG scoring when it is run.
- **GEARS Norman fold 0** used a different control-cell pairing (`cell_graphs.pkl` race in the original run), so its sign-flip reproduces to within 0.005 rather than exactly.
