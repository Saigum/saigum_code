# Incomplete comparison metrics

Rechecked on 2026-10-18 (GEARS K562/RPE1 column added), on 2026-10-16 (State and PT-RAG Adamson columns, see "Changes on 2026-10-16") and on 2026-10-15 against `~/comparison_full.tex`, after the PT-RAG and OTGenePert K562/RPE1 column replacements and the Norman State/PT-RAG W2/EMD fill (see "Changes on 2026-10-15" below). Before that, rechecked on 2026-10-12 after the inference-only gap fill in `/scratch/saigum/DistributedscNOT/benchmark_runs/missing_metrics_inference_20261010/` and the State K562/RPE1 column replacement (see below). Per-fold values and source paths for every newly filled cell are in that directory's `out/new_cells.json`. The pre-update table is saved as `~/comparison_full.before_20261010.tex`.

This is the **(dataset, metric, model)** inventory. The required metrics are:
- MSE, DE MSE, PCC, DE PCC, ΔPCC, DE ΔPCC;
- sign-flip fraction and DE sign-flip fraction;
- one W2/EMD distance;
- six DEG recovery metrics: overlap, accuracy, precision, recall, F1 and Jaccard.

A W2/EMD slot counts as complete when **either** W2 or EMD is reported; the two values are not assumed equal. Average p-value, Sinkhorn, sliced Wasserstein and MMD are outside this inventory.

Each row means **every combination** of the listed datasets, metrics and models is incomplete. "All three" means Adamson, Replogle K562 Essential and Replogle RPE1 Essential.

| Dataset(s) | Metric(s) | Model(s) | Incomplete triples | Why still open |
|---|---|---|---:|---|
| (none) | | | 0 | |
| **Total in displayed model columns** | | | **0** | (was 139, then 38, then 30, then 8, then 4) |

## scLAMBDA column added to Norman (2026-10-19)

- The new-split checkpoints (`/scratch/saigum/runs/norman_single_gene_20261005/sclambda/runs/norman/fold_k/model/ckpt.pth`, byte-identical to `prior_run_artifacts`; train/val/test identical to the canonical 21-condition split; per-split cell counts match the training metadata) had been seeded but never evaluated. Evaluated on gnode074 (job 28188, `/scratch/saigum_2/runs/sclambda_norman_newsplit_20261019`) with scLAMBDA's own evaluator through `scripts/eval_sclambda_norman.py`, which makes the GENE+ctrl DE key win (rule 5; changes 47 conditions; DEG truth equals `deg_mean.truth_sets`). DEG ranks against the mean of all 7353 control cells; W2/EMD use all test cells against an equal number of predicted cells; average p-value not computed (`--`). All 21 test conditions per fold; 5 test genes without a hig2vec embedding are zero-filled.
- Previous table: `~/comparison_full.before_sclambda_norman_20261019.tex`.

## GEARS column added to K562 and RPE1 (2026-10-18)

- New column (no slots were open; the inventory stays at 0). Trained on the canonical five folds on gnode074 (`/scratch/saigum_2/runs/gears_replogle_20261016`; jobs 24323_0 for K562 fold 0, 25067 for the rest): the GEARS runner's worker mode from `/scratch/saigum/source/DistributedscNOT` (read-only), default hyperparameters (20 epochs), local canonical h5ads and GO priors (the 2026-10-07 attempt, job 10447, failed downloading `gene2go`), DE metadata not recomputed. GEARS' own per-perturbation test analyses were disabled (`scripts/train_gears_fold.py`; ~9.5 h per call on Replogle, output unused).
- Scored by `scripts/score_gears_fold.py`: reloads the saved model, predicts every test cell, and applies the TxPert-convention evaluator (as for OTGenePert) plus `deg_mean.py`. Average p-value is `--` (not computed).
- Coverage: perturbations whose target is not in GEARS' GO graph are dropped (C7orf26, C14orf178, RPS10-NUDT3, SEM1, FAU, FAM102B, AC118549.1, GNB1L, ALG1L): 216–218 of 218–219 K562 and 306–308 of 308–309 RPE1 test conditions per fold.
- Previous table: `~/comparison_full.before_gears_replogle_20261018.tex`.

## Changes on 2026-10-16, PT-RAG Adamson (last 4 slots filled)

- **PT-RAG, Adamson: whole column replaced** by a retrain on the canonical five folds (job 24061, `/scratch/saigum_2/runs/state_ptrag_adamson_20261014` on gnode074; 6000 steps, `--in-memory-x`, `compute_ptrag_metrics.py`). The retrieval bank holds only training perturbations (checked against each fold's `train_conds`; the only val/test overlap is `ctrl`). Top-20 DE genes, mean-based DEG, exact all-cell W2/EMD. Average p-value (not computed) and MMD (all-cell estimate) are `--`, as for State. This also replaces the previous column, which likely came from the pre-2026-10-05 leaky runs.
- **Coverage:** 13 Adamson perturbations have no GenePT embedding (AARS, ATP5B, CARS, DARS, Gal4-4(mod), ...), so PT-RAG scores 14/15/13/16/17 of the 18/17/17/17/17 test conditions. The caption notes this.
- Previous table: `~/comparison_full.before_ptrag_adamson_20261016.tex`. Per-fold values: `/scratch/saigum_2/runs/state_ptrag_adamson_20261014/results/runs/adamson/fold_k/ptrag/metrics/metrics.json`.

## Changes on 2026-10-16 (4 slots filled)

- **State, Adamson: whole column replaced** by re-evaluating the original step-6000 checkpoints (`/scratch/saigum/state_ptrag_checkpoints/adamson_fold_k_state.ckpt`, gnode074) with the current pipeline (`/scratch/saigum_2/runs/state_adamson_ckpteval_20261016`): resumed at step 6000 with zero further steps (weights verified identical), current canonical-fold setup, top-20 DE genes, mean-based DEG, exact all-cell W2/EMD, 18/17/17/17/17 test conditions. Average p-value and MMD are `--`, as on Replogle. The non-DE metrics agree with the previous column within one SD but not exactly (e.g. W2 30.70 vs 30.95), most likely because the old predictions used the best-validation checkpoint; replacing the whole column keeps it to one evaluation. Previous table: `~/comparison_full.before_state_adamson_20261016.tex`.

## Changes on 2026-10-15 (22 slots filled; run on gnode074 from the `/scratch/finish` copy)

The pre-update table is `~/comparison_full.before_ptrag_otgp_norman_20261015.tex`.

- **PT-RAG, K562/RPE1: whole column replaced** by a retrain on the canonical five folds (`/scratch/saigum_2/runs/ptrag_replogle_20261014` on gnode074; 6000 steps, `--in-memory-x`, `compute_ptrag_metrics.py`). Its DE metrics use the top-20 `rank_genes_groups_cov_all` genes, DEG is mean-based, and W2/EMD are exact all-cell. Average p-value (not computed) and MMD (all-cell estimate) are shown as `--`, as for State. Fills 8 DE slots.
- **OTGenePert, K562/RPE1: whole column replaced** by a retrain from the baseline template configs (only the h5ad, split, `go_root_path` and `output_dir` paths changed; the DE-weighted loss stays inert), scored with `ckpt_infer.py --scope txpert` and `deg_mean.py` (`/scratch/saigum_2/runs/otgenepert_replogle_20261014` on gnode074). Average p-value is `--` (not computed). Fills 12 DEG slots.
- **Coverage:** PT-RAG and OTGenePert score only perturbations whose target has a GenePT embedding: 212–215 of 218–219 K562 and 297–304 of 308–309 RPE1 test conditions per fold. Both models drop the same conditions (legacy symbols such as AARS, KARS, CD3EAP and ZNRD1). PT-RAG's alias map covers only 5 Norman symbols. Both captions note this.
- **Norman, State and PT-RAG W2/EMD:** the per-condition exact all-cell values (21 conditions per fold) averaged per fold; State uses folds 0–4 and PT-RAG folds 0, 1 and 3. Fills 2 slots. The caption notes that these are exact all-cell distances.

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

- **scLAMBDA:** column added on 2026-10-19 (see above).
- **Entmax + retrieval pretraining:** there is no new-split result, and no column is shown.
- **PT-RAG:** folds 2 and 4 failed during training. Its values use folds 0, 1 and 3.

## Known caveats

- **Entmax + retrieval pretraining DEG** (Adamson/K562/RPE1) is still the older **Welch-based** definition, so it is not comparable with the mean-based DEG in the other columns.
- **Lowmem evaluator bug:** `evaluate_prediction_artifact_lowmem.py` does not truncate `rank_genes_groups_cov_all` to the top 20, so its "DE" MSE/PCC/sign-flip equal the global values. Only its DEG fields (which use `top_non_dropout_de_20`) were used here. The table's TxPert K562/RPE1 DE values differ from their global values, so they are not affected.
- **PT-RAG GenePT coverage on Replogle:** 25 of 1092 K562 and 36 of 1543 RPE1 perturbation genes have no GenePT entry and will drop out of PT-RAG scoring when it is run.
- **GEARS Norman fold 0** used a different control-cell pairing (`cell_graphs.pkl` race in the original run), so its sign-flip reproduces to within 0.005 rather than exactly.
