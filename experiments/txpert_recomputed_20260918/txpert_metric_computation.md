<!-- RECOVERED from codex transcript /home2/saigum/.codex/sessions/2026/09/07/rollout-2026-09-07T15-48-57-01a07b60-d0ee-7cc0-b70f-ae74be5f096d.jsonl ; original path /scratch/saigum/txpert_metric_computation.md (gnode071/gnode075 /scratch/saigum); replayed patches: add@2026-09-18T09:50:11 -->
# TxPert metric recomputation handoff

## Objective

Recompute TxPert evaluation metrics for the canonical five-fold splits, keeping the
new results separate from the existing `final_resultset/` values:

- `adamson`, folds `0–4`
- `norman`, folds `0–4`
- `replogle_rpe1_essential`, folds `0–4`
- `replogle_k562_essential`, folds `0–4`

The user is specifically suspicious of the existing TxPert metrics because
`pcc` and `pcc_de` are exactly equal for some tasks. Do not overwrite the old
report until the recomputed per-fold outputs and DE-gene mapping have been
validated.

This document is a handoff only. No GPU job has been launched for this request.

## Current workspace state

The current checkout contains:

```text
/scratch/saigum/DistributedscNOT
```

The active shared evaluator is:

```text
/scratch/saigum/DistributedscNOT/benchmark_runs/evaluate_saved_txpert_checkpoints.py
```

The expected TxPert checkout is:

```text
/scratch/saigum/TxPert
```

However, `/scratch/saigum/TxPert` was not present in the current workspace
snapshot. Check whether it is mounted, renamed, or needs to be restored before
running prediction mode. The old direct evaluator path used in an earlier
workspace snapshot was:

```text
/scratch/saigum/TxPert/scripts/evaluate_txpert_otgenepert_metrics.py
```

Do not assume that earlier patches to that file exist in the current checkout;
inspect and patch the currently available evaluator.

## Metrics to recompute

For every dataset/fold, compute at least these metrics:

Higher-is-better:

- `test/pseudo_bulked_pcc`
- `test/pseudo_bulked_pcc_de`
- `test/pseudo_bulked_delta_pcc`
- `test/pseudo_bulked_delta_pcc_de`
- `test/signflip_percentage`
- `test/singflip_percentage_de` (retain this existing spelling for compatibility)

Lower-is-better:

- `test/mse`
- `test/de_mse`
- `test/wass2_dist`
- `test/emd_dist`
- `test/sinkhorn_dist`
- `test/sliced_wasserstein_dist`
- `test/mmd`
- `test/avg_pvalue`

The current evaluator writes these fields in
`ot_gene_pert_metrics.json`. It does not currently write the `test/deg_*`
overlap metrics; add those only if the surrounding result schema requires them,
and document the addition.

## Inputs and split definitions

Source H5AD files:

```text
/scratch/saigum/DistributedscNOT/datasets/adamson/adamson/perturb_processed_embeddings.h5ad
/scratch/saigum/DistributedscNOT/datasets/norman/norman/perturb_processed_embeddings.h5ad
/scratch/saigum/DistributedscNOT/datasets/replogle_rpe1_essential/replogle_rpe1_essential/perturb_processed_embeddings.h5ad
/scratch/saigum/DistributedscNOT/datasets/replogle_k562_essential/replogle_k562_essential/perturb_processed_embeddings.h5ad
```

Canonical split JSONs are expected under:

```text
/scratch/saigum/TxPert/fixed_split_artifacts_20260708/canonical_json/<dataset>/fold_<fold>.json
```

The canonical five-fold manifest used by the DistributedscNOT setup scripts is
also under the `benchmark_runs/fivefold_reruns/` tree. Confirm that the selected
TxPert split JSONs match the canonical manifest before evaluation.

Previously inspected Replogle data has condition names like:

```text
K562_AARS+ctrl_1+1
rpe1_AARS+ctrl_1+1
```

and split conditions like `AARS+ctrl`. Validate the exact spelling against both
the prediction dictionary and `test_adata.obs["condition"]`.

## Critical DE-gene requirements

The old DE metrics were unreliable when DE rankings contained Ensembl IDs but
the H5AD `var_names` contained gene symbols. The evaluator must resolve each
ranked gene against all of:

1. `adata.var_names`
2. `adata.var["gene_name"]`
3. `adata.var["ensembl_id"]`

Use the top 20 ranked DE genes per held-out perturbation. Do not silently score
with an empty DE index. Before calculating metrics, fail loudly or record a
hard failure if any predicted held-out condition has no resolved DE genes.

The Replogle datasets require special attention because their rank-group keys
include the cell line and `+ctrl`, while the perturbation identity may be
represented as `AARS` or `AARS+ctrl` elsewhere. Preserve raw condition names if
the prediction dictionary uses them; otherwise normalize both predictions and
test observations through one explicit alias map. Never normalize only one side.

For every fold, log or assert:

- number of held-out test conditions;
- number of predicted conditions;
- number of conditions with a DE mapping;
- number of resolved DE genes per condition, expected to be 20;
- any duplicate, missing, or unmatched condition names.

## Recommended evaluation workflow

1. Inspect the TxPert checkout, model checkpoints, prediction artifacts, split
   JSONs, and current evaluator before launching anything.
2. Determine whether `test_results.pkl` already exists for every dataset/fold.
   If so, use the evaluator's `--skip-predict` mode and recompute metrics only.
3. If predictions are absent but trained checkpoints exist, run TxPert inference
   using the available free GPU. Do not retrain unless checkpoints are missing.
4. Patch the evaluator's dataset argument choices if necessary. The current
   `evaluate_saved_txpert_checkpoints.py` CLI was written with choices for
   `adamson`, `dixit`, and `norman`; it must accept
   `replogle_rpe1_essential` and `replogle_k562_essential` before this run.
5. Write results to a new directory, for example:

   ```text
   /scratch/saigum/DistributedscNOT/benchmark_runs/txpert_recomputed_YYYYMMDD
   ```

   Do not write into the old evaluation directory or overwrite
   `final_resultset/` during the first pass.
6. Run folds serially on the free GPU unless there is a confirmed reason to
   parallelize. Set `CUDA_VISIBLE_DEVICES` explicitly so the job cannot use an
   occupied GPU accidentally.
7. Inspect all fold logs and aggregate only successful, validated folds.

Example command after validating the TxPert root, run name, and prediction
availability:

```bash
cd /scratch/saigum/DistributedscNOT

CUDA_VISIBLE_DEVICES=<free-gpu-id> \
/home2/saigum/envs/gts/bin/python \
  benchmark_runs/evaluate_saved_txpert_checkpoints.py \
  --txpert-root /scratch/saigum/TxPert \
  --distributedscnot-root /scratch/saigum/DistributedscNOT \
  --run-name <validated-txpert-run-name> \
  --datasets adamson norman replogle_rpe1_essential replogle_k562_essential \
  --folds 0 1 2 3 4 \
  --python-bin /home2/saigum/envs/gts/bin/python \
  --output-root /scratch/saigum/DistributedscNOT/benchmark_runs/txpert_recomputed_YYYYMMDD \
  --skip-predict
```

Remove `--skip-predict` only when trained checkpoints are present but prediction
artifacts are not. Confirm the evaluator's prediction command and checkpoint
locations before doing so.

## Expected outputs

For each dataset/fold, expect:

```text
<output-root>/runs/<dataset>/txpert/fold_<fold>/ot_gene_pert_metrics.json
```

If inference is run by the shared evaluator, predictions are expected under:

```text
<output-root>/predictions/<dataset>/fold_<fold>/test_results.pkl
```

Aggregates should be written under the output root, typically:

```text
<output-root>/fold_metrics.csv
<output-root>/fold_metrics.json
<output-root>/summary_metrics.csv
<output-root>/summary_metrics.json
```

There should be 20 dataset/fold rows: 4 datasets × 5 folds. Preserve the full
per-fold records so any suspicious aggregate can be traced back to its input.

## Validation checklist before updating final results

- All 20 requested folds have either a validated result or an explicit failure
  record.
- Every fold uses the intended canonical split.
- Predictions and ground truth contain equivalent numbers of cells for each
  evaluated condition; metric code should compare matched condition/cell sets
  according to its established sampling/alignment procedure.
- Every predicted held-out condition has a non-empty, correctly resolved top-20
  DE-gene index.
- `test/de_mse`, `test/pseudo_bulked_pcc_de`, and
  `test/pseudo_bulked_delta_pcc_de` are not default zeros caused by missing DE
  indices.
- Exact equality between PCC and PCC-DE is investigated across all folds. It is
  not automatically impossible, but widespread equality is a red flag for an
  indexing, masking, or metric-call bug.
- Compare ordinary and DE-only metric array shapes before aggregation. The
  evaluator's safe Pearson helper returns `0` for empty, constant, or mismatched
  vectors, so those cases must be reported rather than treated as valid scores.
- Record the evaluator commit/file version, TxPert checkpoint path, Python
  environment, GPU ID, command line, and log directory.
- Only after validation, create a separate comparison/update file for
  `final_resultset/`; keep the original values recoverable.

## Existing related files to inspect

```text
/scratch/saigum/DistributedscNOT/benchmark_runs/evaluate_saved_txpert_checkpoints.py
/scratch/saigum/DistributedscNOT/scripts/setup_txpert_fixed_splits.py
/scratch/saigum/DistributedscNOT/scripts/orchestrate_txpert_fixed_splits.py
/scratch/saigum/DistributedscNOT/benchmark_runs/txpert_otgenepert_metrics_eval_20260711
/scratch/saigum/DistributedscNOT/stor/final_resultset/txpert_consolidation_audit.json
/scratch/saigum/DistributedscNOT/stor/final_resultset/txpert_metric_updates.csv
/scratch/saigum/DistributedscNOT/final_resultset/txpert_consolidation_audit.json
/scratch/saigum/DistributedscNOT/final_resultset/txpert_metric_updates.csv
```

The setup/orchestration scripts default to `adamson`, `norman`, and `dixit` in
their current form, so do not use those defaults for this request without
explicitly adding and validating the two Replogle datasets.
