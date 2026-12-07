# GEARS smoke test: Adamson fold 0

Status: **PASS** (train for 1 epoch → predict → TxPert-convention metrics and mean-based DEG)

## What ran
- `smoke_gears.sbatch` (Slurm job **28560**: gnode074, 1 GPU, 4 CPU, 32G) runs `run.sh`. `run.sh` follows `experiments/gears_replogle_20261016/run_gears_replogle_gnode074.sbatch` stage by stage:
  1. prep heredoc (`stage_gears_resources` + `PertData.load` builds `data/adamson/data_pyg/cell_graphs.pkl`). This ran in the first, interactive attempt; the job reused its output.
  2. Split-pickle heredoc (`G.build_custom_split_pickle(data/splits/adamson/fold_0.json → smoke_out/gears/splits/adamson/fold_0.pkl)`).
  3. `train_gears_fold.py` in worker mode with `--skip-de-recompute --epochs 1`.
  4. `score_gears_fold.py`.
- Wall time: 8m12s for the job (worker 214 s including training; the rest is scoring). Prep (cell_graphs, 82 conditions, 2.7 GB) took a few minutes in the interactive attempt.
- No downloads: "Found local copy..." throughout. GO priors come from `/scratch/saigum_code/data/gears_data`, linked into `smoke_out/gears/data`.
- Test set: 18 held-out conditions. GEARS dropped 2 that are not in the GO graph (`SLMO2+ctrl`, `TIMM23+ctrl`; see `gears_dropped_conditions.json`). The other 16 were predicted and scored (`n_scored_conditions`=16, `deg_scored_conditions`=16, 7353 test cells).
- Evaluator: `experiments/gears_replogle_20261016/scripts/score_gears_fold.py`. It calls `evaluate_saved_txpert_checkpoints.py` (TxPert-convention MSE/PCC/ΔPCC/sign-flip/W2/EMD, top-20 rank_genes_groups_cov_all DE) and `missing_metrics_inference_20261010/scripts/deg_mean.py` (mean-based DEG against real control), both from `src/DistributedscNOT_finish4_infer/benchmark_runs`.
- Metric keys produced (`metrics.json`): test/mse, de_mse, pseudo_bulked_pcc(_de), pseudo_bulked_delta_pcc(_de), signflip_percentage, singflip_percentage_de, wass2_dist, emd_dist, sinkhorn_dist, sliced_wasserstein_dist, mmd, deg_overlap/accuracy/precision/recall/f1/jaccard, deg_true/predicted_count and the n_* counts.
- DE values differ from the global ones (mse 0.0075 vs de_mse 0.275; pcc 0.987 vs pcc_de 0.925). All values are finite. These are smoke values, not table values. The runner's own `summary.json` is also copied here.

## Config vs the real config
GEARS has no config file. The per-fold record is `experiments/gears_replogle_20261016/fold_configs/replogle_k562_essential/fold_0.json`, which uses the runner argparse defaults. There is no Adamson GEARS column built from this code, so the closest real config is the Replogle fold config with the same launcher and flags. Changed:
- `--epochs` 20→1;
- dataset `adamson` instead of replogle_*;
- paths: split JSON `/scratch/saigum_code/data/splits/adamson/fold_0.json`, `--gears-resource-dir /scratch/saigum_code/data/gears_data`, the h5ad `/scratch/saigum_code/data/datasets/adamson/adamson/perturb_processed_embeddings.h5ad` (linked as `data/adamson/perturb_processed.h5ad`, as the launcher does), and all output/data/cache roots under smoke_out/gears.

All other hyperparameters are defaults (batch 32, test batch 128, lr 1e-3, wd 5e-4, hidden 64, ...). `--skip-de-recompute` and `--device cuda` are the same as the launcher.

## Which code tree / which `gears`
- The original launcher sets `PYTHONPATH=$SRC/benchmark_runs:$SRC` with `SRC=/scratch/saigum/source/DistributedscNOT`. Both `train_gears_fold.py` and `score_gears_fold.py` hard-code `sys.path.insert(0, "/scratch/saigum/source/DistributedscNOT/benchmark_runs")`. The original therefore imported the **patched GEARS fork** `.../benchmark_runs/gears`, not site-packages `gears` (`/home2/saigum/envs/gts/lib/python3.10/site-packages/gears`, which is what a plain `import gears` resolves to). The smoke test does the same with the consolidated tree `src/DistributedscNOT_saigum_source`.
- That original path still exists on gnode074, so the two scripts would silently import `/scratch/saigum`. **`pathmap_run.py`** is a smoke-only wrapper, documented in its docstring. It runs each script's source text unchanged on disk, but maps `/scratch/saigum/source/DistributedscNOT` → `/scratch/saigum_code/src/DistributedscNOT_saigum_source` and `/scratch/finish/4_otgenepert_deg_replogle/code/DistributedscNOT_original` → `/scratch/saigum_code/src/DistributedscNOT_finish4_infer`. It prints each substitution (`[pathmap]` lines in run.log). For the prep and split heredocs, run.sh passes the saigum_code SRC instead.
- Imports resolved (`[module]` lines in run.log, plus `imports.tsv`):
  - gears, gears.gears/.inference/.pertdata/.model/.data_utils/.utils → `/scratch/saigum_code/src/DistributedscNOT_saigum_source/benchmark_runs/gears/`;
  - run_gears_fixed_split_benchmark and benchmark_runs.otgenepert_benchmark_common → the same tree;
  - TX/DM (evaluate_saved_txpert_checkpoints, deg_mean) are loaded by `importlib` from the mapped `src/DistributedscNOT_finish4_infer` path. They are not registered in sys.modules, so they show as "not loaded"; the mapped path is in the `[pathmap]` line;
  - torch and torch_geometric come from gts site-packages.
  - Nothing came from /scratch/saigum*, /scratch/finish.
- As instructed, the run used `src/DistributedscNOT_saigum_source`, not `src/DistributedscNOT`.

## Code identity
All 14 files hash-match PROVENANCE and the still-existing originals: the runner, its gears fork, the common module, the two scripts and the scorer dependencies. Neither tree has a `benchmark_runs/__init__.py`, so both import it as a namespace package. Full table: `code_identity.tsv`.

<details><summary>table</summary>

| file executed | sha256 = PROVENANCE | original src (exists) | sha256 = original now |
|---|---|---|---|
| experiments/gears_replogle_20261016/scripts/score_gears_fold.py | yes | /scratch/saigum_2/runs/gears_replogle_20261016/scripts/score_gears_fold.py (yes) | yes |
| experiments/gears_replogle_20261016/scripts/train_gears_fold.py | yes | /scratch/saigum_2/runs/gears_replogle_20261016/scripts/train_gears_fold.py (yes) | yes |
| src/DistributedscNOT_finish4_infer/benchmark_runs/evaluate_saved_txpert_checkpoints.py | yes | /scratch/finish/4_otgenepert_deg_replogle/code/DistributedscNOT_original/benchmark_runs/evaluate_saved_txpert_checkpoints.py (yes) | yes |
| src/DistributedscNOT_finish4_infer/benchmark_runs/missing_metrics_inference_20261010/scripts/deg_mean.py | yes | /scratch/finish/4_otgenepert_deg_replogle/code/DistributedscNOT_original/benchmark_runs/missing_metrics_inference_20261010/scripts/deg_mean.py (yes) | yes |
| src/DistributedscNOT_saigum_source/benchmark_runs/gears/__init__.py | yes | /scratch/saigum/source/DistributedscNOT/benchmark_runs/gears/__init__.py (yes) | yes |
| src/DistributedscNOT_saigum_source/benchmark_runs/gears/data_utils.py | yes | /scratch/saigum/source/DistributedscNOT/benchmark_runs/gears/data_utils.py (yes) | yes |
| src/DistributedscNOT_saigum_source/benchmark_runs/gears/gears.py | yes | /scratch/saigum/source/DistributedscNOT/benchmark_runs/gears/gears.py (yes) | yes |
| src/DistributedscNOT_saigum_source/benchmark_runs/gears/inference.py | yes | /scratch/saigum/source/DistributedscNOT/benchmark_runs/gears/inference.py (yes) | yes |
| src/DistributedscNOT_saigum_source/benchmark_runs/gears/model.py | yes | /scratch/saigum/source/DistributedscNOT/benchmark_runs/gears/model.py (yes) | yes |
| src/DistributedscNOT_saigum_source/benchmark_runs/gears/pertdata.py | yes | /scratch/saigum/source/DistributedscNOT/benchmark_runs/gears/pertdata.py (yes) | yes |
| src/DistributedscNOT_saigum_source/benchmark_runs/gears/utils.py | yes | /scratch/saigum/source/DistributedscNOT/benchmark_runs/gears/utils.py (yes) | yes |
| src/DistributedscNOT_saigum_source/benchmark_runs/gears/version.py | yes | /scratch/saigum/source/DistributedscNOT/benchmark_runs/gears/version.py (yes) | yes |
| src/DistributedscNOT_saigum_source/benchmark_runs/otgenepert_benchmark_common.py | yes | /scratch/saigum/source/DistributedscNOT/benchmark_runs/otgenepert_benchmark_common.py (yes) | yes |
| src/DistributedscNOT_saigum_source/benchmark_runs/run_gears_fixed_split_benchmark.py | yes | /scratch/saigum/source/DistributedscNOT/benchmark_runs/run_gears_fixed_split_benchmark.py (yes) | yes |
</details>

## Problems / notes
- The first attempt ran interactively on GPU 2 and finished prep, split and training. The allocation ended during scoring (exit 137); that log is `run.interactive_attempt.log`. The Slurm job retrained from a fresh fold dir and scored. `run.sh` was changed to skip prep when cell_graphs.pkl exists and to no longer set CUDA_VISIBLE_DEVICES.
- Nothing missing from /scratch/saigum_code for GEARS. `data/gears_data/*` are symlinks to `/scratch/saigum/inputs/gears_data` (data).
