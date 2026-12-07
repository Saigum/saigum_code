# scLAMBDA smoke test: Adamson fold 0

**Status: PASS.** Every stage ran end to end: train for 1 epoch, then the lowmem test evaluator, then the 2026-10-10 DE-signflip/DEG scorer.

All three runs finished on GPU 0 inside the interactive allocation, before it ended, so no rerun or sbatch job was needed. Nothing in src/ was modified.

## What ran
Commands are in `run.sh`. Logs are in `run.log`, with progress bars stripped. Heavy outputs (ckpt, pred_means.npz) are in the scratchpad `smoke_out/sclambda/`.

| Step | Code | Wall time |
|---|---|---|
| 1. Train, 1 epoch (bs 64, seed 1, latent 30, hidden 512, lambda_mi 200, hig2vec 1000-d) | `src/scLAMBDA/scripts/run_sclambda_train_eval_task.py` calls `run_sclambda_fixed_split.py`, given `--python-bin python_epochs1.sh`, which appends `--epochs 1`. `--skip-inference` skips the 09-07 best-effort non-lowmem inference, which the table did not use. | 1 m 37 s (one epoch took 35 s) |
| 2. Held-out test evaluator | `src/scLAMBDA/scripts/evaluate_sclambda_fixed_split_test_lowmem.py`, with the same flags as the 09-07 `inference_only_orchestrator`: `--prediction-batch-size 64 --prediction-control-cells 0 --deg-control-cells 1024 --distribution-sample-size 0` | 7 m 29 s, mostly exact all-cell W2/EMD |
| 3. DE sign-flip and mean-based DEG | `recovered/.../sclambda_inference_20261010/scripts/sclambda_infer_score.py`, run with `python -I` as in `run_queue.sh`, through `infer_score_wrapper.py` | 1 m 44 s |

**Coverage:**
- Train warns "zero-filling 3 missing gene embeddings (ATP5B, SLMO2, SRPR)", the same as the 09-07 log.
- The lowmem evaluator scores 18 test conditions over 8530 test cells and 24263 controls, the same as 09-07 fold 0.
- The 10-10 scorer reports `split_equals_canonical=true` and scores 18 of 18 conditions, with 18 DEG conditions scored.

**Reproducibility check:** the two evaluators agree with each other.
- MSE: 0.0160996 in both.
- PCC: 0.97276 in both.
- DE MSE: 0.46177 (lowmem) vs 0.46181 (10-10 scorer).

**Sanity:** all values are finite. After 1 epoch, delta-PCC is about 0 and DEG overlap is 0. That is expected for a model this undertrained; these are smoke values, not table values.

**Metric keys:**
- Lowmem evaluator:
  - `test/mse`, `de_mse`, `pseudo_bulked_pcc`, `pseudo_bulked_pcc_de`, `pseudo_bulked_delta_pcc`, `pseudo_bulked_delta_pcc_de`
  - `signflip_percentage`, `singflip_percentage_de`
  - `wass2_dist`, `emd_dist`, `sinkhorn_dist`, `sliced_wasserstein_dist`, `mmd`
  - `deg_*`, `n_test_conditions`
- 10-10 scorer:
  - `test/{mse,de_mse,pcc,pcc_de,delta_pcc,delta_pcc_de,delta_pcc_mean,delta_pcc_mean_de,signflip,signflip_de}` (each with `_n`)
  - `test/deg_{overlap,accuracy,precision,recall,f1,jaccard,true_count,predicted_count,scored_conditions}`

Small outputs are copied to `metrics/`.

## Changed arguments
There is no config file. The real per-fold arguments are in `experiments/sclambda_fixed_splits_20260907/run_root/runs/adamson/fold_0/run_metadata.json`. The diff of my run_metadata.json against it:
- `data_path`: `/scratch/saigum/DistributedscNOT/datasets/adamson/...` → `/scratch/saigum_code/data/datasets/adamson/adamson/perturb_processed_embeddings.h5ad`
- `split_path`: `/scratch/saigum/scLAMBDA/runs/.../splits/adamson/fold_0.json` → `/scratch/saigum_code/data/splits/adamson/fold_0.json`. The train, val and test sets are identical; only the key names differ (`*_conds` vs train/val/test).
- `gene_embeddings` → `/scratch/saigum_code/data/gembeddings/hig2vec_human_1000dim.pth`
- `epochs`: 50 → 1
- The output dirs moved to the scratchpad.

Every other field is unchanged, including n_cells 68603, n_genes 5060 and split cell counts 56607/3466/8530.

For the 10-10 scorer, its `run-root/splits/adamson/fold_0.json` is the 09-07 copy from `experiments/.../run_root/splits`, and `--canonical-split-root` is `/scratch/saigum_code/data/splits`.

## Wrappers (no source edits)
- **`python_epochs1.sh`:** appends `--epochs 1` only when the task runner calls `run_sclambda_fixed_split.py`. Argparse takes the last value.
- **`infer_score_wrapper.py`:** loads `sclambda_infer_score.py` unchanged and redirects three module constants:
  - `SCLAMBDA_REPO` (`~/ada_ws/scLAMBDA`) → `src/scLAMBDA_ada_ws`
  - `SCORER` → `src/scLAMBDA_ada_ws/scripts/evaluate_prediction_artifact_lowmem.py`
  - `DIST_REPO` (`/scratch/saigum/DistributedscNOT`, absent on this node) → `src/DistributedscNOT_finish4_infer`, which has the same d44cb8 `evaluate_saved_txpert_checkpoints.py` as `src/DistributedscNOT`.
- **Lowmem evaluator:** it needed no wrapper. Its default `--distributedscnot-root` (`parents[2]/DistributedscNOT`) already resolves to `src/DistributedscNOT`.

## Imports resolved (`__file__`, non-site-packages)
- **Train:**
  - `__main__` → `src/scLAMBDA/scripts/run_sclambda_fixed_split.py`
  - `sclambda`, `sclambda.{model,networks,retrieval,utils}` → `src/scLAMBDA/sclambda/...`
- **Lowmem evaluator:**
  - `sclambda.*` and `run_sclambda_fixed_split` → `src/scLAMBDA/...`
  - `benchmark_runs.evaluate_saved_txpert_checkpoints` → `src/DistributedscNOT/benchmark_runs/...`
- **10-10 scorer:**
  - `sclambda.*` and `run_sclambda_fixed_split` → `src/scLAMBDA_ada_ws/...`
  - `lowmem_scorer` (loaded by path) → `src/scLAMBDA_ada_ws/scripts/evaluate_prediction_artifact_lowmem.py`
  - `benchmark_runs.evaluate_saved_txpert_checkpoints` → `src/DistributedscNOT_finish4_infer/...`
- **Third-party:** torch, anndata, scanpy, ot, ignite and sklearn come from `/home2/saigum/envs/gts` site-packages. scLAMBDA is not pip-installed in gts; the original also imported it from its repo through `sys.path`.

## Code identity
Every file executed has sha256 equal to PROVENANCE and to its surviving original source:
| file executed/imported | sha256 (12) | in PROVENANCE | == recorded | original src | src exists | src sha == |
|---|---|---|---|---|---|---|
| recovered/scratch/saigum/DistributedscNOT/benchmark_runs/sclambda_inference_20261010/scripts/sclambda_infer_score.py | 3228a4db4a0a | yes | True | /tmp/claude-3339/-scratch-finish/1da5abee-48cd-4da7-85e2-9e34c0c34ea6/scratchpad/recovered/table/scratch/saigum/DistributedscNOT/benchmark_runs/sclambda_inference_20261010/scripts/sclambda_infer_score.py | True | True |
| src/DistributedscNOT/benchmark_runs/evaluate_saved_txpert_checkpoints.py | d44cb813a097 | yes | True | /scratch/saigum_2/DistributedscNOT/benchmark_runs/evaluate_saved_txpert_checkpoints.py | True | True |
| src/DistributedscNOT_finish4_infer/benchmark_runs/evaluate_saved_txpert_checkpoints.py | d44cb813a097 | yes | True | /scratch/finish/4_otgenepert_deg_replogle/code/DistributedscNOT_original/benchmark_runs/evaluate_saved_txpert_checkpoints.py | True | True |
| src/scLAMBDA/sclambda/__init__.py | 4f8362eddd05 | yes | True | /scratch/saigum/source/scLAMBDA/sclambda/__init__.py | True | True |
| src/scLAMBDA/sclambda/model.py | fe66ecbe3c01 | yes | True | /scratch/saigum/source/scLAMBDA/sclambda/model.py | True | True |
| src/scLAMBDA/sclambda/networks.py | 4aa39cbd2c11 | yes | True | /scratch/saigum/source/scLAMBDA/sclambda/networks.py | True | True |
| src/scLAMBDA/sclambda/retrieval.py | 27897f8b07c3 | yes | True | /scratch/saigum/source/scLAMBDA/sclambda/retrieval.py | True | True |
| src/scLAMBDA/sclambda/utils.py | 22a3c1376322 | yes | True | /scratch/saigum/source/scLAMBDA/sclambda/utils.py | True | True |
| src/scLAMBDA/scripts/evaluate_sclambda_fixed_split_test_lowmem.py | 6b2e5dfb0fe8 | yes | True | /scratch/saigum/source/scLAMBDA/scripts/evaluate_sclambda_fixed_split_test_lowmem.py | True | True |
| src/scLAMBDA/scripts/run_sclambda_fixed_split.py | c780941e45af | yes | True | /scratch/saigum/source/scLAMBDA/scripts/run_sclambda_fixed_split.py | True | True |
| src/scLAMBDA/scripts/run_sclambda_train_eval_task.py | 1a127ba1c234 | yes | True | /scratch/saigum/source/scLAMBDA/scripts/run_sclambda_train_eval_task.py | True | True |
| src/scLAMBDA_ada_ws/sclambda/__init__.py | 4f8362eddd05 | yes | True | /home2/saigum/ada_ws/scLAMBDA/sclambda/__init__.py | True | True |
| src/scLAMBDA_ada_ws/sclambda/model.py | fe66ecbe3c01 | yes | True | /home2/saigum/ada_ws/scLAMBDA/sclambda/model.py | True | True |
| src/scLAMBDA_ada_ws/sclambda/networks.py | 4aa39cbd2c11 | yes | True | /home2/saigum/ada_ws/scLAMBDA/sclambda/networks.py | True | True |
| src/scLAMBDA_ada_ws/sclambda/retrieval.py | 27897f8b07c3 | yes | True | /home2/saigum/ada_ws/scLAMBDA/sclambda/retrieval.py | True | True |
| src/scLAMBDA_ada_ws/sclambda/utils.py | 22a3c1376322 | yes | True | /home2/saigum/ada_ws/scLAMBDA/sclambda/utils.py | True | True |
| src/scLAMBDA_ada_ws/scripts/evaluate_prediction_artifact_lowmem.py | 92c09c805b52 | yes | True | /home2/saigum/ada_ws/scLAMBDA/scripts/evaluate_prediction_artifact_lowmem.py | True | True |
| src/scLAMBDA_ada_ws/scripts/run_sclambda_fixed_split.py | c780941e45af | yes | True | /home2/saigum/ada_ws/scLAMBDA/scripts/run_sclambda_fixed_split.py | True | True |

(`sclambda_infer_score.py` is a transcript-recovered file. Its PROVENANCE "src" is a recovery scratch copy, not a gnode071 original, so its identity cannot be checked beyond the replay.)

## Which scLAMBDA copy
- **09-07 training:** it ran `/scratch/saigum/scLAMBDA/scripts/run_sclambda_fixed_split.py` on gnode075 (task log `node_local_orchestrator/task_logs/adamson_fold_0.log`).
  - `src/scLAMBDA` is the bundle copy of that tree. PROVENANCE describes it as "bundle 2026-10-06 copy of gnode071/gnode075 /scratch/saigum/scLAMBDA", and its `sclambda/` package is marked "Trained scLAMBDA Adamson/K562/RPE1".
  - The training code is the same in both copies: `run_sclambda_fixed_split.py` and all of `sclambda/*.py` are byte-identical between `src/scLAMBDA` and `src/scLAMBDA_ada_ws`.
- **`src/scLAMBDA_ada_ws` vs `~/ada_ws/scLAMBDA`:** it is a byte-identical substitute. `diff -rq` finds no differing file; `~/ada_ws` only has extra demos, README.md, runs/, txpert_logged_metrics and `__pycache__`.
- **The two copies differ in these scripts:**
  - `evaluate_sclambda_fixed_split_test_lowmem.py`: bundle 6b2e5d vs ada_ws e9779e. The bundle version adds `--distributedscnot-root`, kNN p-values and Ensembl→symbol DE resolution.
  - `de_metrics.py`
  - `evaluate_sclambda_fixed_split_test.py`

## Problems / caveats
1. **The bundle lowmem evaluator is probably newer than the one that ran on 09-07.** All five 09-07 `evaluation/runs/adamson/fold_k/sclambda_test_metrics.json` have `de_mse = 0` and DE PCC = 0. The current bundle lowmem gives non-zero DE fields (0.46). Folds 0 and 4 were also produced by the non-lowmem evaluator: they have avg_pvalue and no `pvalue_skipped`. This matches the README, which says the table took DE MSE/PCC/ΔPCC from the 09-13 recompute and DE sign-flip and DEG from the 10-10 scorer. The exact 09-07 lowmem bytes cannot be recovered.
2. **Hard-coded absent paths:**
   - `evaluate_prediction_artifact_lowmem.py` inserts `/scratch/saigum/scLAMBDA` and `/scratch/saigum/DistributedscNOT`.
   - `sclambda_infer_score.py` uses `/scratch/saigum/DistributedscNOT` and `Path.home()/ada_ws`.
   - Both scripts need the redirects above to run from `/scratch/saigum_code` alone.
3. **The 09-13 DE-only recompute script** (the source of the table's scLAMBDA DE MSE/PCC/ΔPCC) was not part of this smoke test.
4. **Nothing is missing from `/scratch/saigum_code`** for this pipeline. All data came from `data/`: the h5ad, the splits and the hig2vec symlink.
5. `python -I` ignores PYTHONDONTWRITEBYTECODE. My run therefore wrote `__pycache__` into src/scLAMBDA_ada_ws/{scripts,sclambda} , src/DistributedscNOT_finish4_infer/benchmark_runs and recovered/.../sclambda_inference_20261010/scripts. I deleted all four afterwards, and run.sh now passes `-B`.
