# OTGenePert — Adamson fold-0 smoke test

Status: **PASS** (train with `src/DistributedscNOT` -> `ckpt_infer.py` native scope -> `rescore_native_deg.py`, plus a 1-epoch train with `src/DistributedscNOT_finish4_train`; all exit 0)

Ran as Slurm job **28567** (`smoke_tests/_common/smoke_dscnot.sbatch`, gnode074, 1x RTX 2080 Ti, 4 CPU threads), 2026-10-19. The sbatch rewrote `run.sh` only for `CUDA_VISIBLE_DEVICES` and the thread counts (`logs/run_slurm.sh`). RESULT.md and `code_identity.md` were written 2026-10-21 from the saved logs and metrics; the checkpoints stayed in node-local smoke_out.

## Commands / wall time — see `run.sh`
1. Train (main tree): `cd src/DistributedscNOT && python -u main.py --config_path smoke_tests/otgenepert/fold_0_smoke_main.yaml`. This is the same invocation as the June Adamson run. Wall 23:01, mostly main.py's CPU test evaluation.
2. Inference: `ckpt_infer.py --model otgenepert --dataset adamson --folds 0 --scope native` from `src/DistributedscNOT_finish4_infer/benchmark_runs/missing_metrics_inference_20261010/scripts`, the same as queues.sh queue C `otgp_adamson`. Wall 3:02.
3. DEG: `rescore_native_deg.py adamson <infer>/otgenepert/adamson/fold_0`, which writes `deg_mean_based_v2.json`. That is the file the table's Adamson OTGenePert DEG cells were read from (`table/results_json/updated_new_cells.json` `sources`).
4. Train (finish4_train tree, the K562/RPE1 2026-10-14 retrain code): same config except output_dir. Wall 23:07.

## Changed config keys vs `experiments/otgenepert_adamson_20260630/generated_configs/fold_0.yaml`
- data.h5ad_path -> /scratch/saigum_code/data/datasets/adamson/adamson/perturb_processed_embeddings.h5ad
- data.go_root_path -> null. The OTGenePert path never reads it.
- data.split_json_path -> /scratch/saigum_code/data/splits/adamson/fold_0.json (canonical fold; the June split file on gnode071 could not be compared)
- training.output_dir -> smoke_out/otgenepert/{main_train,finish4_train}/fold_0
- budget: training.num_epochs 50->1, ot_gene_pert_pretrain_epochs 10->1

## Outputs (`metrics/`, copied from smoke_out)
| file | what |
|---|---|
| `main_train_fold_0_ot_gene_pert_metrics.json` | step 1 training-time test metrics |
| `infer_otgenepert_adamson_fold_0_ot_gene_pert_metrics.json` | step 2 re-inference metrics (+ Welch DEG, deg100/200 PCC) |
| `infer_..._deg_mean_based.json`, `infer_..._deg_mean_based_v2.json` | step 2 / step 3 mean-based DEG |
| `finish4_train_fold_0_ot_gene_pert_metrics.json` | step 4 training-time test metrics |
| `*_split.json`, `*_canonical_condition_overlap.json` | split as resolved by main.py; 18 evaluated test conditions, 0 overlap with train |
| `train_main_native_ot_gene_pert_metrics.json` | an earlier interactive run (2026-10-19 16:51) of step 1 that was killed after the checkpoint save. It is superseded by `main_train_*`. Kept for reference. |

| run | mse | de_mse | pcc | ΔPCC (DE) | W2 | EMD |
|---|---|---|---|---|---|---|
| main train (step 1) | 0.0068 | 0.2100 | 0.9887 | 0.7113 | 23.276 | 23.006 |
| ckpt_infer re-eval (step 2) | 0.0068 | 0.2098 | 0.9887 | 0.7117 | 23.274 | 23.004 |
| finish4_train (step 4) | 0.0071 | 0.2296 | 0.9882 | 0.6897 | 23.315 | 23.052 |

DEG (step 3, `deg_mean_based_v2.json`): 14 of the 19 split test conditions scored. Overlap 7.857/20, precision = recall = F1 0.3929, accuracy 0.9952, Jaccard 0.2466. Step 2's `deg_mean_based.json` has identical aggregate values.

## Sanity checks
- ckpt_infer's repro check (re-inferred vs training-time) agrees: mse 0.006816/0.006824, de_mse 0.2098/0.2100, pcc 0.98868/0.98868, ΔPCC-DE 0.7117/0.7113, W2 23.274/23.276. The small gaps are from sampling in the evaluator.
- `deg_mean.py` imported the lowmem evaluator from the shadow HOME (`smoke_out/home/ada_ws/scLAMBDA` -> `src/scLAMBDA_ada_ws`), confirmed by `LOWMEM_EVAL_IMPORTED_FROM` in `logs/rescore_native_deg.log`. That file is sha-identical to `~/ada_ws/...`.
- The scored-condition count (14) matches the table run. The fold-0 aggregate overlap, precision, recall, F1 and accuracy equal the table's fold-0 values to 1e-16. Jaccard does not (0.2466 vs 0.2523), and the per-condition overlaps of the table run are lost. So this is **not** a reproduction of the table's fold-0 cell (1 epoch vs 50). It does suggest that the mean-based top-20 DEG overlap for OTGenePert on Adamson is largely insensitive to training length.

## Code identity (`code_identity.md`)
All **42** executed or imported files under saigum_code match PROVENANCE.tsv and their still-existing originals:
- Step 1: `src/DistributedscNOT` main, finnish_model, models, utils, datasets, od_rsr, benchmark_runs/entmax_deg_metrics, ot-gene-pert/{data,model,utils}.
- Steps 2–3: `src/DistributedscNOT_finish4_infer` main, finnish_model, models, utils, datasets, od_rsr, ckpt_infer, deg_mean, rescore_native_deg, rescore_c0_txpert_convention, evaluate_saved_txpert_checkpoints, benchmark_runs/gears/*, ot-gene-pert/*. Also `src/scLAMBDA_ada_ws/scripts/evaluate_prediction_artifact_lowmem.py`.
- Step 4: `src/DistributedscNOT_finish4_train` main, finnish_model, models, utils, datasets, od_rsr, ot-gene-pert/*.

`ot-gene-pert/*.py` are loaded by `finnish_model._load_ot_gene_pert_modules` from `./ot-gene-pert` relative to the cwd, through `spec_from_file_location`, so they don't appear in the import trace. They were hashed explicitly. The three `src/DistributedscNOT_finish4_infer/ot-gene-pert/*.py` were missing from PROVENANCE.tsv. **Rows were added on 2026-10-21.** In the original tree, that directory is a symlink to the finish4_train copy, and the files are byte-identical to it.

## Problems / caveats
- The June 2026-06-30 Adamson OTGenePert training ran on gnode071 `/scratch/saigum/DistributedscNOT`, which is not available. Step 1 used the 10-09 snapshot. Step 2 used the same inference tree as the table's 10-10 DEG run, since `finish4_infer` = gnode071 code patched only for `DSCNOT_REPO`.
- `DSCNOT_REPO` pointed directly at `src/DistributedscNOT_finish4_infer`. ckpt_infer and rescore_native_deg in native scope wrote only to `--out`/the fold dir in smoke_out. A post-run scan found no stray files in `src/` (every non-symlink file under src/ is in PROVENANCE).
- As the C0-TA smoke test found, `benchmark_runs/gears/` in finish4_infer **is imported**, because main.py imports gears. PROVENANCE's note calling it "unused" is wrong.
