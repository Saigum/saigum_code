# TAR — Adamson smoke test

Status: **PASS** (end to end, and the fold-0 numbers reproduce the table's per-fold TAR values exactly)

## What ran (2026-10-19, gnode074; GPU 0 of the then-active interactive allocation for the steps that use torch)
Commands: `run.sh` (driver `tar_driver.py`, shadow REPO `make_shadow_tar.sh`). TAR is training-free: no training budget to change, no config.

| step | script (original) | wall | output |
|---|---|---|---|
| A1 fit + predict, folds 0-4 (existing caches `data/tar_cache`) | `experiments/tar_fast_retrieval_lab_20260928/run_tar.py --tag tar_base` | 1:17 | preds/tar_base/adamson_fold{0..4}.npz (+ summary json) |
| A2 MSE/PCC/dPCC/sign-flip (deterministic ctrl mean + delta) | `recovered/.../missing_metrics_inference_20261010/scripts/tar_mean_metrics.py adamson` (hard-codes folds 0-4, hence A1 on all 5) | 1:05 | `metrics/tar_mean_metrics_adamson.json` |
| A3 W2/EMD (shrink0.3 cells) | `recovered/.../tar_missing_metrics_20261010/tar_extra_metrics.py --folds 0` (default gens shrink0.3,add) | 11:21 | `metrics/tar_extra_adamson_fold0.json` |
| A4 DEG | `recovered/.../scripts/tar_deg_mean.py --folds 0 --gen mean` -> `deg_mean.py` | 0:45 | `metrics/tar_deg_adamson_fold0_mean.json` |
| A5 (extra) main.py-path eval | `experiments/.../final_eval.py --tags tar_base --gens shrink0.3 --folds 0` | 3:42 | `metrics/final_eval_shrink0.3_adamson_fold0.json` |
| B1/B2 rebuild fold-0 caches from data | `build_cache.py --folds 0`, `build_cache_all.py --folds 0` | 0:54 / 0:14 | new cache npz (smoke_out) |
| B3 fit on rebuilt caches | `run_tar.py --folds 0` | 0:19 | preds |
| B4 compare | `compare_cache.py` | - | B_compare section of run.log |

Test conditions scored: 14 (fold 0; split has 19 test conds, 18 held-out after the evaluator's filter, 14 with a full DE-20 set and an embedding) — same `n` as the table run.
Evaluators: `evaluate_saved_txpert_checkpoints.py` (TxPert-convention, via tar_mean/tar_extra), `deg_mean.py` (+ lowmem evaluator), `main.compute_distribution_metrics` (final_eval).
Metric keys: test/mse, de_mse, pseudo_bulked_pcc(_de), pseudo_bulked_delta_pcc(_de), signflip_percentage, singflip_percentage_de, wass2_dist, emd_dist, sinkhorn_dist, sliced_wasserstein_dist, mmd, deg_overlap/accuracy/precision/recall/f1/jaccard/true_count/predicted_count.

## Reproduction (fold 0, smoke vs `table/cells/updated_new_cells.json` / `table/results_json/updated_tar_results.json`)
- PCC 0.991708 vs 0.9917080; W2 23.28859 vs 23.28859505; EMD 23.02692 vs 23.02691907; DEG overlap 8.0, precision/recall/F1 0.4, Jaccard 0.2631, accuracy 0.99526 — all identical.
- test_all mse/de_mse/dpcc/dpcc_de/flip = 0.004988/0.12363/0.75638/0.83805/0.28545, identical to updated_tar_results.json fold 0; theta/tau/gamma/self_scale identical (tau differs at 1e-8).
- Rebuilt caches `adamson_fold0.npz` and `adamson_fold0_all.npz` are **bit-identical** to `data/tar_cache` (every array max|diff| = 0), and the TAR predictions from them are bit-identical too.

## Path handling (no file under saigum_code edited)
Every TAR/lab script hard-codes `REPO = Path("/scratch/saigum/DistributedscNOT")` and chdirs/sys.paths into it at import time.
- `_common/repo_rewrite.py`: reads the original file, replaces only that literal with a shadow REPO in smoke_out, compiles it under its original filename.
- Shadow REPO (`make_shadow_tar.sh`): symlinks to `src/DistributedscNOT_finish4_infer` (the copy of the gnode071 `/scratch/saigum/DistributedscNOT` subset) + lab `*.py` from `experiments/tar_fast_retrieval_lab_20260928`; writable `cache/ preds/ final_eval/ out/` dirs.
- `lab.CACHE`, `run_tar.ROOT/CACHE`, `tar_extra_metrics.OUT`, `tar_deg_mean.OUT` derive from `Path(__file__).resolve()` (= inside saigum_code), so the driver re-points them at the shadow REPO before `main()`.
- `deg_mean.py` loads `Path.home()/ada_ws/scLAMBDA/scripts/evaluate_prediction_artifact_lowmem.py`. HOME was set to `smoke_out/home`, where `ada_ws/scLAMBDA` links to `src/scLAMBDA_ada_ws`. The file actually loaded is `src/scLAMBDA_ada_ws/scripts/evaluate_prediction_artifact_lowmem.py`, which has the same sha256 as `~/ada_ws/...` (92c09c80).

## Code identity
All files executed or imported match PROVENANCE.tsv, and match their original src where it still exists. Full table: `code_identity.md`.
- lab: build_cache, build_cache_all, run_tar, tar, methods, lab, final_eval (src `/scratch/saigum_2/DistributedscNOT/benchmark_runs/fast_retrieval_lab_20260928/`).
- `finish4_infer`: main, finnish_model, models, utils, datasets, od_rsr, benchmark_runs/{evaluate_saved_txpert_checkpoints, entmax_deg_metrics}.
- Recovered: tar_extra_metrics, tar_mean_metrics, tar_deg_mean, deg_mean.
- lowmem evaluator.

Exception: `src/DistributedscNOT_finish4_infer/ot-gene-pert/{data,model,utils}.py` (loaded via `finnish_model._load_module`) are **not in PROVENANCE.tsv**. Their hashes equal `src/DistributedscNOT_finish4_train/ot-gene-pert/*` (a723aee6/81adf559/206804c3), which are listed.

## Imports resolved
Non-site-packages modules all resolve inside `/scratch/saigum_code`:
- finish4_infer: main, finnish_model, models, utils, datasets, od_rsr, evaluate_saved_txpert_checkpoints, benchmark_runs.entmax_deg_metrics.
- `experiments/tar_fast_retrieval_lab_20260928`: lab, tar, methods, run_tar, build_cache(_all), final_eval.
- `recovered`: tar_extra_metrics, tar_deg_mean, deg_mean.

Third-party packages come from the gts env.

## Problems / caveats
- The original TAR run (09-28) used gnode071's `/scratch/saigum/DistributedscNOT` as it was then. Here the 10-14 finish4_infer copy stands in. Its top-level `*.py` are byte-identical to `src/DistributedscNOT` (10-09); only `ot-gene-pert/data.py` differs between those trees. Results match the table exactly, so this did not matter for Adamson.
- tar_extra_metrics took 11 min, because the exact W2/EMD over all cells runs on CPU.
