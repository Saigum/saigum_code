#!/bin/bash
# TAR Adamson smoke test (training-free). GPU 0 only (final_eval / tar_extra use torch on GPU for distribution metrics).
set -x
export CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled WANDB_DISABLED=true OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
export NUMBA_CACHE_DIR=/tmp/claude-3339/-scratch-finish/1da5abee-48cd-4da7-85e2-9e34c0c34ea6/scratchpad/smoke_out/numba_cache MPLCONFIGDIR=/tmp/claude-3339/-scratch-finish/1da5abee-48cd-4da7-85e2-9e34c0c34ea6/scratchpad/smoke_out/matplotlib  # main.py defaults these to ./ (= inside src/)
PY=/home2/saigum/envs/gts/bin/python
SC=/scratch/saigum_code
ME=$SC/smoke_tests/tar
OUT=/tmp/claude-3339/-scratch-finish/1da5abee-48cd-4da7-85e2-9e34c0c34ea6/scratchpad/smoke_out/tar
D="$PY -u $SC/smoke_tests/_common/trace_run.py $ME/tar_driver.py"
# deg_mean.py loads Path.home()/ada_ws/... -> shadow HOME whose ada_ws/scLAMBDA -> saigum_code/src/scLAMBDA_ada_ws
export HOME=/tmp/claude-3339/-scratch-finish/1da5abee-48cd-4da7-85e2-9e34c0c34ea6/scratchpad/smoke_out/home
# A) existing caches (data/tar_cache, all 5 adamson folds because tar_mean_metrics.py hard-codes range(5))
export SHADOW_REPO=$OUT/REPO_existing; CACHE_MODE=existing $ME/make_shadow_tar.sh > $OUT/shadow_existing.txt
cd $OUT
/usr/bin/time -v $D run_tar --dataset adamson --folds 0,1,2,3,4 --tag tar_base > $OUT/A_run_tar.log 2>&1
/usr/bin/time -v $D tar_mean adamson > $OUT/A_tar_mean.log 2>&1
/usr/bin/time -v $D tar_extra --dataset adamson --folds 0 > $OUT/A_tar_extra.log 2>&1
/usr/bin/time -v $D tar_deg --dataset adamson --folds 0 --gen mean > $OUT/A_tar_deg.log 2>&1
/usr/bin/time -v $D final_eval --dataset adamson --folds 0 --tags tar_base --gens shrink0.3 > $OUT/A_final_eval.log 2>&1
# B) rebuild the adamson fold-0 caches from data, then fit TAR on them
export SHADOW_REPO=$OUT/REPO_rebuild; CACHE_MODE=rebuild $ME/make_shadow_tar.sh > $OUT/shadow_rebuild.txt
/usr/bin/time -v $D build_cache --dataset adamson --folds 0 > $OUT/B_build_cache.log 2>&1
/usr/bin/time -v $D build_cache_all --dataset adamson --folds 0 > $OUT/B_build_cache_all.log 2>&1
/usr/bin/time -v $D run_tar --dataset adamson --folds 0 --tag tar_base > $OUT/B_run_tar.log 2>&1
$PY $ME/compare_cache.py $SC/data/tar_cache $OUT/REPO_rebuild/benchmark_runs/fast_retrieval_lab_20260928/cache \
   $OUT/REPO_existing/benchmark_runs/fast_retrieval_lab_20260928/preds/tar_base $OUT/REPO_rebuild/benchmark_runs/fast_retrieval_lab_20260928/preds/tar_base > $OUT/B_compare.log 2>&1
