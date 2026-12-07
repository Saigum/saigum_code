#!/bin/bash
# C0-TA Adamson fold-0 smoke test (GPU 0 only). Heavy outputs -> smoke_out.
set -x
export CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled WANDB_DISABLED=true OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
export NUMBA_CACHE_DIR=/tmp/claude-3339/-scratch-finish/1da5abee-48cd-4da7-85e2-9e34c0c34ea6/scratchpad/smoke_out/numba_cache MPLCONFIGDIR=/tmp/claude-3339/-scratch-finish/1da5abee-48cd-4da7-85e2-9e34c0c34ea6/scratchpad/smoke_out/matplotlib  # main.py defaults these to ./ (= inside src/)
PY=/home2/saigum/envs/gts/bin/python
SC=/scratch/saigum_code
T=$SC/smoke_tests/_common/trace_run.py
ME=$SC/smoke_tests/c0ta
OUT=/tmp/claude-3339/-scratch-finish/1da5abee-48cd-4da7-85e2-9e34c0c34ea6/scratchpad/smoke_out/c0ta
mkdir -p $OUT
# 1) train (as run_queue.sh: cwd=repo root, python -u main.py --config_path <cfg>), 1 epoch + 1 pretrain + 1 retrieval-pretrain epoch
cd $SC/src/DistributedscNOT && /usr/bin/time -v $PY -u $T main.py --config_path $ME/adamson__c0_target_aligned__fold_0.yaml > $OUT/train.log 2>&1
# 2) shadow REPO for the rescorers (they write under REPO/benchmark_runs/fast_retrieval_lab_20260928/c0_rescore and
#    read REPO/datasets, REPO/benchmark_runs/retrieval_otgenepert_task_benchmark/splits): symlinks into saigum_code
SH=$OUT/REPO; rm -rf $SH; mkdir -p $SH/benchmark_runs/fast_retrieval_lab_20260928 $SH/benchmark_runs/missing_metrics_inference_20261010
F4=$SC/src/DistributedscNOT_finish4_infer
for e in $F4/*; do [ "$(basename $e)" = benchmark_runs ] || ln -s $e $SH/; done
for e in $F4/benchmark_runs/*; do case $(basename $e) in fast_retrieval_lab_20260928|missing_metrics_inference_20261010) ;; *) ln -s $e $SH/benchmark_runs/;; esac; done
ln -s $F4/benchmark_runs/fast_retrieval_lab_20260928/rescore_c0_txpert_convention.py $SH/benchmark_runs/fast_retrieval_lab_20260928/
ln -s $F4/benchmark_runs/missing_metrics_inference_20261010/scripts $SH/benchmark_runs/missing_metrics_inference_20261010/scripts
export DSCNOT_REPO=$SH
# 3) TxPert-convention rescore (non-DEG table cells), alias name as in the C0-TA run
cd $OUT && /usr/bin/time -v $PY -u $T $SH/benchmark_runs/fast_retrieval_lab_20260928/rescore_c0_txpert_convention.py --dataset adamson --folds 0 \
  --alias c0_target_aligned --config_pattern "$ME/{ds}__c0_target_aligned__fold_{fold}.yaml" > $OUT/rescore.log 2>&1
# 4) DEG: ckpt_infer --model c0ta --scope txpert (as queues.sh c0tx), HOME shadow so deg_mean loads the saigum_code lowmem evaluator
export HOME=/tmp/claude-3339/-scratch-finish/1da5abee-48cd-4da7-85e2-9e34c0c34ea6/scratchpad/smoke_out/home
cd $OUT && /usr/bin/time -v $PY -u $T $SH/benchmark_runs/missing_metrics_inference_20261010/scripts/ckpt_infer.py --model c0ta --dataset adamson --folds 0 --scope txpert \
  --config_pattern "$ME/adamson__c0_target_aligned__fold_{fold}.yaml" \
  --orig_metrics_pattern "$SH/benchmark_runs/fast_retrieval_lab_20260928/c0_rescore/c0_target_aligned/adamson/fold_{fold}/txpert_convention_metrics.json" \
  --out $OUT/infer > $OUT/ckpt_infer.log 2>&1
