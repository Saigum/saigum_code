#!/bin/bash
# scLAMBDA DE-only recompute (2026-09-13, recovered) — Adamson fold-0 smoke test, gnode074 GPU 0 (2026-10-21).
# Input: the 1-epoch checkpoint + lowmem-evaluator metrics JSON from the 2026-10-19 scLAMBDA smoke test (smoke_tests/sclambda).
# The DE-only script updates sclambda_test_metrics.json IN PLACE, so it runs on a copy of that run_root.
set -e
PY=/home2/saigum/envs/gts/bin/python
D=/scratch/saigum_code/smoke_tests/sclambda_de_only
SRC=/tmp/claude-3339/-scratch-finish/1da5abee-48cd-4da7-85e2-9e34c0c34ea6/scratchpad/smoke_out/sclambda/run_root
SO=/tmp/claude-3339/-scratch-saigum-code/666698a6-bed4-4772-80b3-edb1ff1423ec/scratchpad/smoke_out/sclambda_de_only
RR=$SO/run_root
mkdir -p $RR/runs/adamson/fold_0/model $RR/evaluation/runs/adamson/fold_0
cp $SRC/runs/adamson/fold_0/run_metadata.json $RR/runs/adamson/fold_0/
ln -sf $SRC/runs/adamson/fold_0/model/ckpt.pth $RR/runs/adamson/fold_0/model/ckpt.pth
cp $SRC/evaluation/runs/adamson/fold_0/sclambda_test_metrics.json $RR/evaluation/runs/adamson/fold_0/
cp $SRC/evaluation/runs/adamson/fold_0/sclambda_test_metrics.json $SO/sclambda_test_metrics.before.json
# env as in the recovered sclambda_de_metrics_only_1gpu_8gb.sbatch
export PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 WANDB_MODE=disabled WANDB_DISABLED=true
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8
export MPLCONFIGDIR=$RR/matplotlib NUMBA_CACHE_DIR=$RR/evaluation/numba_cache
cd $SO   # the sbatch cd's to SCLAMBDA_ROOT; the script uses absolute paths only
# same args as the sbatch loop (PREDICTION_BATCH_SIZE=16, PREDICTION_CONTROL_CELLS=0 = all controls); GPU_ID 0 is inside our CVD
/usr/bin/time -v $PY -B /scratch/saigum_code/smoke_tests/_common/trace_run.py $D/path_rewrite_wrapper.py \
  --sclambda-root $RR --dataset adamson --fold 0 --output-root $RR/evaluation --gpu-id 0 \
  --prediction-batch-size 16 --prediction-control-cells 0 > $SO/de_only.log 2>&1
cp $RR/evaluation/runs/adamson/fold_0/sclambda_test_metrics.json $SO/sclambda_test_metrics.after.json
