#!/bin/bash
# scLAMBDA Adamson fold-0 smoke test (gnode074, GPU 0). Exact commands run on 2026-10-19.
set -e
PY=/home2/saigum/envs/gts/bin/python
D=/scratch/saigum_code/smoke_tests/sclambda
SO=/tmp/claude-3339/-scratch-finish/1da5abee-48cd-4da7-85e2-9e34c0c34ea6/scratchpad/smoke_out/sclambda
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=0
mkdir -p $SO/run_root/runs/adamson/fold_0 && cd $SO

# 1) train (task runner -> run_sclambda_fixed_split.py; python_epochs1.sh appends --epochs 1); 09-07 inference step skipped
$PY /scratch/saigum_code/smoke_tests/_common/trace_run.py /scratch/saigum_code/src/scLAMBDA/scripts/run_sclambda_train_eval_task.py \
  --dataset adamson --fold 0 --data-path /scratch/saigum_code/data/datasets/adamson/adamson/perturb_processed_embeddings.h5ad \
  --split-path /scratch/saigum_code/data/splits/adamson/fold_0.json \
  --gene-embeddings /scratch/saigum_code/data/gembeddings/hig2vec_human_1000dim.pth \
  --output-dir $SO/run_root/runs/adamson/fold_0 --sclambda-root $SO/run_root --evaluation-root $SO/run_root/evaluation \
  --python-bin $D/python_epochs1.sh --skip-inference > $SO/train.log 2>&1

# 2) lowmem test evaluator, same flags as the 09-07 inference_only_orchestrator
$PY /scratch/saigum_code/smoke_tests/_common/trace_run.py /scratch/saigum_code/src/scLAMBDA/scripts/evaluate_sclambda_fixed_split_test_lowmem.py \
  --sclambda-root $SO/run_root --dataset adamson --fold 0 --output-root $SO/run_root/evaluation --gpu-id 0 \
  --prediction-batch-size 64 --prediction-control-cells 0 --deg-control-cells 1024 --distribution-sample-size 0 > $SO/eval_lowmem.log 2>&1

# 3) 2026-10-10 DE-signflip / DEG scorer (recovered), run like run_queue.sh (python -I, 4 threads)
mkdir -p $SO/run_root/splits/adamson
cp /scratch/saigum_code/experiments/sclambda_fixed_splits_20260907/run_root/splits/adamson/fold_0.json $SO/run_root/splits/adamson/
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MPLCONFIGDIR=$SO/infer_out/.mpl NUMBA_CACHE_DIR=$SO/infer_out/.numba
PYTHONDONTWRITEBYTECODE=1 $PY -I -B /scratch/saigum_code/smoke_tests/_common/trace_run.py $D/infer_score_wrapper.py --dataset adamson --fold 0 \
  --run-root $SO/run_root --canonical-split-root /scratch/saigum_code/data/splits --out-root $SO/infer_out > $SO/infer_score.log 2>&1

# 4) identity table
$PY $D/check_identity.py $SO/train.log $SO/eval_lowmem.log $SO/infer_score.log $SO/extra.txt
