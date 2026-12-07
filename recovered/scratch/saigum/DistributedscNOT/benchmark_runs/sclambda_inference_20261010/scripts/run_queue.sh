#!/bin/bash
# RECOVERED from transcript /home2/saigum/.claude/projects/-scratch-saigum-DistributedscNOT/03a0c672-5b10-4e09-9985-8d32a9784ae4/subagents/agent-ac84fd1b4ce655b2d.jsonl at 2026-10-10T11:38:40.545Z; original path /scratch/saigum/DistributedscNOT/benchmark_runs/sclambda_inference_20261010/scripts/run_queue.sh on gnode071; history replayed in order: heredoc-cat@2026-10-10T11:38:40.545Z; may differ from final version if later edited outside the transcripts. 
# Serial inference queue (no training). Usage: run_queue.sh
R=/scratch/saigum/DistributedscNOT/benchmark_runs/sclambda_inference_20261010
source ~/envs/gts/bin/activate
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MPLCONFIGDIR=$R/out/.mpl NUMBA_CACHE_DIR=$R/out/.numba
cd $R/logs
for ds in adamson replogle_k562_essential replogle_rpe1_essential; do
  for k in 0 1 2 3 4; do
    /usr/bin/time -v python -I $R/scripts/sclambda_infer_score.py --dataset $ds --fold $k \
      --run-root $R/extracted/scLAMBDA/runs/fivefold_fixed_splits/sclambda_fixed_splits_20260907 \
      --out-root $R/out > $R/logs/${ds}_fold_${k}.log 2>&1
    rc=$?
    echo "$(date -Iseconds) $ds $k rc=$rc" >> $R/logs/queue_status.txt
  done
done
echo "$(date -Iseconds) DONE" >> $R/logs/queue_status.txt
