#!/bin/bash
# usage: run_queue.sh <queue_name> <gpu> <fold> ...
cd /scratch/saigum/DistributedscNOT
source ~/envs/gts/bin/activate
R=benchmark_runs/c0_target_aligned_norman_newsplit_20261004
Q=$1; export CUDA_VISIBLE_DEVICES=$2; shift 2
export WANDB_MODE=disabled WANDB_DISABLED=true PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
for k in "$@"; do
  if [ -f $R/runs/norman/c0_target_aligned/fold_$k/ot_gene_pert_metrics.json ]; then echo "=== $(date -Iseconds) [$Q] SKIP norman fold$k (done)" >> $R/logs/_progress.log; continue; fi
  echo "=== $(date -Iseconds) [$Q] START norman fold$k gpu=$CUDA_VISIBLE_DEVICES" >> $R/logs/_progress.log
  python -u main.py --config_path $R/configs/norman__c0_target_aligned__fold_${k}.yaml > $R/logs/norman_fold${k}.log 2>&1; rc=$?
  echo "=== $(date -Iseconds) [$Q] DONE norman fold$k rc=$rc" >> $R/logs/_progress.log
done
echo "=== $(date -Iseconds) [$Q] QUEUE_DONE" >> $R/logs/_progress.log
