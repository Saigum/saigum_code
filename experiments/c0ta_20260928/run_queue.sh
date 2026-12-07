#!/bin/bash
# usage: run_queue.sh <queue_name> <wait_pid|0> <ds:fold> ...
cd /scratch/saigum/DistributedscNOT
source ~/envs/gts/bin/activate
export WANDB_MODE=disabled WANDB_DISABLED=true CUDA_VISIBLE_DEVICES=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
R=benchmark_runs/c0_target_aligned_20260928
Q=$1; W=$2; shift 2
if [ "$W" != 0 ]; then while kill -0 $W 2>/dev/null; do sleep 60; done; fi
for item in "$@"; do
  ds=${item%%:*}; k=${item##*:}
  if [ -f $R/runs/$ds/c0_target_aligned/fold_$k/ot_gene_pert_metrics.json ]; then echo "=== $(date -Iseconds) [$Q] SKIP $ds fold$k (done)" >> $R/logs/_progress.log; continue; fi
  echo "=== $(date -Iseconds) [$Q] START $ds fold$k" >> $R/logs/_progress.log
  python -u main.py --config_path $R/configs/${ds}__c0_target_aligned__fold_${k}.yaml > $R/logs/${ds}_fold${k}.log 2>&1; rc=$?
  echo "=== $(date -Iseconds) [$Q] DONE $ds fold$k rc=$rc" >> $R/logs/_progress.log
done
echo "=== $(date -Iseconds) [$Q] QUEUE_DONE" >> $R/logs/_progress.log
