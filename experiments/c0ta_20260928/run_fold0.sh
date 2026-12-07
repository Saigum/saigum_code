#!/bin/bash
cd /scratch/saigum/DistributedscNOT
source ~/envs/gts/bin/activate
export WANDB_MODE=disabled WANDB_DISABLED=true CUDA_VISIBLE_DEVICES=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
R=benchmark_runs/c0_target_aligned_20260928
for ds in adamson replogle_k562_essential replogle_rpe1_essential; do
  echo "=== $(date -Iseconds) START $ds" >> $R/logs/_progress.log
  python -u main.py --config_path $R/configs/${ds}__c0_target_aligned__fold_0.yaml > $R/logs/${ds}_fold0.log 2>&1
  echo "=== $(date -Iseconds) DONE $ds rc=$?" >> $R/logs/_progress.log
done
