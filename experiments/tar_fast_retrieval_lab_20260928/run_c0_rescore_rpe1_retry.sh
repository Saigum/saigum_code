#!/bin/bash
cd /scratch/saigum/DistributedscNOT/benchmark_runs/fast_retrieval_lab_20260928
source ~/envs/gts/bin/activate
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=8
O=c0_rescore/retrieval_composed_delta_entmax_retrieval_pretrain_deweighted_v2/replogle_rpe1_essential
for k in 0 1 2 3 4; do for attempt in 1 2 3; do
  [ -f $O/fold_$k/txpert_convention_metrics.json ] && break
  # avoid overlapping with another rescore process (memory)
  while pgrep -f "rescore_c0_txpert_convention.py --dataset" >/dev/null; do sleep 60; done
  echo "$(date -Iseconds) C0 rpe1 fold$k attempt$attempt" >> logs/c0_rescore_rpe1_retry.progress
  python -u rescore_c0_txpert_convention.py --dataset replogle_rpe1_essential --folds $k > logs/c0_rescore_rpe1_f$k.log 2>&1
  echo "$(date -Iseconds) rc=$?" >> logs/c0_rescore_rpe1_retry.progress
done; done
echo ALL_DONE > logs/c0_rescore_rpe1_done
