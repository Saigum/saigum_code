#!/bin/bash
# Re-score every C0-TA dataset/fold under TxPert conventions as soon as its training run finishes.
cd /scratch/saigum/DistributedscNOT/benchmark_runs/fast_retrieval_lab_20260928
source ~/envs/gts/bin/activate
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=8
RUNS=/scratch/saigum/DistributedscNOT/benchmark_runs/c0_target_aligned_20260928
P="$RUNS/configs/{ds}__c0_target_aligned__fold_{fold}.yaml"
OUT=c0_rescore/c0_target_aligned
while true; do
  left=0
  for ds in adamson replogle_k562_essential replogle_rpe1_essential; do for k in 0 1 2 3 4; do
    [ -f $OUT/$ds/fold_$k/txpert_convention_metrics.json ] && continue
    left=1
    [ -f $RUNS/runs/$ds/c0_target_aligned/fold_$k/ot_gene_pert_metrics.json ] || continue
    while pgrep -f "rescore_c0_txpert_convention.py --dataset" >/dev/null; do sleep 60; done
    echo "$(date -Iseconds) rescore $ds fold$k" >> logs/c0ta_rescore_progress.log
    python -u rescore_c0_txpert_convention.py --dataset $ds --folds $k --alias c0_target_aligned --config_pattern "$P" > logs/c0ta_rescore_${ds}_f$k.log 2>&1
    echo "$(date -Iseconds) done $ds fold$k rc=$?" >> logs/c0ta_rescore_progress.log
  done; done
  [ $left = 0 ] && break
  sleep 300
done
echo ALL_DONE > logs/c0ta_rescore_done
