#!/bin/bash
# Waits for all C0-TA training queues, then re-scores (TxPert conventions) in two streams
# so at most two ~17 GB rescorers run alongside the Slurm job's own process (60 GB cgroup).
cd /scratch/saigum/DistributedscNOT/benchmark_runs/fast_retrieval_lab_20260928
source ~/envs/gts/bin/activate
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=8
for p in 1287315 1287316 $(cat /scratch/saigum/DistributedscNOT/benchmark_runs/c0_target_aligned_20260928/logs/queue_A2.pid) $(cat /scratch/saigum/DistributedscNOT/benchmark_runs/c0_target_aligned_20260928/logs/queue_B2.pid); do
  while kill -0 $p 2>/dev/null; do sleep 60; done
done
RUNS=/scratch/saigum/DistributedscNOT/benchmark_runs/c0_target_aligned_20260928
P="$RUNS/configs/{ds}__c0_target_aligned__fold_{fold}.yaml"
stream_ta() {
  for ds in replogle_k562_essential replogle_rpe1_essential; do for k in 0 1 2 3 4; do
    [ -f c0_rescore/c0_target_aligned/$ds/fold_$k/txpert_convention_metrics.json ] && continue
    [ -f $RUNS/runs/$ds/c0_target_aligned/fold_$k/ot_gene_pert_metrics.json ] || { echo "$(date -Iseconds) SKIP untrained $ds fold$k" >> logs/rescore_after_training.progress; continue; }
    python -u rescore_c0_txpert_convention.py --dataset $ds --folds $k --alias c0_target_aligned --config_pattern "$P" > logs/c0ta_rescore_${ds}_f$k.log 2>&1; rc=$?
    echo "$(date -Iseconds) C0-TA $ds fold$k rc=$rc" >> logs/rescore_after_training.progress
  done; done
}
stream_c0() {
  for k in 0 1 2 3 4; do
    [ -f c0_rescore/retrieval_composed_delta_entmax_retrieval_pretrain_deweighted_v2/replogle_rpe1_essential/fold_$k/txpert_convention_metrics.json ] && continue
    python -u rescore_c0_txpert_convention.py --dataset replogle_rpe1_essential --folds $k > logs/c0_rescore_rpe1_f$k.log 2>&1; rc=$?
    echo "$(date -Iseconds) C0 rpe1 fold$k rc=$rc" >> logs/rescore_after_training.progress
  done
}
stream_ta & stream_c0 & wait
echo ALL_DONE > logs/rescore_after_training_done
