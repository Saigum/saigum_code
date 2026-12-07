#!/bin/bash
# RECOVERED from transcript /home2/saigum/.claude/projects/-scratch-saigum-DistributedscNOT/03a0c672-5b10-4e09-9985-8d32a9784ae4.jsonl at 2026-10-10T12:01:38.166Z; original path /scratch/saigum/DistributedscNOT/benchmark_runs/missing_metrics_inference_20261010/scripts/extra_worker.sh on gnode071; history replayed in order: heredoc-cat@2026-10-10T12:01:38.166Z; may differ from final version if later edited outside the transcripts. 
source ~/envs/gts/bin/activate
cd /scratch/saigum/DistributedscNOT/benchmark_runs/missing_metrics_inference_20261010
export CUDA_VISIBLE_DEVICES=2
BR=/scratch/saigum/DistributedscNOT/benchmark_runs
C=$BR/c0_target_aligned_20260928/configs
RS=$BR/fast_retrieval_lab_20260928/c0_rescore/c0_target_aligned
for job in "replogle_rpe1_essential 4" "replogle_rpe1_essential 3" "replogle_k562_essential 4" "replogle_k562_essential 3"; do
  set -- $job
  python -u scripts/ckpt_infer.py --model c0ta --dataset $1 --folds $2 --scope txpert --config_pattern "$C/$1__c0_target_aligned__fold_{fold}.yaml" --orig_metrics_pattern "$RS/$1/fold_{fold}/txpert_convention_metrics.json" --out out > logs/c0ta_$1_f$2_x.log 2>&1
  echo "$(date -Iseconds) extra c0ta_$1_f$2 rc=$?" >> logs/progress.txt
done
