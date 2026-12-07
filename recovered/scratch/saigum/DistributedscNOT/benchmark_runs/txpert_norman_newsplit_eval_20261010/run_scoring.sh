#!/bin/bash
# RECOVERED from transcript /home2/saigum/.claude/projects/-scratch-saigum-DistributedscNOT/03a0c672-5b10-4e09-9985-8d32a9784ae4/subagents/agent-a4aa9423e32b734bd.jsonl at 2026-10-10T11:49:42.914Z; original path /scratch/saigum/DistributedscNOT/benchmark_runs/txpert_norman_newsplit_eval_20261010/run_scoring.sh on gnode071; history replayed in order: heredoc-cat@2026-10-10T11:49:42.914Z; may differ from final version if later edited outside the transcripts. 
R=/scratch/saigum/DistributedscNOT/benchmark_runs/txpert_norman_newsplit_eval_20261010
source ~/envs/gts/bin/activate
export CUDA_VISIBLE_DEVICES=2
cd /scratch/saigum/DistributedscNOT
COMMON="--txpert-root /scratch/saigum/DistributedscNOT/TxPert --distributedscnot-root /scratch/saigum/DistributedscNOT --datasets norman --folds 0 1 2 3 4 --skip-predict --split-root $R/splits"
/usr/bin/time -v python $R/score_with_orientation_fallback.py --de-key-preference exact $COMMON --output-root $R > $R/logs/score_exact.log 2>&1
echo "score_exact rc=$?" >> $R/logs/score_status.txt
for k in 0 1 2 3 4; do
  /usr/bin/time -v python /home2/saigum/ada_ws/scLAMBDA/scripts/evaluate_prediction_artifact_lowmem.py --dataset norman --fold $k --model txpert \
    --data-path /scratch/saigum/DistributedscNOT/datasets/norman/norman/perturb_processed_embeddings.h5ad \
    --split-path $R/splits/norman/fold_$k.json --results-pkl $R/predictions/norman/fold_$k/test_results.pkl \
    --output-path $R/lowmem/fold_$k/metrics.json > $R/logs/lowmem_fold_$k.log 2>&1
  echo "lowmem fold $k rc=$?" >> $R/logs/score_status.txt
done
/usr/bin/time -v python $R/score_with_orientation_fallback.py --de-key-preference xctrl $COMMON --output-root $R/sensitivity_de_xctrl_pref > $R/logs/score_xctrl.log 2>&1
echo "score_xctrl rc=$?" >> $R/logs/score_status.txt
