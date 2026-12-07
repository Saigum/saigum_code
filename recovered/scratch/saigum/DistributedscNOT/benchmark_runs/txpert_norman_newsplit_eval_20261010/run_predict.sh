#!/bin/bash
# RECOVERED from transcript /home2/saigum/.claude/projects/-scratch-saigum-DistributedscNOT/03a0c672-5b10-4e09-9985-8d32a9784ae4/subagents/agent-a4aa9423e32b734bd.jsonl at 2026-10-10T11:40:08.767Z; original path /scratch/saigum/DistributedscNOT/benchmark_runs/txpert_norman_newsplit_eval_20261010/run_predict.sh on gnode071; history replayed in order: heredoc-cat@2026-10-10T11:40:08.767Z; sed-i@2026-10-10T11:41:55.671Z; may differ from final version if later edited outside the transcripts. 
# Inference-only TxPert predict for the Norman new split. Usage: run_predict.sh <fold> [<fold> ...]
R=/scratch/saigum/DistributedscNOT/benchmark_runs/txpert_norman_newsplit_eval_20261010
source ~/envs/gts/bin/activate
export CUDA_VISIBLE_DEVICES=2 WANDB_MODE=disabled
for k in "$@"; do
  P=$R/predictions/norman/fold_$k
  mkdir -p $P
  CKPT=/scratch/saigum/txpert_norman_newsplit_checkpoints/fold_$k/last.ckpt
  cd $P
  NUMBA_CACHE_DIR=$P/numba_cache MPLCONFIGDIR=$P/matplotlib /usr/bin/time -v python $R/txpert_src/main.py \
    --config-path $R/configs --config-name fold_$k mode=predict \
    "checkpoint_name='$CKPT'" "save_dir='$P'" download_zenodo=false \
    "hydra.run.dir='$P/hydra_run'" hydra.output_subdir=null > $R/logs/predict_fold_$k.log 2>&1
  rc=$?
  echo "fold $k rc=$rc" >> $R/logs/predict_status.txt
  [ $rc -ne 0 ] && exit $rc
done
