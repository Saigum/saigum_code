#!/bin/bash
#SBATCH --job-name=c0ta-finish
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --gres=gpu:1
#SBATCH --mem=30G
#SBATCH --time=24:00:00
#SBATCH --nodelist=gnode071
#SBATCH --output=/home2/saigum/c0ta_finish/slurm-%j.out
#SBATCH --error=/home2/saigum/c0ta_finish/slurm-%j.out
# Finish C0-TA: train missing RPE1 folds, rescore everything under TxPert conventions,
# copy native + rescored tables to ~/c0ta_results. One heavy process at a time (~19 GB peak).
set -uo pipefail
REPO=/scratch/saigum/DistributedscNOT
R=$REPO/benchmark_runs/c0_target_aligned_20260928
L=$REPO/benchmark_runs/fast_retrieval_lab_20260928
DEST=/home2/saigum/c0ta_results
source ~/envs/gts/bin/activate
export WANDB_MODE=disabled WANDB_DISABLED=true PYTHONUNBUFFERED=1 OMP_NUM_THREADS=10 CUDA_DEVICE_ORDER=PCI_BUS_ID
P=$R/logs/_progress.log
log() { echo "=== $(date -Iseconds) [slurm $SLURM_JOB_ID] $*" | tee -a $P; }
log "start on $(hostname) gpu=$CUDA_VISIBLE_DEVICES"; nvidia-smi --query-gpu=index,name,compute_cap --format=csv

# 1) training (skips folds with metrics)
cd $REPO
for ds in replogle_rpe1_essential adamson replogle_k562_essential; do for k in 0 1 2 3 4; do
  [ -f $R/runs/$ds/c0_target_aligned/fold_$k/ot_gene_pert_metrics.json ] && continue
  log "TRAIN START $ds fold$k"
  python -u main.py --config_path $R/configs/${ds}__c0_target_aligned__fold_${k}.yaml > $R/logs/${ds}_fold${k}.log 2>&1; rc=$?
  [ -f $R/runs/$ds/c0_target_aligned/fold_$k/ot_gene_pert_metrics.json ] && ok=metrics_ok || ok=NO_METRICS
  log "TRAIN DONE $ds fold$k rc=$rc $ok"
done; done

# 2) TxPert-convention rescoring (C0-TA, then C0 reference), skips completed folds
cd $L
PAT="$R/configs/{ds}__c0_target_aligned__fold_{fold}.yaml"
for ds in adamson replogle_k562_essential replogle_rpe1_essential; do for k in 0 1 2 3 4; do
  if [ ! -f c0_rescore/c0_target_aligned/$ds/fold_$k/txpert_convention_metrics.json ] && \
     [ -f $R/runs/$ds/c0_target_aligned/fold_$k/ot_gene_pert_metrics.json ]; then
    log "RESCORE C0-TA $ds fold$k"
    python -u rescore_c0_txpert_convention.py --dataset $ds --folds $k --alias c0_target_aligned --config_pattern "$PAT" > logs/c0ta_rescore_${ds}_f$k.log 2>&1
    log "RESCORE C0-TA $ds fold$k rc=$?"
  fi
done; done
for ds in adamson replogle_k562_essential replogle_rpe1_essential; do for k in 0 1 2 3 4; do
  if [ ! -f c0_rescore/retrieval_composed_delta_entmax_retrieval_pretrain_deweighted_v2/$ds/fold_$k/txpert_convention_metrics.json ]; then
    log "RESCORE C0 $ds fold$k"
    python -u rescore_c0_txpert_convention.py --dataset $ds --folds $k > logs/c0_rescore_${ds}_f$k.log 2>&1
    log "RESCORE C0 $ds fold$k rc=$?"
  fi
done; done

# 3) tables -> ~/c0ta_results
mkdir -p $DEST
python /home2/saigum/c0ta_finish/summarize_c0ta.py $DEST > $DEST/summary_stdout.txt 2>&1
python compare_c0_c0ta_tar_txpert.py adamson replogle_k562_essential replogle_rpe1_essential > $DEST/paired_C0_C0TA_TAR_TxPert.txt 2>&1
for ds in adamson replogle_k562_essential replogle_rpe1_essential; do for k in 0 1 2 3 4; do
  d=$DEST/per_fold/$ds/fold_$k; mkdir -p $d
  cp $R/runs/$ds/c0_target_aligned/fold_$k/ot_gene_pert_metrics.json $d/native_ot_gene_pert_metrics.json 2>/dev/null
  cp c0_rescore/c0_target_aligned/$ds/fold_$k/txpert_convention_metrics.json $d/ 2>/dev/null
  cp c0_rescore/c0_target_aligned/$ds/fold_$k/txpert_convention_percond.json $d/ 2>/dev/null
done; done
cp $P $DEST/training_progress.log
log "ALL DONE -> $DEST"
