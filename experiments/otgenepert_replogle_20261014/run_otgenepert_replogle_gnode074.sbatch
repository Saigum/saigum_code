#!/bin/bash
# OTGenePert on Replogle K562 / RPE1 on gnode074 (Task 4 of /scratch/finish/AGENTS.md).
# Array index i: dataset = (k562, rpe1)[i/5], fold = i%5; 0-9 covers all runs.
#
# STAGE=train  main.py from the bundle copy (code/DistributedscNOT, which has
#              ot-gene-pert/). Configs are the baseline templates with only
#              h5ad_path, split_json_path, go_root_path (null) and output_dir
#              changed: $RUN_ROOT/configs/<ds>/fold_k.yaml.
#              Writes $RUN_ROOT/train/<ds>/fold_k/ot_gene_pert_model.pth.
#              The DE-weighted loss stays inert (key mismatch), as in the old run.
# STAGE=infer  2026-10-10 pipeline: ckpt_infer.py --scope txpert (TxPert-
#              convention scope, as for the other Replogle columns) with
#              deg_mean.py. Runs from code/DistributedscNOT_original via
#              DSCNOT_REPO. Writes $RUN_ROOT/infer/otgenepert/<ds>/fold_k/
#              {txpert_convention_metrics.json, deg_mean_based.json, pred_means.npz}.
#
# STAGE=all    train then infer.
#
# PER_DATASET=1 makes array index i = dataset (0 k562, 1 rpe1) and runs
# folds 0-4 in sequence, so the whole task is 2 jobs. Use it with STAGE=all
# when the medium QOS 20-job submit limit is tight:
#   sbatch -J otgp-replogle --array=0-1 --export=ALL,STAGE=all,PER_DATASET=1 run_otgenepert_replogle_gnode074.sbatch
# Per-fold form (infer waits for the matching train index to succeed):
#   jid=$(sbatch --parsable -J otgp-train --export=ALL,STAGE=train run_otgenepert_replogle_gnode074.sbatch)
#   sbatch -J otgp-infer --dependency=aftercorr:$jid --export=ALL,STAGE=infer run_otgenepert_replogle_gnode074.sbatch
# main.py does not resume: a resubmitted train task starts over. With
# PER_DATASET=1, folds that already have a checkpoint (train) or a
# deg_mean_based.json (infer) are skipped.

#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
# /scratch is node-local; the copy lives on gnode074.
#SBATCH --nodelist=gnode074
#SBATCH --mem=48G
#SBATCH --time=4-00:00:00
#SBATCH --array=0-9
#SBATCH --mail-user=sairam.babu@research.iiit.ac.in
#SBATCH --mail-type=END,FAIL
#SBATCH --output=/scratch/saigum_2/runs/slurm_logs/%x-%A_%a.out

set -Eeuo pipefail

T=/scratch/finish/4_otgenepert_deg_replogle
TRAIN_REPO="$T/code/DistributedscNOT"
INFER_REPO="$T/code/DistributedscNOT_original"
PYTHON_BIN="${PYTHON_BIN:-/home2/saigum/envs/gts/bin/python}"
RUN_ROOT=/scratch/saigum_2/runs/otgenepert_replogle_20261014
STAGE="${STAGE:?set STAGE=train|infer}"

DATASETS=(replogle_k562_essential replogle_rpe1_essential)
TASK_ID="${SLURM_ARRAY_TASK_ID:-${TASK_ID:-0}}"
if [[ "${PER_DATASET:-0}" == 1 ]]; then
    (( TASK_ID >= 0 && TASK_ID <= 1 )) || { echo "ERROR: array index $TASK_ID is outside 0-1" >&2; exit 2; }
    DATASET="${DATASETS[$TASK_ID]}"
    FOLDS=(0 1 2 3 4)
else
    (( TASK_ID >= 0 && TASK_ID <= 9 )) || { echo "ERROR: array index $TASK_ID is outside 0-9" >&2; exit 2; }
    DATASET="${DATASETS[$(( TASK_ID / 5 ))]}"
    FOLDS=($(( TASK_ID % 5 )))
fi

export PYTHONUNBUFFERED=1
export WANDB_MODE=disabled
export WANDB_DISABLED=true
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-8}}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"

train_fold() {
    local fold=$1 ckpt="$RUN_ROOT/train/$DATASET/fold_$1/ot_gene_pert_model.pth"
    if [[ "${PER_DATASET:-0}" == 1 && -s "$ckpt" ]]; then
        echo "skip train $DATASET fold $fold: $ckpt exists"; return
    fi
    # ot_gene_pert_root: ./ot-gene-pert is relative, so run from the repo root.
    (cd "$TRAIN_REPO" && "$PYTHON_BIN" -u main.py --config_path "$RUN_ROOT/configs/$DATASET/fold_$fold.yaml")
    test -s "$ckpt"
}

infer_fold() {
    # ckpt_infer.py itself skips folds with deg_mean_based.json (done) or RUNNING.
    DSCNOT_REPO="$INFER_REPO" "$PYTHON_BIN" -u "$INFER_REPO/benchmark_runs/missing_metrics_inference_20261010/scripts/ckpt_infer.py" \
        --model otgenepert \
        --dataset "$DATASET" \
        --folds "$1" \
        --config_pattern "$RUN_ROOT/configs/$DATASET/fold_{fold}.yaml" \
        --scope txpert \
        --out "$RUN_ROOT/infer"
    test -s "$RUN_ROOT/infer/otgenepert/$DATASET/fold_$1/deg_mean_based.json"
}

for FOLD in "${FOLDS[@]}"; do
    echo "[$(date --iso-8601=seconds)] stage=$STAGE task=$TASK_ID dataset=$DATASET fold=$FOLD host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-unset}"
    case "$STAGE" in
        train) train_fold "$FOLD" ;;
        infer) infer_fold "$FOLD" ;;
        all)   train_fold "$FOLD"; infer_fold "$FOLD" ;;
        *) echo "ERROR: STAGE must be train, infer or all" >&2; exit 2 ;;
    esac
done

echo "[$(date --iso-8601=seconds)] task=$TASK_ID finished"
