#!/bin/bash
# STATE / PT-RAG on gnode074, reading the local copy in /scratch/finish
# (Tasks 1 and 2 of /scratch/finish/AGENTS.md). Adapted from
# 1_ptrag_replogle_de/launchers/run_state_replogle_array.sbatch: same
# orchestrator flags, only the paths and the node differ.
#
# One array task per (dataset, fold): train -> predict -> metrics.
#   GROUP=replogle  array 0-9  dataset = (k562, rpe1)[i/5], fold = i%5
#   GROUP=adamson   array 0-4  fold = i
# MODEL=state|ptrag (ptrag adds --genept-path).
#
# Setups are pre-generated (not regenerated here):
#   replogle: /scratch/saigum_2/runs/ptrag_replogle_20261014/setup
#             (copy of state_replogle_20261010/setup, paths rewritten only)
#   adamson:  /scratch/saigum_2/runs/state_ptrag_adamson_20261014/setup
#
# Submit:
#   sbatch -J ptrag-replogle --array=0-9 --export=ALL,MODEL=ptrag,GROUP=replogle run_state_ptrag_gnode074.sbatch
#   sbatch -J state-adamson  --array=0-4 --export=ALL,MODEL=state,GROUP=adamson  run_state_ptrag_gnode074.sbatch
#   sbatch -J ptrag-adamson  --array=0-4 --export=ALL,MODEL=ptrag,GROUP=adamson  run_state_ptrag_gnode074.sbatch
# Re-submitting resumes (newest checkpoint; finished stages are skipped).
# Task logs are opened in "w" mode: copy a failed log before resubmitting.

#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
# /scratch is node-local; the copy lives on gnode074.
#SBATCH --nodelist=gnode074
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --mail-user=sairam.babu@research.iiit.ac.in
#SBATCH --mail-type=END,FAIL
#SBATCH --output=/scratch/saigum_2/runs/slurm_logs/%x-%A_%a.out

set -Eeuo pipefail

FINISH=/scratch/finish
PTRAG_ROOT="$FINISH/1_ptrag_replogle_de/code/PT-RAG_ICLR"
PYTHON_BIN="${PYTHON_BIN:-/home2/saigum/envs/gts/bin/python}"
GENEPT="$FINISH/1_ptrag_replogle_de/data/genept_gene_embeddings.pickle"
MODEL="${MODEL:?set MODEL=state|ptrag}"
GROUP="${GROUP:?set GROUP=replogle|adamson}"

case "$GROUP" in
    replogle)
        DATASETS=(replogle_k562_essential replogle_rpe1_essential)
        RUN_ROOT=/scratch/saigum_2/runs/ptrag_replogle_20261014 ;;
    adamson)
        DATASETS=(adamson)
        RUN_ROOT="${RUN_ROOT:-/scratch/saigum_2/runs/state_ptrag_adamson_20261014}" ;;
    *) echo "ERROR: GROUP must be replogle or adamson" >&2; exit 2 ;;
esac
case "$MODEL" in
    state) MODEL_ARGS=() ;;
    ptrag) MODEL_ARGS=(--genept-path "$GENEPT") ;;
    *) echo "ERROR: MODEL must be state or ptrag" >&2; exit 2 ;;
esac
SETUP_ROOT="$RUN_ROOT/setup"
RESULTS_ROOT="$RUN_ROOT/results"

N_TASKS=$(( ${#DATASETS[@]} * 5 ))
TASK_ID="${SLURM_ARRAY_TASK_ID:-${TASK_ID:-0}}"
if (( TASK_ID < 0 || TASK_ID >= N_TASKS )); then
    echo "ERROR: array index $TASK_ID is outside 0-$(( N_TASKS - 1 ))" >&2
    exit 2
fi
DATASET="${DATASETS[$(( TASK_ID / 5 ))]}"
FOLD=$(( TASK_ID % 5 ))

for path in "$PYTHON_BIN" "$SETUP_ROOT/manifest.json" "$PTRAG_ROOT/scripts/orchestrate_canonical_benchmark.py"; do
    if [[ ! -e "$path" ]]; then
        echo "ERROR: required path does not exist: $path" >&2
        exit 2
    fi
done

export PYTHONUNBUFFERED=1
export WANDB_MODE=disabled
export WANDB_DISABLED=true
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-8}}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export STATE_KEEP_ALL_PERIODIC_CKPTS=0  # keep only the newest periodic checkpoint
export SCLAMBDA_SCRIPTS="$FINISH/1_ptrag_replogle_de/code/scLAMBDA/scripts"
mkdir -p "$RESULTS_ROOT/status"

echo "[$(date --iso-8601=seconds)] model=$MODEL task=$TASK_ID dataset=$DATASET fold=$FOLD host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-unset}"

# The orchestrator sets CUDA_VISIBLE_DEVICES for its children; pass the
# device Slurm allocated.
GPU_ID="${CUDA_VISIBLE_DEVICES:-0}"
GPU_ID="${GPU_ID%%,*}"
"$PYTHON_BIN" "$PTRAG_ROOT/scripts/orchestrate_canonical_benchmark.py" \
    --repo-root "$PTRAG_ROOT" \
    --manifest "$SETUP_ROOT/manifest.json" \
    --output-root "$RESULTS_ROOT" \
    --status-path "$RESULTS_ROOT/status/${DATASET}_fold_${FOLD}_${MODEL}.json" \
    --python-bin "$PYTHON_BIN" \
    --gpu-ids "$GPU_ID" \
    --max-parallel 1 \
    --models "$MODEL" \
    --datasets "$DATASET" \
    --folds "$FOLD" \
    --mode all \
    --resume \
    --in-memory-x \
    "${MODEL_ARGS[@]}" \
    --max-steps "${STATE_MAX_STEPS:-6000}" \
    --val-freq "${STATE_VAL_FREQ:-500}" \
    --ckpt-every-n-steps "${STATE_CKPT_EVERY:-500}" \
    --batch-size "${STATE_BATCH_SIZE:-4}" \
    --num-workers "${STATE_NUM_WORKERS:-0}"

echo "[$(date --iso-8601=seconds)] task=$TASK_ID finished"
