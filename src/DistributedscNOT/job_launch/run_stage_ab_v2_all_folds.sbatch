#!/bin/bash
# Submit the Stage A / Stage B response-program-decomposition family across
# all five common folds for Adamson, Norman, and both Replogle datasets.
#
# Stage A ("retrieval_composed_delta_entmax_stage_a_v2") is C0
# (retrieval_composed_delta_entmax_retrieval_pretrain_deweighted_v2) plus the
# train-only shared/specific response-program decomposition
# (Delta_i = mu + B @ a_i), logged as a diagnostic only.
#
# Stage B ("retrieval_composed_delta_entmax_stage_b_v2") adds the
# rank-consistency retrieval-pretraining loss on top of Stage A's
# decomposition, training the retrieval scorer to rank donors the way their
# program coefficients actually agree with the held-out target instead of
# only through the reconstructed mixture's error.
#
# Unlike the signed-retrieval-v2 family (C0 -> S1/S2 via
# ot_gene_pert_init_checkpoint_path), Stage A and Stage B are independent
# from-scratch training runs -- neither initializes from another run's
# checkpoint -- so both launch immediately with no cross-model dependency
# gating. See job_launch/run_signed_retrieval_v2_all_folds.sbatch for that
# reference pattern.

#SBATCH --job-name=stage-ab-v2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=36
#SBATCH --gres=gpu:2
#SBATCH --mem=96G
#SBATCH --time=60:00:00
#SBATCH --output=/scratch/saigum/DistributedscNOT/stage-ab-v2-%j.out
#SBATCH --error=/scratch/saigum/DistributedscNOT/stage-ab-v2-%j.err

set -Eeuo pipefail

REPO_ROOT="${REPO_ROOT:-/scratch/saigum/DistributedscNOT}"
PYTHON_BIN="${PYTHON_BIN:-/home2/saigum/envs/gts/bin/python}"
if [[ -n "${RUN_ROOT:-}" ]]; then
  # When a custom root is supplied, use its basename unless RUN_NAME was
  # explicitly supplied as well.
  RUN_NAME="${RUN_NAME:-$(basename "$RUN_ROOT")}"
else
  RUN_NAME="${RUN_NAME:-stage_ab_v2_all_folds}"
  RUN_ROOT="$REPO_ROOT/benchmark_runs/signed_retrieval_v2/$RUN_NAME"
fi
OUTPUT_ROOT="$(dirname "$RUN_ROOT")"

# Override MODELS with a whitespace-separated subset when a staged run is
# desired (e.g. MODELS=retrieval_composed_delta_entmax_stage_a_v2 to run only
# Stage A first). The default runs both Stage A and Stage B.
MODELS="${MODELS:-retrieval_composed_delta_entmax_stage_a_v2 retrieval_composed_delta_entmax_stage_b_v2}"
DATASETS="${DATASETS:-adamson norman replogle_k562_essential replogle_rpe1_essential}"
GPU_IDS="${GPU_IDS:-0 1}"
MAX_CONCURRENT="${MAX_CONCURRENT:-2}"
MAX_RETRIES="${MAX_RETRIES:-1}"
PER_TASK_TIMEOUT_HOURS="${PER_TASK_TIMEOUT_HOURS:-12}"
POLL_SECONDS="${POLL_SECONDS:-30}"

cd "$REPO_ROOT"
source ~/envs/gts/bin/activate

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "ERROR: Python executable is not executable: $PYTHON_BIN" >&2
  exit 2
fi

mkdir -p "$RUN_ROOT/slurm_logs"
exec >> "$RUN_ROOT/slurm_logs/slurm-${SLURM_JOB_ID:-local}.log" 2>&1

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONUNBUFFERED=1
export WANDB_MODE=disabled
export WANDB_DISABLED=true
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True,max_split_size_mb:128}"
export CUDA_MODULE_LOADING="${CUDA_MODULE_LOADING:-LAZY}"
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-2}"
export NUMBA_CACHE_DIR="$RUN_ROOT/numba_cache"
export MPLCONFIGDIR="$RUN_ROOT/matplotlib"

echo "[$(date --iso-8601=seconds)] Starting Stage A / Stage B five-fold run"
echo "Run root: $RUN_ROOT"
echo "Datasets: $DATASETS"
echo "Models:   $MODELS"
echo "Python:   $PYTHON_BIN"

read -r -a DATASET_ARGS <<< "$DATASETS"
read -r -a MODEL_ARGS <<< "$MODELS"
read -r -a GPU_ARGS <<< "$GPU_IDS"

# Optional non-training checks:
#   PREPARE_ONLY=1 sbatch ...   # generate configs and exit
#   DRY_RUN=1 sbatch ...        # print the per-task commands and exit
ORCH_MODE_ARGS=()
if [[ "${PREPARE_ONLY:-0}" == "1" ]]; then
  ORCH_MODE_ARGS+=(--prepare-only)
elif [[ "${DRY_RUN:-0}" == "1" ]]; then
  ORCH_MODE_ARGS+=(--dry-run)
fi

"$PYTHON_BIN" "$REPO_ROOT/benchmark_runs/orchestrate_soft_retrieval_five_datasets.py" \
  --run-name "$RUN_NAME" \
  --python-exe "$PYTHON_BIN" \
  --datasets "${DATASET_ARGS[@]}" \
  --models "${MODEL_ARGS[@]}" \
  --folds 0 1 2 3 4 \
  --gpu-ids "${GPU_ARGS[@]}" \
  --max-concurrent "$MAX_CONCURRENT" \
  --max-retries "$MAX_RETRIES" \
  --split-root "$REPO_ROOT/benchmark_runs/retrieval_otgenepert_task_benchmark/splits" \
  --output-root "$OUTPUT_ROOT" \
  --per-task-timeout-hours "$PER_TASK_TIMEOUT_HOURS" \
  --poll-seconds "$POLL_SECONDS" \
  "${ORCH_MODE_ARGS[@]}"

echo "[$(date --iso-8601=seconds)] Stage A / Stage B five-fold run finished"
