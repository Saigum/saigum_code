#!/bin/bash
#SBATCH --job-name=signed-retrieval-f0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:4
#SBATCH --mem=90G
#SBATCH --partition=u22
#SBATCH --account=research
#SBATCH --nodelist=gnode072
#SBATCH --time=72:00:00
#SBATCH --output=/scratch/saigum/DistributedscNOT/signed-retrieval-f0-%j.out
#SBATCH --error=/scratch/saigum/DistributedscNOT/signed-retrieval-f0-%j.err

# Resumable continuation for the signed-retrieval fold-0 screen.  Completed
# metrics are skipped; this invocation targets only the unfinished Replogle
# tasks.  The existing positive-only Entmax/deweighted result is the control
# and is not rerun here.

set -Eeuo pipefail

REPO_ROOT="${REPO_ROOT:-/scratch/saigum/DistributedscNOT}"
RUN_ROOT="${RUN_ROOT:-$REPO_ROOT/benchmark_runs/signed_retrieval_five_datasets/signed_retrieval_v1}"
OUTPUT_ROOT="$(dirname "$RUN_ROOT")"
RUN_NAME="$(basename "$RUN_ROOT")"

cd "$REPO_ROOT"
source ~/envs/gts/bin/activate
PYTHON_BIN="${PYTHON_BIN:-/home2/saigum/envs/gts/bin/python}"

mkdir -p "$RUN_ROOT/slurm_logs"
exec >> "$RUN_ROOT/slurm_logs/slurm-${SLURM_JOB_ID:-local}.log" 2>&1

echo "[$(date --iso-8601=seconds)] Starting signed retrieval fold-0 screen"
echo "Repository: $REPO_ROOT"
echo "Run root:   $RUN_ROOT"
echo "Python:     $PYTHON_BIN"
echo "GPUs:       ${CUDA_VISIBLE_DEVICES:-allocated GPUs}"

if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "ERROR: Python executable is not executable: $PYTHON_BIN" >&2
    exit 2
fi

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

ORCHESTRATOR_RC=0
"$PYTHON_BIN" "$REPO_ROOT/benchmark_runs/orchestrate_soft_retrieval_five_datasets.py" \
    --run-name "$RUN_NAME" \
    --python-exe "$PYTHON_BIN" \
    --datasets \
        replogle_k562_essential \
        replogle_rpe1_essential \
    --models \
        retrieval_composed_delta_entmax_signed_split_deweighted \
        retrieval_composed_delta_entmax_dual_positive_deweighted \
        retrieval_composed_delta_entmax_dual_signed_deweighted \
    --folds 0 \
    --gpu-ids 0 1 2 3 \
    --max-concurrent 1 \
    --max-retries 1 \
    --split-root "$REPO_ROOT/benchmark_runs/retrieval_otgenepert_task_benchmark/splits" \
    --output-root "$OUTPUT_ROOT" \
    --per-task-timeout-hours 12 \
    --poll-seconds 30 || ORCHESTRATOR_RC=$?

echo "[$(date --iso-8601=seconds)] Signed retrieval fold-0 screen finished"
if (( ORCHESTRATOR_RC != 0 )); then
    echo "ERROR: one or more tasks failed; inspect $RUN_ROOT/orchestrator/task_status.csv" >&2
    exit "$ORCHESTRATOR_RC"
fi

echo "Results and task status are under: $RUN_ROOT"
