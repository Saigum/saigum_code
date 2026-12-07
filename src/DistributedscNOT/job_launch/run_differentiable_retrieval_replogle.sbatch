#!/bin/bash
#SBATCH --job-name=diff-retrieval-replogle
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=36
#SBATCH --gres=gpu:2
#SBATCH --mem=96G
#SBATCH --time=70:00:00
#SBATCH --output=/scratch/saigum/DistributedscNOT/diff-retrieval-replogle-%j.out
#SBATCH --error=/scratch/saigum/DistributedscNOT/diff-retrieval-replogle-%j.err
#SBATCH --mail-user=sairam.babu@research.iiit.ac.in
#SBATCH --mail-type=BEGIN,END,FAIL

# Run the two Replogle datasets through the same training + inference
# orchestrator used for the five-dataset differentiable-retrieval sweep.
# The orchestrator owns the two-GPU scheduler and limits concurrency to two.

set -Eeuo pipefail

REPO_ROOT="${REPO_ROOT:-/scratch/saigum/DistributedscNOT}"
cd "$REPO_ROOT"

RUN_ROOT="${RUN_ROOT:-$REPO_ROOT/benchmark_runs/soft_retrieval_five_datasets/soft_retrieval_replogle_v1}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$(dirname "$RUN_ROOT")}"
RUN_NAME="${RUN_NAME:-$(basename "$RUN_ROOT")}"
ORCHESTRATOR="${ORCHESTRATOR:-$REPO_ROOT/benchmark_runs/orchestrate_soft_retrieval_five_datasets.py}"
PYTHON_BIN="${1:-${PYTHON_BIN:-python}}"

mkdir -p "$RUN_ROOT/orchestrator" "$RUN_ROOT/slurm_logs"
exec >> "$RUN_ROOT/slurm_logs/slurm-${SLURM_JOB_ID:-local}.log" 2>&1

echo "[$(date --iso-8601=seconds)] Starting Replogle differentiable-retrieval sweep"
echo "Repository: $REPO_ROOT"
echo "Run root:   $RUN_ROOT"
echo "Output root: $OUTPUT_ROOT"
echo "Run name:   $RUN_NAME"
echo "Python:     $PYTHON_BIN"
echo "Host:       $(hostname)"
echo "GPUs:       ${CUDA_VISIBLE_DEVICES:-allocated GPUs}"

if [[ ! -f "$ORCHESTRATOR" ]]; then
    echo "ERROR: orchestrator not found: $ORCHESTRATOR" >&2
    echo "Restore benchmark_runs/orchestrate_soft_retrieval_five_datasets.py (and the" >&2
    echo "main/inference entrypoints it calls) before submitting this batch job." >&2
    exit 2
fi

if [[ "$PYTHON_BIN" == */* ]]; then
    if [[ ! -x "$PYTHON_BIN" ]]; then
        echo "ERROR: Python executable is not executable: $PYTHON_BIN" >&2
        exit 2
    fi
elif ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    echo "ERROR: Python executable not found: $PYTHON_BIN" >&2
    exit 2
fi

# Slurm normally remaps the allocated GPUs to local IDs 0 and 1. The
# orchestrator launches one task per local GPU, so at most two jobs run at
# once. --parallel-replogle enables two concurrent Replogle tasks.
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONUNBUFFERED=1

"$PYTHON_BIN" "$ORCHESTRATOR" \
    --run-name "$RUN_NAME" \
    --python-exe "$PYTHON_BIN" \
    --datasets replogle_k562_essential replogle_rpe1_essential \
    --gpu-ids 0 1 \
    --max-concurrent 2 \
    --split-root "$REPO_ROOT/benchmark_runs/retrieval_otgenepert_task_benchmark/splits" \
    --output-root "$OUTPUT_ROOT" \
    --parallel-replogle

echo "[$(date --iso-8601=seconds)] Replogle differentiable-retrieval sweep finished"
