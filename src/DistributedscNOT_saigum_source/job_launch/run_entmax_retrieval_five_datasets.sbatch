#!/bin/bash
#SBATCH --job-name=entmax-retrieval
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=36
#SBATCH --gres=gpu:2
#SBATCH --mem=96G
#SBATCH --time=80:00:00
#SBATCH --output=/scratch/saigum/DistributedscNOT/entmax-retrieval-%j.out
#SBATCH --error=/scratch/saigum/DistributedscNOT/entmax-retrieval-%j.err

# Five-fold training and held-out inference for the response-calibrated
# composed-delta entmax model.  main.py writes a checkpoint, test metrics, and
# per-query full-bank retrieval diagnostics for every task.  The shared
# scheduler permits two ordinary tasks but only one memory-heavy Replogle task
# at a time.

set -Eeuo pipefail

REPO_ROOT="${REPO_ROOT:-/scratch/saigum/DistributedscNOT}"
RUN_ROOT="${RUN_ROOT:-$REPO_ROOT/benchmark_runs/entmax_retrieval_five_datasets/entmax_composed_delta_v1}"
OUTPUT_ROOT="$(dirname "$RUN_ROOT")"
RUN_NAME="$(basename "$RUN_ROOT")"

cd "$REPO_ROOT"
source ~/envs/gts/bin/activate
PYTHON_BIN="${PYTHON_BIN:-/home2/saigum/envs/gts/bin/python}"

mkdir -p "$RUN_ROOT/slurm_logs"
exec >> "$RUN_ROOT/slurm_logs/slurm-${SLURM_JOB_ID:-local}.log" 2>&1

echo "[$(date --iso-8601=seconds)] Starting response-calibrated entmax retrieval"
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
export NUMBA_CACHE_DIR="$RUN_ROOT/numba_cache"
export MPLCONFIGDIR="$RUN_ROOT/matplotlib"

ORCHESTRATOR_RC=0
"$PYTHON_BIN" "$REPO_ROOT/benchmark_runs/orchestrate_soft_retrieval_five_datasets.py" \
    --run-name "$RUN_NAME" \
    --python-exe "$PYTHON_BIN" \
    --datasets \
        adamson \
        norman \
        dixit \
        replogle_k562_essential \
        replogle_rpe1_essential \
    --models retrieval_composed_delta_entmax \
    --folds 0 1 2 3 4 \
    --gpu-ids 0 1 \
    --max-concurrent 2 \
    --split-root "$REPO_ROOT/benchmark_runs/retrieval_otgenepert_task_benchmark/splits" \
    --output-root "$OUTPUT_ROOT" \
    --per-task-timeout-hours 12 || ORCHESTRATOR_RC=$?

REPORT_ROOT="$RUN_ROOT/reports"
"$PYTHON_BIN" "$REPO_ROOT/benchmark_runs/collect_and_plot_retrieval_prior_ablations.py" \
    --output-root "$RUN_ROOT" \
    --report-root "$REPORT_ROOT" \
    --datasets \
        adamson \
        norman \
        dixit \
        replogle_k562_essential \
        replogle_rpe1_essential \
    --models retrieval_composed_delta_entmax \
    --n-folds 5

"$PYTHON_BIN" "$REPO_ROOT/benchmark_runs/compare_entmax_to_nonretrieval.py" \
    --entmax-summary "$REPORT_ROOT/summary_metrics.csv" \
    --reference-summary "$REPO_ROOT/final_resultset/summary_metrics.csv" \
    --output-dir "$REPORT_ROOT"

echo "[$(date --iso-8601=seconds)] Entmax retrieval training, inference, and comparison finished"
if (( ORCHESTRATOR_RC != 0 )); then
    echo "ERROR: one or more training/inference tasks failed; see the collected failure report." >&2
    exit "$ORCHESTRATOR_RC"
fi
