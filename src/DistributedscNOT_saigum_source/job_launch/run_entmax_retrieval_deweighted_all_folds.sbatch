#!/bin/bash
#SBATCH --job-name=entmax-deweighted-all
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=36
#SBATCH --gres=gpu:3
#SBATCH --mem=96G
#SBATCH --nodelist=gnode084
#SBATCH --time=80:00:00
#SBATCH --output=/scratch/saigum/DistributedscNOT/entmax-deweighted-all-%j.out
#SBATCH --error=/scratch/saigum/DistributedscNOT/entmax-deweighted-all-%j.err

set -Eeuo pipefail

REPO_ROOT="${REPO_ROOT:-/scratch/saigum/DistributedscNOT}"
RUN_ROOT="${RUN_ROOT:-$REPO_ROOT/benchmark_runs/entmax_retrieval_deweighted_all_folds}"
OUTPUT_ROOT="$(dirname "$RUN_ROOT")"
RUN_NAME="$(basename "$RUN_ROOT")"

cd "$REPO_ROOT"
source ~/envs/gts/bin/activate
PYTHON_BIN="${PYTHON_BIN:-/home2/saigum/envs/gts/bin/python}"

mkdir -p "$RUN_ROOT/slurm_logs"
exec >> "$RUN_ROOT/slurm_logs/slurm-${SLURM_JOB_ID:-local}.log" 2>&1

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONUNBUFFERED=1
export WANDB_MODE=disabled
export WANDB_DISABLED=true
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}"
export NUMBA_CACHE_DIR="$RUN_ROOT/numba_cache"
export MPLCONFIGDIR="$RUN_ROOT/matplotlib"

echo "[$(date --iso-8601=seconds)] Starting Entmax DE-weighted all-fold benchmark"
echo "Run root: $RUN_ROOT"
echo "Python:   $PYTHON_BIN"

ORCHESTRATOR_RC=0
"$PYTHON_BIN" "$REPO_ROOT/benchmark_runs/orchestrate_soft_retrieval_five_datasets.py" \
  --run-name "$RUN_NAME" \
  --python-exe "$PYTHON_BIN" \
  --datasets adamson norman replogle_k562_essential replogle_rpe1_essential \
  --models retrieval_only_entmax_retrieval_pretrain_deweighted retrieval_composed_delta_entmax_retrieval_pretrain_deweighted \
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
  --datasets adamson norman replogle_k562_essential replogle_rpe1_essential \
  --models retrieval_only_entmax_retrieval_pretrain_deweighted retrieval_composed_delta_entmax_retrieval_pretrain_deweighted \
  --n-folds 5

echo "[$(date --iso-8601=seconds)] Entmax DE-weighted all-fold benchmark finished"
if (( ORCHESTRATOR_RC != 0 )); then
  echo "One or more tasks failed; inspect $REPORT_ROOT/collection_failures.json" >&2
  exit "$ORCHESTRATOR_RC"
fi
