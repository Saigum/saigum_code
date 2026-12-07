#!/bin/bash
#SBATCH --job-name=od-rsr-5fold
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=36
#SBATCH --gres=gpu:3
#SBATCH --mem=90G
#SBATCH --nodelist=gnode084
#SBATCH --time=90:00:00
#SBATCH --output=/scratch/saigum/DistributedscNOT/od-rsr-5fold-%j.out
#SBATCH --error=/scratch/saigum/DistributedscNOT/od-rsr-5fold-%j.err

set -Eeuo pipefail

REPO_ROOT="${REPO_ROOT:-/scratch/saigum/DistributedscNOT}"
RUN_ROOT="${RUN_ROOT:-$REPO_ROOT/benchmark_runs/fivefold_retrieval_prior_ablations/od_rsr_canonical_fivefold}"
OUTPUT_ROOT="$(dirname "$RUN_ROOT")"
RUN_NAME="$(basename "$RUN_ROOT")"
PYTHON_BIN="${PYTHON_BIN:-/home2/saigum/envs/gts/bin/python}"

cd "$REPO_ROOT"
source ~/envs/gts/bin/activate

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

echo "[$(date --iso-8601=seconds)] Starting canonical five-fold OD-RSR benchmark"
echo "Run root: $RUN_ROOT"
echo "Python:   $PYTHON_BIN"
echo "GPUs:     ${CUDA_VISIBLE_DEVICES:-0,1,2}"

exec "$PYTHON_BIN" "$REPO_ROOT/benchmark_runs/run_fivefold_retrieval_prior_ablations.py" \
  --run-name "$RUN_NAME" \
  --python-exe "$PYTHON_BIN" \
  --datasets adamson norman replogle_k562_essential replogle_rpe1_essential \
  --models retrieval_composed_od_rsr \
  --n-folds 5 \
  --gpu-ids 0 1 2 \
  --max-concurrent 3 \
  --per-task-timeout-hours 24
