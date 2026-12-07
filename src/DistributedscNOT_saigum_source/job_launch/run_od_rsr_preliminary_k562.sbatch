#!/bin/bash
#SBATCH --job-name=od-rsr-diag
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=36
#SBATCH --gres=gpu:1
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=/scratch/saigum/DistributedscNOT/od-rsr-diag-%j.out
#SBATCH --error=/scratch/saigum/DistributedscNOT/od-rsr-diag-%j.err

set -Eeuo pipefail
REPO_ROOT="${REPO_ROOT:-/scratch/saigum/DistributedscNOT}"
cd "$REPO_ROOT"
source ~/envs/gts/bin/activate
export PYTHONUNBUFFERED=1
export WANDB_MODE=disabled
export WANDB_DISABLED=true
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-/tmp/od_rsr_numba}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/od_rsr_mpl}"

exec /home2/saigum/envs/gts/bin/python \
  "$REPO_ROOT/benchmark_runs/od_rsr_preliminary.py" \
  --device cuda \
  --output "$REPO_ROOT/benchmark_runs/od_rsr_preliminary/k562_fold0.json"
