#!/bin/bash
# RECOVERED from codex transcript /home2/saigum/.codex/sessions/2026/09/07/rollout-2026-09-07T15-48-57-01a07b60-d0ee-7cc0-b70f-ae74be5f096d.jsonl ; original path /scratch/saigum/scLAMBDA/job_launch/sclambda_inference_only_failed_20260907.sbatch (gnode071/gnode075 /scratch/saigum); replayed patches: add@2026-09-07T16:52:27, update@2026-09-07T16:53:00
#SBATCH --job-name=sclambda-inference-retry
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:3
#SBATCH --mem=102G
#SBATCH --time=3-00:00:00
#SBATCH --output=/scratch/saigum/scLAMBDA/sclambda-inference-retry-%j.out
#SBATCH --error=/scratch/saigum/scLAMBDA/sclambda-inference-retry-%j.err

# Retry inference only for trained scLAMBDA folds whose previous inference
# failed.  This script never schedules or invokes scLAMBDA training.

set -Eeuo pipefail

SCLAMBDA_ROOT="${SCLAMBDA_ROOT:-/scratch/saigum/scLAMBDA}"
RUN_ROOT="${RUN_ROOT:-$SCLAMBDA_ROOT/runs/fivefold_fixed_splits/sclambda_fixed_splits_20260907}"
PYTHON_BIN="${PYTHON_BIN:-/home2/saigum/envs/gts/bin/python}"
EVALUATOR="${EVALUATOR:-lowmem}"

cd "$SCLAMBDA_ROOT"
mkdir -p "$RUN_ROOT/slurm_logs"
exec >> "$RUN_ROOT/slurm_logs/inference-retry-${SLURM_JOB_ID:-local}.log" 2>&1

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-10}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-10}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-10}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-10}"
export MPLCONFIGDIR="$RUN_ROOT/matplotlib"
export NUMBA_CACHE_DIR="$RUN_ROOT/numba_cache"

if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "ERROR: Python executable is not executable: $PYTHON_BIN" >&2
    exit 2
fi

"$PYTHON_BIN" "$SCLAMBDA_ROOT/scripts/orchestrate_sclambda_inference_only.py" \
    --run-root "$RUN_ROOT" \
    --evaluation-root "$RUN_ROOT/evaluation" \
    --gpu-ids 0 1 2 \
    --max-parallel 3 \
    --python-bin "$PYTHON_BIN" \
    --evaluator "$EVALUATOR" \
    --prediction-batch-size 64 \
    --prediction-control-cells 0 \
    --deg-control-cells 1024 \
    --distribution-sample-size 0 \
    --cpus-per-allocation 32 \
    --memory-gb 102 \
    --poll-seconds 15
