#!/bin/bash
# RECOVERED from codex transcript /home2/saigum/.codex/sessions/2026/09/07/rollout-2026-09-07T15-48-57-01a07b60-d0ee-7cc0-b70f-ae74be5f096d.jsonl ; original path /scratch/saigum/scLAMBDA/job_launch/sclambda_fixed_splits_20260907.sbatch (gnode071/gnode075 /scratch/saigum); replayed patches: add@2026-09-07T12:13:28
#SBATCH --job-name=sclambda-four-datasets
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:3
#SBATCH --mem=102G
#SBATCH --time=7-00:00:00
#SBATCH --output=/scratch/saigum/scLAMBDA/sclambda-four-datasets-%j.out
#SBATCH --error=/scratch/saigum/scLAMBDA/sclambda-four-datasets-%j.err

# Train four datasets on the canonical five folds.  Each GPU slot runs one
# task at a time.  Inference is best effort; its failure is logged per task
# and does not stop the remaining training queue.

set -Eeuo pipefail

REPO_ROOT="${REPO_ROOT:-/scratch/saigum}"
SCLAMBDA_ROOT="${SCLAMBDA_ROOT:-$REPO_ROOT/scLAMBDA}"
RUN_ROOT="${RUN_ROOT:-$SCLAMBDA_ROOT/runs/fivefold_fixed_splits/sclambda_fixed_splits_20260907}"
PYTHON_BIN="${PYTHON_BIN:-/home2/saigum/envs/gts/bin/python}"

cd "$SCLAMBDA_ROOT"
if [[ -f /home2/saigum/envs/gts/bin/activate ]]; then
    source /home2/saigum/envs/gts/bin/activate
fi

mkdir -p "$RUN_ROOT/slurm_logs"
exec >> "$RUN_ROOT/slurm_logs/slurm-${SLURM_JOB_ID:-local}.log" 2>&1

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONUNBUFFERED=1
export WANDB_MODE=disabled
export WANDB_DISABLED=true
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-10}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-10}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-10}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-10}"
export NUMBA_CACHE_DIR="$RUN_ROOT/numba_cache"
export MPLCONFIGDIR="$RUN_ROOT/matplotlib"

if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "ERROR: Python executable is not executable: $PYTHON_BIN" >&2
    exit 2
fi

ORCHESTRATOR_RC=0
"$PYTHON_BIN" "$SCLAMBDA_ROOT/scripts/orchestrate_sclambda_train_eval.py" \
    --manifest-path "$RUN_ROOT/generated_task_manifest.json" \
    --datasets adamson norman replogle_rpe1_essential replogle_k562_essential \
    --folds 0 1 2 3 4 \
    --gpu-ids 0 1 2 \
    --max-parallel 3 \
    --python-bin "$PYTHON_BIN" \
    --inference-script "$SCLAMBDA_ROOT/scripts/evaluate_sclambda_fixed_split_test.py" \
    --evaluation-root "$RUN_ROOT/evaluation" \
    --cpus-per-allocation 32 \
    --memory-gb 102 \
    --inference-timeout-minutes 0 \
    || ORCHESTRATOR_RC=$?

echo "scLAMBDA train/eval orchestration finished with rc=${ORCHESTRATOR_RC}"
exit "$ORCHESTRATOR_RC"
