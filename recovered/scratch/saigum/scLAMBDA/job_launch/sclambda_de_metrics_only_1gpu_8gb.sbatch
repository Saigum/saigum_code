#!/bin/bash
# RECOVERED from codex transcript /home2/saigum/.codex/sessions/2026/09/07/rollout-2026-09-07T15-48-57-01a07b60-d0ee-7cc0-b70f-ae74be5f096d.jsonl ; original path /scratch/saigum/scLAMBDA/job_launch/sclambda_de_metrics_only_1gpu_8gb.sbatch (gnode071/gnode075 /scratch/saigum); replayed patches: add@2026-09-13T15:19:55, update@2026-09-13T15:42:56
#SBATCH --job-name=sclambda-de-only
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=8G
#SBATCH --time=3-00:00:00
#SBATCH --output=/scratch/saigum/scLAMBDA/sclambda-de-only-%j.out
#SBATCH --error=/scratch/saigum/scLAMBDA/sclambda-de-only-%j.err

# Recompute only the missing scLAMBDA DE metrics from existing checkpoints.
# This updates test/de_mse, test/pseudo_bulked_pcc_de, and
# test/pseudo_bulked_delta_pcc_de in the existing fold JSONs. No training,
# distribution metrics, p-values, or non-DE metrics are recomputed.

set -uo pipefail

SCLAMBDA_ROOT="${SCLAMBDA_ROOT:-/scratch/saigum/scLAMBDA}"
RUN_ROOT="${RUN_ROOT:-$SCLAMBDA_ROOT/runs/fivefold_fixed_splits/sclambda_fixed_splits_20260907}"
EVALUATION_ROOT="${EVALUATION_ROOT:-$RUN_ROOT/evaluation}"
PYTHON_BIN="${PYTHON_BIN:-/home2/saigum/envs/gts/bin/python}"
GPU_ID="${GPU_ID:-0}"
PREDICTION_BATCH_SIZE="${PREDICTION_BATCH_SIZE:-16}"
PREDICTION_CONTROL_CELLS="${PREDICTION_CONTROL_CELLS:-0}"

cd "$SCLAMBDA_ROOT" || exit 2
if [[ -f /home2/saigum/envs/gts/bin/activate ]]; then
    # shellcheck disable=SC1091
    source /home2/saigum/envs/gts/bin/activate
fi

mkdir -p "$RUN_ROOT/slurm_logs" "$EVALUATION_ROOT/task_logs"
exec >> "$RUN_ROOT/slurm_logs/de-only-${SLURM_JOB_ID:-local}.log" 2>&1

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export PYTHONUNBUFFERED=1
export WANDB_MODE=disabled
export WANDB_DISABLED=true
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-8}"
export MPLCONFIGDIR="$RUN_ROOT/matplotlib"
export NUMBA_CACHE_DIR="$EVALUATION_ROOT/numba_cache"

if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "ERROR: Python executable is not executable: $PYTHON_BIN" >&2
    exit 2
fi

RC=0
for DATASET in adamson replogle_k562_essential replogle_rpe1_essential; do
    for FOLD in 0 1 2 3 4; do
        TASK_LOG="$EVALUATION_ROOT/task_logs/de_only_${DATASET}_fold_${FOLD}.log"
        echo "Starting DE-only evaluation: ${DATASET} fold ${FOLD}"
        "$PYTHON_BIN" "$SCLAMBDA_ROOT/scripts/evaluate_sclambda_de_metrics_only.py" \
            --sclambda-root "$RUN_ROOT" \
            --dataset "$DATASET" \
            --fold "$FOLD" \
            --output-root "$EVALUATION_ROOT" \
            --gpu-id "$GPU_ID" \
            --prediction-batch-size "$PREDICTION_BATCH_SIZE" \
            --prediction-control-cells "$PREDICTION_CONTROL_CELLS" \
            > "$TASK_LOG" 2>&1
        TASK_RC=$?
        if [[ "$TASK_RC" -eq 0 ]]; then
            echo "Completed DE-only evaluation: ${DATASET} fold ${FOLD}"
        else
            echo "FAILED DE-only evaluation: ${DATASET} fold ${FOLD}; see ${TASK_LOG}"
            RC="$TASK_RC"
        fi
    done
done

echo "scLAMBDA DE-only evaluation finished with rc=${RC}"
exit "$RC"
