#!/bin/bash
# RECOVERED from codex transcript /home2/saigum/.codex/sessions/2026/09/07/rollout-2026-09-07T15-48-57-01a07b60-d0ee-7cc0-b70f-ae74be5f096d.jsonl ; original path /scratch/saigum/scLAMBDA/job_launch/sclambda_inference_1gpu_8gb.sbatch (gnode071/gnode075 /scratch/saigum); replayed patches: add@2026-09-09T14:01:28
#SBATCH --job-name=sclambda-inference-1gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=8G
#SBATCH --time=3-00:00:00
#SBATCH --output=/scratch/saigum/scLAMBDA/sclambda-inference-1gpu-%j.out
#SBATCH --error=/scratch/saigum/scLAMBDA/sclambda-inference-1gpu-%j.err

# Recompute held-out scLAMBDA metrics from existing checkpoints on one GPU.
# This intentionally reruns every requested fold, including folds that already
# have an older metrics JSON, so the corrected DE metrics replace the previous
# silent-zero values.  No training is scheduled here.

set -uo pipefail

SCLAMBDA_ROOT="${SCLAMBDA_ROOT:-/scratch/saigum/scLAMBDA}"
RUN_ROOT="${RUN_ROOT:-$SCLAMBDA_ROOT/runs/fivefold_fixed_splits/sclambda_fixed_splits_20260907}"
EVALUATION_ROOT="${EVALUATION_ROOT:-$RUN_ROOT/evaluation}"
PYTHON_BIN="${PYTHON_BIN:-/home2/saigum/envs/gts/bin/python}"
GPU_ID="${GPU_ID:-0}"
PREDICTION_BATCH_SIZE="${PREDICTION_BATCH_SIZE:-16}"
PREDICTION_CONTROL_CELLS="${PREDICTION_CONTROL_CELLS:-0}"
DEG_CONTROL_CELLS="${DEG_CONTROL_CELLS:-512}"
# 512 keeps OT/distribution comparisons within the 8 GB host-memory request.
# The scalar and DE metrics still use all control cells when
# PREDICTION_CONTROL_CELLS=0; only distribution metrics are sampled.
DISTRIBUTION_SAMPLE_SIZE="${DISTRIBUTION_SAMPLE_SIZE:-512}"

cd "$SCLAMBDA_ROOT" || exit 2
if [[ -f /home2/saigum/envs/gts/bin/activate ]]; then
    # shellcheck disable=SC1091
    source /home2/saigum/envs/gts/bin/activate
fi

mkdir -p "$RUN_ROOT/slurm_logs" "$EVALUATION_ROOT"
exec >> "$RUN_ROOT/slurm_logs/inference-1gpu-${SLURM_JOB_ID:-local}.log" 2>&1

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export PYTHONUNBUFFERED=1
export WANDB_MODE=disabled
export WANDB_DISABLED=true
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-8}"
export NUMBA_CACHE_DIR="$RUN_ROOT/numba_cache"
export MPLCONFIGDIR="$RUN_ROOT/matplotlib"

if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "ERROR: Python executable is not executable: $PYTHON_BIN" >&2
    exit 2
fi

RC=0
"$PYTHON_BIN" "$SCLAMBDA_ROOT/scripts/orchestrate_sclambda_test_evaluation_lowmem.py" \
    --sclambda-root "$RUN_ROOT" \
    --output-root "$EVALUATION_ROOT" \
    --python-bin "$PYTHON_BIN" \
    --gpu-id "$GPU_ID" \
    --datasets adamson replogle_k562_essential replogle_rpe1_essential \
    --folds 0 1 2 3 4 \
    --prediction-batch-size "$PREDICTION_BATCH_SIZE" \
    --prediction-control-cells "$PREDICTION_CONTROL_CELLS" \
    --deg-control-cells "$DEG_CONTROL_CELLS" \
    --distribution-sample-size "$DISTRIBUTION_SAMPLE_SIZE" \
    || RC=$?

echo "scLAMBDA inference/evaluation finished with rc=${RC}"

# Optional aggregation into final_resultset.  Enable only when the existing
# final_resultset fold/summary CSVs are present:
#   COLLECT_RESULTS=1 sbatch scLAMBDA/job_launch/sclambda_inference_1gpu_8gb.sbatch
if [[ "${COLLECT_RESULTS:-0}" == "1" ]]; then
    if [[ -f /scratch/saigum/final_resultset/fold_metrics.csv && \
          -f /scratch/saigum/final_resultset/summary_metrics.csv ]]; then
        "$PYTHON_BIN" "$SCLAMBDA_ROOT/scripts/collect_sclambda_test_results.py" \
            --evaluation-root "$EVALUATION_ROOT" \
            --final-resultset /scratch/saigum/final_resultset \
            || RC=$?
    else
        echo "Skipping collection: final_resultset fold/summary CSVs are absent."
    fi
fi

exit "$RC"
