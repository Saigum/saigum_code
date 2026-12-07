#!/bin/bash
#SBATCH --job-name=sclambda-matched-eval
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:2
#SBATCH --mem=30G
#SBATCH --partition=u22
#SBATCH --account=research
#SBATCH --nodelist=gnode072
#SBATCH --time=48:00:00
#SBATCH --output=/scratch/saigum/scLAMBDA/runs/fivefold_fixed_splits/sclambda_fixed_splits_20260907/slurm_logs/matched-inference-%j.out
#SBATCH --error=/scratch/saigum/scLAMBDA/runs/fivefold_fixed_splits/sclambda_fixed_splits_20260907/slurm_logs/matched-inference-%j.err

set -Eeuo pipefail

SCLAMBDA_ROOT="/scratch/saigum/scLAMBDA/runs/fivefold_fixed_splits/sclambda_fixed_splits_20260907"
REPO_ROOT="/scratch/saigum/scLAMBDA"
EVALUATION_ROOT="${EVALUATION_ROOT:-$SCLAMBDA_ROOT/evaluation_matched_dist_20260923}"
DRY_RUN="${DRY_RUN:-0}"
DATASETS=(adamson replogle_rpe1_essential replogle_k562_essential)
FOLDS=(0 1 2 3 4)

cd "$REPO_ROOT"
source ~/envs/gts/bin/activate
PYTHON_BIN="${PYTHON_BIN:-$HOME/envs/gts/bin/python}"
if [[ "$DRY_RUN" != "1" ]]; then
    mkdir -p "$EVALUATION_ROOT/logs" "$EVALUATION_ROOT/matplotlib" "$EVALUATION_ROOT/numba_cache"
    exec >> "$EVALUATION_ROOT/slurm-${SLURM_JOB_ID:-local}.log" 2>&1
fi

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4
export MPLCONFIGDIR="$EVALUATION_ROOT/matplotlib"
export NUMBA_CACHE_DIR="$EVALUATION_ROOT/numba_cache"

GPU_IDS=()
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    IFS=',' read -r -a GPU_IDS <<< "$CUDA_VISIBLE_DEVICES"
fi
if [[ "$DRY_RUN" == "1" && ${#GPU_IDS[@]} -eq 0 ]]; then
    GPU_IDS=(0 1)
elif [[ "$DRY_RUN" != "1" && ${#GPU_IDS[@]} -ne 2 ]]; then
    echo "ERROR: expected two Slurm-visible GPUs, got '${CUDA_VISIBLE_DEVICES:-unset}'" >&2
    exit 2
fi

if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "ERROR: Python executable is not executable: $PYTHON_BIN" >&2
    exit 2
fi

echo "[$(date --iso-8601=seconds)] Starting matched-cell scLAMBDA evaluation"
echo "Run root:       $SCLAMBDA_ROOT"
echo "Evaluation:     $EVALUATION_ROOT"
echo "Allocated GPUs: ${CUDA_VISIBLE_DEVICES:-unknown}"
echo "Norman run tree and training statuses will not be modified by this job."

# Fail early if any requested checkpoint or its recorded training status is absent.
for dataset in "${DATASETS[@]}"; do
    for fold in "${FOLDS[@]}"; do
        fold_root="$SCLAMBDA_ROOT/runs/$dataset/fold_$fold"
        [[ -s "$fold_root/model/ckpt.pth" ]] || { echo "Missing checkpoint: $fold_root/model/ckpt.pth" >&2; exit 3; }
        [[ -s "$fold_root/run_metadata.json" ]] || { echo "Missing metadata: $fold_root/run_metadata.json" >&2; exit 3; }
        "$PYTHON_BIN" - "$fold_root/train_inference_status.json" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
if not p.exists():
    raise SystemExit(f"Missing training status: {p}")
status = json.loads(p.read_text())
training = status.get("training", {}).get("status")
if training not in {"completed", "already_completed"}:
    raise SystemExit(f"Refusing inference: {p} records training status {training!r}")
PY
    done
done

if [[ "$DRY_RUN" == "1" ]]; then
    echo "DRY RUN: validated all 15 checkpoints, metadata files, and completed-training statuses."
    task_index=0
    for dataset in "${DATASETS[@]}"; do
        for fold in "${FOLDS[@]}"; do
            gpu="${GPU_IDS[$((task_index % 2))]}"
            echo "Would run: dataset=$dataset fold=$fold allocated_gpu=$gpu distribution_sample_size=256 pvalue_reference_size=2048 output_root=$EVALUATION_ROOT"
            task_index=$((task_index + 1))
        done
    done
    echo "Would collect fold and mean/std summaries under $EVALUATION_ROOT (without writing final_resultset)."
    exit 0
fi

run_fold() {
    local dataset="$1" fold="$2" gpu="$3"
    local logfile="$EVALUATION_ROOT/logs/${dataset}_fold_${fold}.log"
    echo "[$(date --iso-8601=seconds)] Begin $dataset fold $fold on allocated GPU $gpu"
    "$PYTHON_BIN" "$REPO_ROOT/scripts/evaluate_sclambda_fixed_split_test_lowmem.py" \
        --sclambda-root "$SCLAMBDA_ROOT" \
        --dataset "$dataset" \
        --fold "$fold" \
        --output-root "$EVALUATION_ROOT" \
        --gpu-id "$gpu" \
        --prediction-batch-size 64 \
        --prediction-control-cells 0 \
        --deg-control-cells 1024 \
        --distribution-sample-size 256 \
        --pvalue-reference-size 2048 \
        >"$logfile" 2>&1
    echo "[$(date --iso-8601=seconds)] Finished $dataset fold $fold"
}

task_failed=0
total_tasks=$((${#DATASETS[@]} * ${#FOLDS[@]}))
task_index=0
while (( task_index < total_tasks )); do
    dataset0="${DATASETS[$((task_index / ${#FOLDS[@]}))]}"
    fold0="${FOLDS[$((task_index % ${#FOLDS[@]}))]}"
    run_fold "$dataset0" "$fold0" "${GPU_IDS[0]}" &
    pid0=$!

    has_second=0
    if (( task_index + 1 < total_tasks )); then
        next_index=$((task_index + 1))
        dataset1="${DATASETS[$((next_index / ${#FOLDS[@]}))]}"
        fold1="${FOLDS[$((next_index % ${#FOLDS[@]}))]}"
        run_fold "$dataset1" "$fold1" "${GPU_IDS[1]}" &
        pid1=$!
        has_second=1
    fi

    if wait "$pid0"; then :; else task_failed=1; fi
    if (( has_second )); then
        if wait "$pid1"; then :; else task_failed=1; fi
    fi
    task_index=$((task_index + 2))
done

collect_status=0
"$PYTHON_BIN" "$REPO_ROOT/scripts/collect_sclambda_matched_metrics.py" \
    --evaluation-root "$EVALUATION_ROOT" \
    --datasets "${DATASETS[@]}" \
    --folds "${FOLDS[@]}" || collect_status=$?

echo "[$(date --iso-8601=seconds)] Finished inference and metric collection; task_failed=$task_failed collect_status=$collect_status"
if (( task_failed != 0 || collect_status != 0 )); then
    exit 1
fi
