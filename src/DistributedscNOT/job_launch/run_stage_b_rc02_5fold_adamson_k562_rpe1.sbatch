#!/bin/bash
#SBATCH --job-name=stage-b-rc02-5fold
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:2
#SBATCH --mem=30G
#SBATCH --partition=u22
#SBATCH --account=research
#SBATCH --time=48:00:00
#SBATCH --mail-user=sairam.babu@research.iiit.ac.in
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --output=/scratch/saigum/DistributedscNOT/stage-b-rc02-5fold-%j.out
#SBATCH --error=/scratch/saigum/DistributedscNOT/stage-b-rc02-5fold-%j.err

# Full training + test-set inference, all 5 folds, for Adamson / Replogle
# K562 / Replogle RPE1 with Stage B's winning rank-consistency coefficient
# (coeff=0.2, num_pairs left at the default 64). Model alias:
# retrieval_composed_delta_entmax_stage_b_v2_rc02
# (run_fivefold_retrieval_prior_ablations.py:384-398). Norman intentionally
# excluded from this expansion (still covered separately at fold 0 only, see
# job 2712810 / run_stage_b_rc02_four_datasets.sbatch).
#
# Split concurrency, deliberately: a single K562 pretrain-only-phase job
# alone was measured at ~18.25GB RSS earlier this session
# (benchmark_runs/fivefold_retrieval_prior_ablations/
# stage_b_rank_consistency_screen_20260922); full training (final-training
# loop + residual refiner + additional losses) needs at least as much per
# process, likely more, so two concurrent Replogle processes would almost
# certainly exceed --mem=30G and get SIGKILLed (rc=137), exactly as observed
# earlier under a 20G cap. Adamson's much smaller bank has no such issue.
# So this runs as two sequential orchestrator calls into the same run root:
# Adamson first at --max-concurrent 2 (both GPUs, fast), then Replogle
# K562/RPE1 at --max-concurrent 1 (one GPU at a time, serial, safe).
#
# No --nodelist pin: only 1 of gnode092's 3 GPUs (index 0, RTX 2080 Ti,
# sm_75) is compatible with the installed torch build (2.8.0+cu128, sm_70+
# only); the guard below fails within seconds if either allocated GPU is
# incompatible, rather than after the full per-task timeout.

set -Eeuo pipefail

REPO_ROOT="${REPO_ROOT:-/scratch/saigum/DistributedscNOT}"
RUN_ROOT="${RUN_ROOT:-$REPO_ROOT/benchmark_runs/fivefold_retrieval_prior_ablations/stage_b_rc02_5fold_adamson_k562_rpe1_20260923}"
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
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-6}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-6}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-6}"
export NUMBA_CACHE_DIR="$RUN_ROOT/numba_cache"
export MPLCONFIGDIR="$RUN_ROOT/matplotlib"

echo "[$(date --iso-8601=seconds)] Starting Stage B (coeff=0.2) 5-fold training+inference: Adamson/K562/RPE1"
echo "Run root: $RUN_ROOT"
echo "Python:   $PYTHON_BIN"
echo "CUDA_VISIBLE_DEVICES (as set by Slurm): ${CUDA_VISIBLE_DEVICES:-unset}"

"$PYTHON_BIN" - <<'PYEOF'
import sys
import torch
n = torch.cuda.device_count()
print(f"Visible GPU count: {n}")
if n < 2:
    print(f"ERROR: expected 2 visible GPUs, got {n}", file=sys.stderr)
    sys.exit(2)
bad = []
for i in range(n):
    major, minor = torch.cuda.get_device_capability(i)
    name = torch.cuda.get_device_name(i)
    print(f"  GPU {i}: {name} (sm_{major}{minor})")
    if (major, minor) < (7, 0):
        bad.append((i, name, major, minor))
if bad:
    for i, name, major, minor in bad:
        print(
            f"ERROR: GPU {i} ('{name}', sm_{major}{minor}) is incompatible -- "
            "this torch build (2.8.0+cu128) only supports sm_70+.",
            file=sys.stderr,
        )
    sys.exit(3)
PYEOF

ADAMSON_RC=0
echo "[$(date --iso-8601=seconds)] Phase 1: Adamson, max-concurrent=2 (both GPUs)"
"$PYTHON_BIN" "$REPO_ROOT/benchmark_runs/orchestrate_soft_retrieval_five_datasets.py" \
  --run-name "$RUN_NAME" \
  --python-exe "$PYTHON_BIN" \
  --datasets adamson \
  --models retrieval_composed_delta_entmax_stage_b_v2_rc02 \
  --folds 0 1 2 3 4 \
  --gpu-ids 0 1 \
  --max-concurrent 2 \
  --split-root "$REPO_ROOT/benchmark_runs/retrieval_otgenepert_task_benchmark/splits" \
  --output-root "$OUTPUT_ROOT" \
  --per-task-timeout-hours 12 || ADAMSON_RC=$?

REPLOGLE_RC=0
echo "[$(date --iso-8601=seconds)] Phase 2: Replogle K562/RPE1, max-concurrent=1 (serial, one GPU at a time)"
"$PYTHON_BIN" "$REPO_ROOT/benchmark_runs/orchestrate_soft_retrieval_five_datasets.py" \
  --run-name "$RUN_NAME" \
  --python-exe "$PYTHON_BIN" \
  --datasets replogle_k562_essential replogle_rpe1_essential \
  --models retrieval_composed_delta_entmax_stage_b_v2_rc02 \
  --folds 0 1 2 3 4 \
  --gpu-ids 0 1 \
  --max-concurrent 1 \
  --split-root "$REPO_ROOT/benchmark_runs/retrieval_otgenepert_task_benchmark/splits" \
  --output-root "$OUTPUT_ROOT" \
  --per-task-timeout-hours 12 || REPLOGLE_RC=$?

echo "[$(date --iso-8601=seconds)] Stage B (coeff=0.2) 5-fold Adamson/K562/RPE1 run finished"
echo "Adamson phase rc=$ADAMSON_RC, Replogle phase rc=$REPLOGLE_RC"
if (( ADAMSON_RC != 0 || REPLOGLE_RC != 0 )); then
  echo "One or more tasks failed; inspect $RUN_ROOT/orchestrator/task_status.csv" >&2
  exit 1
fi

echo "Results under: $RUN_ROOT"
