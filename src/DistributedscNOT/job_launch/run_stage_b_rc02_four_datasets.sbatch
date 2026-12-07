#!/bin/bash
#SBATCH --job-name=stage-b-rc02-4ds
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --gres=gpu:2
#SBATCH --mem=80G
#SBATCH --partition=u22
#SBATCH --account=research
#SBATCH --time=72:00:00
#SBATCH --mail-user=sairam.babu@research.iiit.ac.in
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --output=/scratch/saigum/DistributedscNOT/stage-b-rc02-4ds-%j.out
#SBATCH --error=/scratch/saigum/DistributedscNOT/stage-b-rc02-4ds-%j.err

# Full training + test-set inference (fold 0) of Stage B with the winning
# rank-consistency coefficient from the 20260922 sweep (coeff=0.2, num_pairs
# left at the default 64 -- the num_pairs sweep showed no consistent benefit
# anywhere, see benchmark_runs/fivefold_retrieval_prior_ablations/
# stage_b_rank_consistency_screen_20260922). Model alias:
# retrieval_composed_delta_entmax_stage_b_v2_rc02 (defined in
# run_fivefold_retrieval_prior_ablations.py:384-398) across Adamson, Norman,
# Replogle K562, Replogle RPE1.
#
# Norman caveat: TXPERTAGENTSCOMPARISON.md documents ~45-52% canonical-
# duplicate contamination between Norman's held-out test/val conditions and
# its training split (compute_canonical_train_overlap); Adamson and both
# Replogle datasets show no such overlap. This run still trains/evaluates
# Norman as requested, but any "unseen-perturbation" performance claim on it
# specifically should be treated as unverified until that split issue is
# fixed -- this caveat applies equally to any other model evaluated on the
# current Norman split, not something specific to Stage B.
#
# No --nodelist pin: only 1 of gnode092's 3 GPUs (index 0, RTX 2080 Ti,
# sm_75) is compatible with the installed torch build (2.8.0+cu128, sm_70+
# only); the other two are GTX 1080 Tis (sm_61). Since this job doesn't
# target that node specifically, Slurm may allocate any node/GPU pair; the
# guard below fails within seconds (not after the full per-task timeout) if
# either allocated GPU turns out incompatible.
#
# Account-quota note (checked at submission time): the `medium` QOS caps this
# account at cpu=40, gres/gpu=4, mem=125000M totalled across ALL running
# jobs. Two other jobs were already using cpu=36, gres/gpu=4, mem=92G at
# submission time (an unrelated interactive session + `norman-sg-all`), so
# this job may sit PENDING for a while until enough of that frees up -- this
# is expected queuing, not a failure.

set -Eeuo pipefail

REPO_ROOT="${REPO_ROOT:-/scratch/saigum/DistributedscNOT}"
RUN_ROOT="${RUN_ROOT:-$REPO_ROOT/benchmark_runs/fivefold_retrieval_prior_ablations/stage_b_rc02_four_datasets_20260923}"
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

echo "[$(date --iso-8601=seconds)] Starting Stage B (coeff=0.2) full training+inference, 4 datasets"
echo "Run root: $RUN_ROOT"
echo "Python:   $PYTHON_BIN"
echo "CUDA_VISIBLE_DEVICES (as set by Slurm): ${CUDA_VISIBLE_DEVICES:-unset}"

# Fail fast if either allocated GPU is incompatible, rather than discovering
# it deep into a 12-hour per-task timeout window.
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

ORCHESTRATOR_RC=0
"$PYTHON_BIN" "$REPO_ROOT/benchmark_runs/orchestrate_soft_retrieval_five_datasets.py" \
  --run-name "$RUN_NAME" \
  --python-exe "$PYTHON_BIN" \
  --datasets adamson norman replogle_k562_essential replogle_rpe1_essential \
  --models retrieval_composed_delta_entmax_stage_b_v2_rc02 \
  --folds 0 \
  --gpu-ids 0 1 \
  --max-concurrent 2 \
  --split-root "$REPO_ROOT/benchmark_runs/retrieval_otgenepert_task_benchmark/splits" \
  --output-root "$OUTPUT_ROOT" \
  --per-task-timeout-hours 12 || ORCHESTRATOR_RC=$?

echo "[$(date --iso-8601=seconds)] Stage B (coeff=0.2) 4-dataset run finished"
if (( ORCHESTRATOR_RC != 0 )); then
  echo "One or more tasks failed; inspect $RUN_ROOT/orchestrator/task_status.csv" >&2
  exit "$ORCHESTRATOR_RC"
fi

echo "Results under: $RUN_ROOT"
