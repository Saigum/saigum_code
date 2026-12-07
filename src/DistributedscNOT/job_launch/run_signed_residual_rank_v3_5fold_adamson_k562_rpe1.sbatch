#!/bin/bash
#SBATCH --job-name=s3-rank-5fold
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --gres=gpu:2
#SBATCH --mem=60G
#SBATCH --partition=u22
#SBATCH --account=research
#SBATCH --nodelist=gnode066
#SBATCH --time=96:00:00
#SBATCH --mail-user=sairam.babu@research.iiit.ac.in
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --output=/scratch/saigum/DistributedscNOT/s3-rank-5fold-%j.out
#SBATCH --error=/scratch/saigum/DistributedscNOT/s3-rank-5fold-%j.err

# Full training + test-set inference, all 5 folds, for Adamson / Replogle
# K562 / Replogle RPE1, for the S3 signed-residual rank-consistency family
# (root-cause fix for S1/S2's negative-branch rank-1 support collapse,
# agent a98c7a7c128e7e440, 2026-09-25 -- see
# run_fivefold_retrieval_prior_ablations.py's S3 MODEL_OVERRIDES block for
# the full design rationale). Three model aliases, 3 datasets x 5 folds each
# = 45 runs total:
#   - retrieval_composed_delta_entmax_signed_residual_rank_v3 (main: dense
#     negative-branch alpha~1.0001, temperature=1.0, negative rank-
#     consistency pretraining on, demoted oracle CE/Huber guardrails at 0.1x
#     S2's coefficients, small entropy regularizer)
#   - retrieval_composed_delta_entmax_signed_residual_rank_v3_alpha12
#     (ablation A: negative alpha=1.2 instead of ~1.0 -- tests how much the
#     aggressiveness of the alpha reduction matters)
#   - retrieval_composed_delta_entmax_signed_residual_rank_v3_noguard
#     (ablation B: oracle CE/Huber guardrails = 0, pure ranking-loss-driven
#     negative branch)
# Norman intentionally excluded, matching the earlier Stage B rc02 5-fold
# run's scope decision (canonical-duplicate contamination, see
# TXPERTAGENTSCOMPARISON.md).
#
# Checkpoint dependency: each S3 config's ot_gene_pert_init_checkpoint_path
# is generated to point directly at the C0 checkpoint already trained for
# the S1/S2 sweep (benchmark_runs/signed_retrieval_v2/signed_retrieval_v2_all_folds/
# runs/<dataset>/retrieval_composed_delta_entmax_retrieval_pretrain_deweighted_v2/
# fold_<n>/ot_gene_pert_model.pth) -- read-only reuse, C0 is not retrained
# under this run's fresh root. Verified present for all 3 datasets x 5 folds
# before this job was submitted.
#
# Split concurrency, same reasoning as the earlier Stage B rc02 5-fold run: a
# single K562/RPE1 full-training process alone was measured to need well
# over 18-30GB host RSS, so two concurrent Replogle processes would almost
# certainly exceed --mem=30G and get SIGKILLed (rc=137). Adamson's much
# smaller bank has no such issue. So this runs as two sequential orchestrator
# calls into the same run root: Adamson first at --max-concurrent 2 (both
# GPUs, all 3 models x 5 folds = 15 runs), then Replogle K562/RPE1 at
# --max-concurrent 1 (one GPU at a time, serial, safe -- 2 datasets x 3
# models x 5 folds = 30 runs).
#
# Node pin: --nodelist=gnode066 was chosen at submission time because it is
# entirely idle and tagged uniformly "2080ti,phase3" (sm_75, compatible with
# this torch build, 2.8.0+cu128, which needs sm_70+) -- unlike gnode092
# (this account's earlier pin target), which was found DOWN+DRAIN+
# NOT_RESPONDING (root drained it for "slurm26-test") at submission time, and
# unlike gnode071 (this interactive session's own node), which is a mixed
# 2080Ti node already holding 2 of its 4 GPUs for this session. The guard
# below still fails fast (rather than hanging) if the allocated GPUs turn
# out incompatible regardless.
#
# Account-quota note (checked at submission time): the `medium` QOS caps
# this account at cpu=40, gres/gpu=4, mem=125000M totalled across ALL
# running jobs. Two other jobs were already using cpu=36, gres/gpu=3,
# mem=52G at submission time (this interactive session + `norman-sg-all`),
# leaving only 1 GPU free -- this job (2 GPUs) will sit PENDING until enough
# frees up. This is expected queuing, not a failure.

set -Eeuo pipefail

REPO_ROOT="${REPO_ROOT:-/scratch/saigum/DistributedscNOT}"
RUN_ROOT="${RUN_ROOT:-$REPO_ROOT/benchmark_runs/fivefold_retrieval_prior_ablations/signed_residual_rank_v3_20260925}"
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

echo "[$(date --iso-8601=seconds)] Starting S3 signed-residual rank-consistency 5-fold training+inference: Adamson/K562/RPE1"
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

S3_MODELS=(
  retrieval_composed_delta_entmax_signed_residual_rank_v3
  retrieval_composed_delta_entmax_signed_residual_rank_v3_alpha12
  retrieval_composed_delta_entmax_signed_residual_rank_v3_noguard
)

ADAMSON_RC=0
echo "[$(date --iso-8601=seconds)] Phase 1: Adamson, max-concurrent=2 (both GPUs), 3 models x 5 folds"
"$PYTHON_BIN" "$REPO_ROOT/benchmark_runs/orchestrate_soft_retrieval_five_datasets.py" \
  --run-name "$RUN_NAME" \
  --python-exe "$PYTHON_BIN" \
  --datasets adamson \
  --models "${S3_MODELS[@]}" \
  --folds 0 1 2 3 4 \
  --gpu-ids 0 1 \
  --max-concurrent 2 \
  --split-root "$REPO_ROOT/benchmark_runs/retrieval_otgenepert_task_benchmark/splits" \
  --output-root "$OUTPUT_ROOT" \
  --per-task-timeout-hours 12 || ADAMSON_RC=$?

REPLOGLE_RC=0
echo "[$(date --iso-8601=seconds)] Phase 2: Replogle K562/RPE1, max-concurrent=1 (serial), 3 models x 5 folds x 2 datasets"
"$PYTHON_BIN" "$REPO_ROOT/benchmark_runs/orchestrate_soft_retrieval_five_datasets.py" \
  --run-name "$RUN_NAME" \
  --python-exe "$PYTHON_BIN" \
  --datasets replogle_k562_essential replogle_rpe1_essential \
  --models "${S3_MODELS[@]}" \
  --folds 0 1 2 3 4 \
  --gpu-ids 0 1 \
  --max-concurrent 1 \
  --split-root "$REPO_ROOT/benchmark_runs/retrieval_otgenepert_task_benchmark/splits" \
  --output-root "$OUTPUT_ROOT" \
  --per-task-timeout-hours 12 || REPLOGLE_RC=$?

echo "[$(date --iso-8601=seconds)] S3 signed-residual rank-consistency 5-fold Adamson/K562/RPE1 run finished"
echo "Adamson phase rc=$ADAMSON_RC, Replogle phase rc=$REPLOGLE_RC"
if (( ADAMSON_RC != 0 || REPLOGLE_RC != 0 )); then
  echo "One or more tasks failed; inspect $RUN_ROOT/orchestrator/task_status.csv" >&2
  exit 1
fi

echo "Results under: $RUN_ROOT"
