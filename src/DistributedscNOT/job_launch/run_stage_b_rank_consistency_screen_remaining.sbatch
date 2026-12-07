#!/bin/bash
#SBATCH --job-name=stage-b-rc-screen
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --mem=30G
#SBATCH --partition=u22
#SBATCH --account=research
#SBATCH --nodelist=gnode092
#SBATCH --time=12:00:00
#SBATCH --mail-user=sairam.babu@research.iiit.ac.in
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --output=/scratch/saigum/DistributedscNOT/stage-b-rc-screen-%j.out
#SBATCH --error=/scratch/saigum/DistributedscNOT/stage-b-rc-screen-%j.err

# Resumable continuation of the Stage B rank-consistency pretrain-only-eval
# screen (coeff sweep {0.05,0.1,0.2,0.5}, num_pairs sweep {64,128,256}) for
# Adamson/K562/RPE1 fold 0. All 6 Adamson configs and K562's rc005/np128
# already completed via an earlier interactive run and are skipped here.
# This job runs only the remaining 10: K562 screen/rc02/rc05/np256, and all
# 6 RPE1 configs, strictly serially (see below).
#
# IMPORTANT: gnode092 has 3 GPUs; only index 0 (RTX 2080 Ti, sm_75) is
# compatible with the installed torch build (2.8.0+cu128, sm_70+ only) --
# indices 1 and 2 are GTX 1080 Tis (sm_61) and will hard-error if used. This
# job requests gnode092 specifically per the run request, but that node's
# only compatible GPU may already be held by another running job/session on
# the same account; the guard below fails fast (rather than hanging) if the
# GPU Slurm grants us is not usable.
#
# Serial execution (not orchestrator-driven concurrency) is deliberate: a
# single K562 pretrain-only job alone uses ~18.25GB host RSS, so even two
# concurrent K562/RPE1 jobs exceed a 20G cap; two were observed to be killed
# (SIGKILL/rc=137) under a 20G interactive-session cap. 30G here gives more
# headroom for one job at a time, not for concurrency.

set -Eeuo pipefail

REPO_ROOT="${REPO_ROOT:-/scratch/saigum/DistributedscNOT}"
SWEEP_ROOT="$REPO_ROOT/benchmark_runs/fivefold_retrieval_prior_ablations/stage_b_rank_consistency_screen_20260922"

cd "$REPO_ROOT"
source ~/envs/gts/bin/activate
PYTHON_BIN="${PYTHON_BIN:-/home2/saigum/envs/gts/bin/python}"

mkdir -p "$SWEEP_ROOT/run_logs"
exec >> "$SWEEP_ROOT/run_logs/slurm-${SLURM_JOB_ID:-local}.log" 2>&1

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONUNBUFFERED=1
export WANDB_MODE=disabled
export WANDB_DISABLED=true
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}"
export NUMBA_CACHE_DIR="$SWEEP_ROOT/numba_cache"
export MPLCONFIGDIR="$SWEEP_ROOT/matplotlib"

echo "[$(date --iso-8601=seconds)] Starting Stage B rank-consistency screen (remaining configs)"
echo "Repository: $REPO_ROOT"
echo "Sweep root: $SWEEP_ROOT"
echo "Python:     $PYTHON_BIN"
echo "CUDA_VISIBLE_DEVICES (as set by Slurm): ${CUDA_VISIBLE_DEVICES:-unset}"

# Fail fast, with a clear message, if Slurm granted us an incompatible GPU
# instead of hanging for hours and only failing inside the first job.
"$PYTHON_BIN" - <<'PYEOF'
import sys
import torch
if not torch.cuda.is_available():
    print("ERROR: no CUDA device visible to this job", file=sys.stderr)
    sys.exit(2)
major, minor = torch.cuda.get_device_capability(0)
name = torch.cuda.get_device_name(0)
print(f"Visible GPU 0: {name} (sm_{major}{minor})")
if (major, minor) < (7, 0):
    print(
        f"ERROR: allocated GPU '{name}' is sm_{major}{minor}, but this torch "
        "build only supports sm_70+. gnode092's only compatible GPU (index 0, "
        "RTX 2080 Ti) is likely held by another job on this account right now. "
        "Resubmit once it is free, or drop --nodelist to let Slurm pick a node "
        "with a free compatible GPU.",
        file=sys.stderr,
    )
    sys.exit(3)
PYEOF

PLOG="$SWEEP_ROOT/run_logs/_progress_sbatch.log"

run_one () {
  local ds="$1" m="$2"
  local out="$SWEEP_ROOT/runs/$ds/$m/fold_0/ot_gene_pert_metrics.json"
  if [[ -f "$out" ]]; then
    echo "=== $(date -Iseconds) SKIP  $ds $m (already has metrics.json) ===" >> "$PLOG"
    return
  fi
  local cfg="$SWEEP_ROOT/generated_configs/$ds/$m/fold_0.yaml"
  local log="$SWEEP_ROOT/run_logs/${ds}__${m}.log"
  echo "=== $(date -Iseconds) START $ds $m ===" >> "$PLOG"
  "$PYTHON_BIN" main.py --config_path "$cfg" > "$log" 2>&1
  rc=$?
  echo "=== $(date -Iseconds) DONE  $ds $m rc=$rc ===" >> "$PLOG"
  if (( rc != 0 )); then
    echo "ERROR: $ds/$m exited rc=$rc, see $log" >&2
  fi
}

alias_for () {
  if [[ "$1" == "screen" ]]; then
    echo "retrieval_composed_delta_entmax_stage_b_v2_screen"
  else
    echo "retrieval_composed_delta_entmax_stage_b_v2_${1}_screen"
  fi
}

for m in screen rc02 rc05 np256; do
  run_one replogle_k562_essential "$(alias_for "$m")"
done
for m in screen rc005 rc02 rc05 np128 np256; do
  run_one replogle_rpe1_essential "$(alias_for "$m")"
done

echo "ALL_SBATCH_DONE" >> "$PLOG"
echo "[$(date --iso-8601=seconds)] Stage B rank-consistency screen (remaining configs) finished"
echo "Results under: $SWEEP_ROOT/runs"
