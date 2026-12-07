#!/bin/bash
# Held-out test evaluation of the new-split Norman scLAMBDA checkpoints on
# gnode074 (the 2026-10-06 Norman job seeded them but never ran this stage).
# No training. Checkpoints: /scratch/saigum/runs/norman_single_gene_20261005/
# sclambda/runs/norman/fold_k/model/ckpt.pth (byte-identical to
# prior_run_artifacts; splits identical to the canonical 21-condition new split),
# linked into $RUN_ROOT/runs/norman/fold_k with run_metadata.json paths rewritten.
#
# Protocol: scLAMBDA's evaluator via scripts/eval_sclambda_norman.py (GENE+ctrl
# DE key wins, rule 5); predictions from all control cells; DEG against the mean
# of all control cells (--deg-control-cells 0); distribution metrics on all test
# cells with equal predicted/true counts (--distribution-sample-size 0);
# p-values off.
#
# Submit: sbatch -J sclambda-norman run_sclambda_norman_eval_gnode074.sbatch

#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
# /scratch is node-local; the inputs live on gnode074.
#SBATCH --nodelist=gnode074
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --mail-user=sairam.babu@research.iiit.ac.in
#SBATCH --mail-type=END,FAIL
#SBATCH --output=/scratch/saigum_2/runs/slurm_logs/%x-%j.out

set -Eeuo pipefail

RUN_ROOT=/scratch/saigum_2/runs/sclambda_norman_newsplit_20261019
PYTHON_BIN="${PYTHON_BIN:-/home2/saigum/envs/gts/bin/python}"
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1   # keep __pycache__ out of /scratch/saigum
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export MPLCONFIGDIR="$RUN_ROOT/cache/matplotlib"
export NUMBA_CACHE_DIR="$RUN_ROOT/cache/numba"
mkdir -p "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR"

for FOLD in ${FOLDS:-0 1 2 3 4}; do
    out="$RUN_ROOT/runs/norman/fold_$FOLD/sclambda_test_metrics.json"
    if [[ -s "$out" ]]; then echo "skip fold $FOLD: $out exists"; continue; fi
    echo "[$(date --iso-8601=seconds)] fold $FOLD on $(hostname) gpu=${CUDA_VISIBLE_DEVICES:-unset}"
    "$PYTHON_BIN" -u "$RUN_ROOT/scripts/eval_sclambda_norman.py" \
        --sclambda-root "$RUN_ROOT" \
        --dataset norman \
        --fold "$FOLD" \
        --output-root "$RUN_ROOT" \
        --distributedscnot-root /scratch/saigum/source/DistributedscNOT \
        --prediction-control-cells 0 \
        --deg-control-cells 0 \
        --distribution-sample-size 0 \
        --pvalue-reference-size 0
    test -s "$out"
done
echo "[$(date --iso-8601=seconds)] finished"
