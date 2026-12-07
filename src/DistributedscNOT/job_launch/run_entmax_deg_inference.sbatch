#!/bin/bash
#SBATCH --job-name=entmax-deg-infer
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=36
#SBATCH --gres=gpu:3
#SBATCH --mem=96G
#SBATCH --time=48:00:00
#SBATCH --output=/scratch/saigum/DistributedscNOT/entmax-deg-infer-%j.out
#SBATCH --error=/scratch/saigum/DistributedscNOT/entmax-deg-infer-%j.err

set -Eeuo pipefail

REPO_ROOT="${REPO_ROOT:-/scratch/saigum/DistributedscNOT}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$REPO_ROOT/benchmark_runs/entmax_deg_inference}"
NPROC_PER_NODE="${NPROC_PER_NODE:-3}"
PYTHON_BIN="${PYTHON_BIN:-/home2/saigum/envs/gts/bin/python}"

cd "$REPO_ROOT"
source ~/envs/gts/bin/activate

mkdir -p "$OUTPUT_ROOT/slurm_logs"
exec >> "$OUTPUT_ROOT/slurm_logs/slurm-${SLURM_JOB_ID:-local}.log" 2>&1

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONUNBUFFERED=1
export WANDB_MODE=disabled
export WANDB_DISABLED=true
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}"
export NUMBA_CACHE_DIR="$OUTPUT_ROOT/numba_cache"
export MPLCONFIGDIR="$OUTPUT_ROOT/matplotlib"

echo "[$(date --iso-8601=seconds)] Starting Entmax DE metric inference"
echo "Run root: $OUTPUT_ROOT"
echo "Python:   $PYTHON_BIN"

exec "$PYTHON_BIN" "$REPO_ROOT/benchmark_runs/orchestrate_entmax_deg_inference.py" \
  --output-root "$OUTPUT_ROOT" \
  --datasets adamson dixit norman replogle_k562_essential replogle_rpe1_essential \
  --variants \
    retrieval_composed_delta_entmax \
    retrieval_composed_delta_entmax_retrieval_pretrain \
    retrieval_only_entmax_retrieval_pretrain_deweighted \
    retrieval_composed_delta_entmax_retrieval_pretrain_deweighted \
  --folds 0 1 2 3 4 \
  --nproc-per-node "$NPROC_PER_NODE" \
  --prediction-batch-size "${PREDICTION_BATCH_SIZE:-512}" \
  --deg-top-k "${DEG_TOP_K:-20}" \
  --control-mode "${CONTROL_MODE:-matched_test}" \
  --precomputed-label-key "${PRECOMPUTED_LABEL_KEY:-top_non_dropout_de_20}" \
  --precomputed-rank-key "${PRECOMPUTED_RANK_KEY:-rank_genes_groups_cov_all}" \
  --seed "${SEED:-0}"
