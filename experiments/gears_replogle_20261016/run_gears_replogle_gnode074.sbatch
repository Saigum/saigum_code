#!/bin/bash
# GEARS on Replogle K562 / RPE1 Essential on gnode074 (new column; the
# 2026-10-07 attempt, job 10447, died downloading gene2go from Dataverse).
#
# Nothing is downloaded: the GO priors come from /scratch/saigum/inputs/gears_data
# (linked into data/ by the runner) and the h5ads are the canonical local
# Replogle files (GEARS processed format, linked as data/<ds>/perturb_processed.h5ad).
# DE metadata is not recomputed (--skip-de-recompute), so DE/DEG truth is the
# same rank_genes_groups_cov_all / top_non_dropout_de_20 as the other columns.
# Code is read-only from /scratch/saigum/source/DistributedscNOT (runner + its
# GEARS fork with the per-training-set co-expression and ctrl-not-scored fixes).
#
#   STAGE=prep   array 0-1 (dataset). Builds data/<ds>/data_pyg/cell_graphs.pkl
#                once, so parallel folds don't race on it. No GPU needed.
#   STAGE=train  array 0-9: dataset = (k562, rpe1)[i/5], fold = i%5. Runner worker
#                mode (default hyperparameters, as for Norman): writes
#                runs/<ds>/gears/fold_k/{model/,summary.json}, then scores.
#   STAGE=score  array 0-9: scripts/score_gears_fold.py only (TxPert-convention
#                metrics + mean-based DEG) -> runs/<ds>/gears/fold_k/metrics.json.
#
# Submit:
#   prep=$(sbatch --parsable -J gears-prep --array=0-1 --gres=none --export=ALL,STAGE=prep run_gears_replogle_gnode074.sbatch)
#   sbatch -J gears-replogle --array=0-9 --dependency=afterok:$prep --export=ALL,STAGE=train run_gears_replogle_gnode074.sbatch

#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
# /scratch is node-local; the copy lives on gnode074.
#SBATCH --nodelist=gnode074
#SBATCH --mem=44G
#SBATCH --time=2-00:00:00
#SBATCH --mail-user=sairam.babu@research.iiit.ac.in
#SBATCH --mail-type=END,FAIL
#SBATCH --output=/scratch/saigum_2/runs/slurm_logs/%x-%A_%a.out

set -Eeuo pipefail

RUN_ROOT=/scratch/saigum_2/runs/gears_replogle_20261016
SRC=/scratch/saigum/source/DistributedscNOT
RUNNER="$SRC/benchmark_runs/run_gears_fixed_split_benchmark.py"
RESOURCES=/scratch/saigum/inputs/gears_data
SPLIT_ROOT=/scratch/finish/1_ptrag_replogle_de/splits
H5AD_ROOT=/scratch/finish/1_ptrag_replogle_de/data
PYTHON_BIN="${PYTHON_BIN:-/home2/saigum/envs/gts/bin/python}"
STAGE="${STAGE:?set STAGE=prep|train|score}"
DATASETS=(replogle_k562_essential replogle_rpe1_essential)
TASK_ID="${SLURM_ARRAY_TASK_ID:-${TASK_ID:-0}}"

export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1   # keep __pycache__ out of /scratch/saigum
export WANDB_MODE=disabled
export WANDB_DISABLED=true
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export NUMBA_CACHE_DIR="$RUN_ROOT/cache/numba"
export MPLCONFIGDIR="$RUN_ROOT/cache/matplotlib"
export PYTHONPATH="$SRC/benchmark_runs:$SRC"
mkdir -p "$NUMBA_CACHE_DIR" "$MPLCONFIGDIR"
cd "$RUN_ROOT"

log() { echo "[$(date --iso-8601=seconds)] $*"; }

if [[ "$STAGE" == prep ]]; then
    (( TASK_ID >= 0 && TASK_ID <= 1 )) || { echo "ERROR: prep array index must be 0-1" >&2; exit 2; }
    DATASET="${DATASETS[$TASK_ID]}"
    log "prep $DATASET on $(hostname)"
    "$PYTHON_BIN" - "$RUN_ROOT/data" "$DATASET" "$RESOURCES" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, "/scratch/saigum/source/DistributedscNOT/benchmark_runs")
import run_gears_fixed_split_benchmark as G
from gears import PertData
root, ds, res = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
G.stage_gears_resources(root, res)
pd_ = PertData(str(root))
pd_.load(data_path=str(root / ds))
cg = root / ds / "data_pyg" / "cell_graphs.pkl"
assert cg.is_file(), cg
print(f"{ds}: {pd_.adata.n_obs} cells x {pd_.adata.n_vars} genes after GO filter; "
      f"{pd_.adata.obs.condition.nunique()} conditions; {cg} {cg.stat().st_size/1e9:.2f} GB")
PY
    log "prep $DATASET done"
    exit 0
fi

(( TASK_ID >= 0 && TASK_ID <= 9 )) || { echo "ERROR: array index must be 0-9" >&2; exit 2; }
DATASET="${DATASETS[$(( TASK_ID / 5 ))]}"
FOLD=$(( TASK_ID % 5 ))
SPLIT_JSON="$SPLIT_ROOT/$DATASET/fold_$FOLD.json"
RUN_DIR="$RUN_ROOT/runs/$DATASET/gears/fold_$FOLD"
SPLIT_PKL="$RUN_ROOT/splits/$DATASET/fold_$FOLD.pkl"
test -s "$RUN_ROOT/data/$DATASET/data_pyg/cell_graphs.pkl" || { echo "ERROR: run STAGE=prep first" >&2; exit 2; }
log "stage=$STAGE dataset=$DATASET fold=$FOLD host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-unset}"

if [[ "$STAGE" == train ]]; then
    if [[ -s "$RUN_DIR/summary.json" ]]; then
        log "skip training: $RUN_DIR/summary.json exists"
    else
        "$PYTHON_BIN" - "$SPLIT_JSON" "$SPLIT_PKL" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, "/scratch/saigum/source/DistributedscNOT/benchmark_runs")
import run_gears_fixed_split_benchmark as G
G.build_custom_split_pickle(Path(sys.argv[1]), Path(sys.argv[2]))
PY
        "$PYTHON_BIN" -u "$RUN_ROOT/scripts/train_gears_fold.py" \
            --worker-dataset "$DATASET" \
            --worker-fold "$FOLD" \
            --worker-split-pickle "$SPLIT_PKL" \
            --worker-output-dir "$RUN_DIR" \
            --output-root "$RUN_ROOT" \
            --data-root "$RUN_ROOT/data" \
            --gears-resource-dir "$RESOURCES" \
            --cache-root "$RUN_ROOT/cache/$DATASET/fold_$FOLD" \
            --device cuda \
            --skip-de-recompute
        test -s "$RUN_DIR/summary.json"
        log "training done"
    fi
elif [[ "$STAGE" != score ]]; then
    echo "ERROR: STAGE must be prep, train or score" >&2; exit 2
fi

"$PYTHON_BIN" -u "$RUN_ROOT/scripts/score_gears_fold.py" \
    --dataset "$DATASET" --fold "$FOLD" --run-root "$RUN_ROOT" \
    --split-json "$SPLIT_JSON" --h5ad "$H5AD_ROOT/$DATASET/perturb_processed_embeddings.h5ad"
test -s "$RUN_DIR/metrics.json"
log "task=$TASK_ID finished"
