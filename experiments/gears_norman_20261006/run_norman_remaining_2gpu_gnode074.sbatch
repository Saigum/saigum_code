#!/bin/bash
# Continue only the Norman models that did not complete in the earlier run:
# GEARS, STATE, and PT-RAG. Completed scLAMBDA/TxPert/Entmax/OTGenePert runs
# are not launched or overwritten by this script.
#
# Two fold jobs run concurrently per stage, each pinned to one Slurm-allocated
# GPU. Submit with:
#   sbatch /scratch/saigum/run_norman_remaining_2gpu_gnode074.sbatch

#SBATCH --job-name=norman-rem-2gpu
#SBATCH --nodes=1
#SBATCH --nodelist=gnode074
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=26
#SBATCH --gres=gpu:2
#SBATCH --mem=75G
#SBATCH --time=3-00:00:00
#SBATCH --mail-user=sairam.babu@research.iiit.ac.in
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --output=/scratch/saigum/runs/slurm_logs/%x-%j.out
#SBATCH --error=/scratch/saigum/runs/slurm_logs/%x-%j.err

set -Eeuo pipefail

BUNDLE=/scratch/saigum
REPO_ROOT="$BUNDLE/source/DistributedscNOT"
PTRAG_ROOT="$BUNDLE/source/PT-RAG_ICLR"
PYTHON_BIN="${PYTHON_BIN:-/home2/saigum/envs/gts/bin/python}"
H5AD="$BUNDLE/inputs/norman_original.h5ad"
SPLIT_ROOT="$BUNDLE/inputs/split_root"
RUN_ROOT="${RUN_ROOT:-$BUNDLE/runs/norman_single_gene_20261005}"
FILTERED_H5AD="${FILTERED_H5AD:-$RUN_ROOT/norman_single_gene_only.h5ad}"
GEARS_RESOURCES="$BUNDLE/inputs/gears_data"
GEARS_DATA_ROOT="$RUN_ROOT/gears_data"
GENEPT_PATH="$BUNDLE/inputs/genept_gene_embeddings.pickle"
FOLDS=(0 1 2 3 4)

export PYTHONUNBUFFERED=1
export WANDB_MODE=disabled
export WANDB_DISABLED=true
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-6}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export NUMBA_CACHE_DIR="$RUN_ROOT/numba_cache"
export MPLCONFIGDIR="$RUN_ROOT/matplotlib"

mkdir -p "$RUN_ROOT/slurm_logs" "$RUN_ROOT/lanes" "$RUN_ROOT/gears/cache" \
    "$RUN_ROOT/state_ptrag/results"
exec >> "$RUN_ROOT/slurm_logs/remaining-${SLURM_JOB_ID:-local}.log" 2>&1
cd "$REPO_ROOT"

log() { echo "[$(date --iso-8601=seconds)] $*"; }

for path in \
    "$PYTHON_BIN" "$H5AD" "$SPLIT_ROOT/norman" \
    "$GENEPT_PATH" "$GEARS_RESOURCES/essential_all_data_pert_genes.pkl" \
    "$GEARS_RESOURCES/gene2go_all.pkl" "$GEARS_RESOURCES/go_essential_all" \
    "$REPO_ROOT/benchmark_runs/run_gears_fixed_split_benchmark.py" \
    "$PTRAG_ROOT/scripts/orchestrate_canonical_benchmark.py"; do
    if [[ ! -e "$path" ]]; then
        echo "ERROR: required path is missing: $path" >&2
        exit 2
    fi
done

# Slurm's CUDA_VISIBLE_DEVICES lists allocated physical device IDs. The model
# orchestrators pass these IDs into each worker, which then sees one GPU.
IFS=, read -r -a GPU_IDS <<< "${CUDA_VISIBLE_DEVICES:-}"
if (( ${#GPU_IDS[@]} < 2 )); then
    echo "ERROR: expected 2 allocated GPUs; CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES:-unset}'" >&2
    exit 2
fi
for gpu in "${GPU_IDS[@]:0:2}"; do
    if [[ ! "$gpu" =~ ^[0-9]+$ ]]; then
        echo "ERROR: expected numeric Slurm GPU IDs, got '$gpu'" >&2
        exit 2
    fi
done
GPU0="${GPU_IDS[0]}"
GPU1="${GPU_IDS[1]}"
log "starting on $(hostname); GPU IDs=$GPU0,$GPU1; max parallel jobs=2"
log "run root=$RUN_ROOT"

if [[ ! -f "$FILTERED_H5AD" ]]; then
    "$PYTHON_BIN" "$REPO_ROOT/benchmark_runs/materialize_norman_single_gene_h5ad.py" \
        --input "$H5AD" \
        --output "$FILTERED_H5AD"
fi

# Validate the corrected single-gene split before any model starts.
"$PYTHON_BIN" "$REPO_ROOT/benchmark_runs/validate_norman_single_gene_splits.py" \
    --h5ad "$H5AD" \
    --split-root "$SPLIT_ROOT" \
    --dataset norman \
    --folds "${FOLDS[@]}" \
    --audit-json "$RUN_ROOT/norman_single_gene_split_audit.json"

if [[ ! -f "$RUN_ROOT/state_ptrag/setup/manifest.json" ]]; then
    "$PYTHON_BIN" "$PTRAG_ROOT/scripts/setup_canonical_benchmark.py" \
        --canonical-splits "$SPLIT_ROOT" \
        --output-root "$RUN_ROOT/state_ptrag/setup" \
        --dataset-path "norman=$FILTERED_H5AD" \
        --datasets norman \
        --folds "${FOLDS[@]}"
fi

mkdir -p "$GEARS_DATA_ROOT/norman"
GEARS_H5AD="$GEARS_DATA_ROOT/norman/perturb_processed.h5ad"
if [[ ! -e "$GEARS_H5AD" ]]; then
    ln -s "$FILTERED_H5AD" "$GEARS_H5AD"
fi

# Fail early on the old GEARS HTML-download failure mode instead of spending
# GPU time. The current staged pickle assets are expected to deserialize.
"$PYTHON_BIN" - "$GEARS_RESOURCES" <<'PY'
import pickle
import sys
from pathlib import Path

root = Path(sys.argv[1])
for name in ("essential_all_data_pert_genes.pkl", "gene2go_all.pkl"):
    with (root / name).open("rb") as handle:
        value = pickle.load(handle)
    print(f"validated {name}: {type(value).__name__}, {len(value)} entries")
PY

FAILED=()

log "GEARS stage: up to two folds concurrently"
set +e
"$PYTHON_BIN" "$REPO_ROOT/benchmark_runs/run_gears_fixed_split_benchmark.py" \
    --datasets norman \
    --split-root "$SPLIT_ROOT" \
    --output-root "$RUN_ROOT/gears" \
    --data-root "$GEARS_DATA_ROOT" \
    --cache-root "$RUN_ROOT/gears/cache" \
    --gears-resource-dir "$GEARS_RESOURCES" \
    --python-exe "$PYTHON_BIN" \
    --gpu-ids "$GPU0" "$GPU1" \
    --max-parallel 2 \
    --n-folds 5
GEARS_RC=$?
set -e
if (( GEARS_RC == 0 )); then
    log "GEARS stage completed"
else
    log "GEARS stage failed (rc=$GEARS_RC); continuing with STATE/PT-RAG"
    FAILED+=(gears)
fi

log "STATE/PT-RAG stage: up to two fold/model jobs concurrently"
set +e
PYTHONPATH="$PTRAG_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" \
"$PYTHON_BIN" "$PTRAG_ROOT/scripts/orchestrate_canonical_benchmark.py" \
    --repo-root "$PTRAG_ROOT" \
    --manifest "$RUN_ROOT/state_ptrag/setup/manifest.json" \
    --output-root "$RUN_ROOT/state_ptrag/results" \
    --status-path "$RUN_ROOT/state_ptrag/results/status.json" \
    --python-bin "$PYTHON_BIN" \
    --gpu-ids "$GPU0" "$GPU1" \
    --max-parallel 2 \
    --models state ptrag \
    --datasets norman \
    --folds "${FOLDS[@]}" \
    --mode all \
    --resume \
    --in-memory-x \
    --genept-path "$GENEPT_PATH" \
    --max-steps "${STATE_MAX_STEPS:-10000}" \
    --val-freq "${STATE_VAL_FREQ:-1000}" \
    --ckpt-every-n-steps "${STATE_CKPT_EVERY:-1000}" \
    --batch-size "${STATE_BATCH_SIZE:-4}" \
    --num-workers "${STATE_NUM_WORKERS:-0}"
STATE_PTRAG_RC=$?
set -e
if (( STATE_PTRAG_RC == 0 )); then
    log "STATE/PT-RAG stage completed"
else
    log "STATE/PT-RAG stage failed (rc=$STATE_PTRAG_RC)"
    FAILED+=(state_ptrag)
fi

log "continuation finished; failed stages: ${FAILED[*]:-none}"
(( ${#FAILED[@]} == 0 ))
