#!/bin/bash
# Train the requested model families on the corrected Norman five-fold split.
# This file is intentionally a launcher only; submit it explicitly with sbatch.
# It requests one GPU so it is compatible with the currently available GPU 1;
# Slurm exposes the allocated physical device as local CUDA device 0 inside
# the job.  PT-RAG/STATE are kept serial because they are memory-heavy.
#
# Required for the PT-RAG stage:
#   GENEPT_PATH=/path/to/GenePT_gene_embedding_ada_text.pickle
#
# Optional stage switches (all default to 1): RUN_SCLAMBDA, RUN_TXPERT,
# RUN_ENTMAX, RUN_GEARS, RUN_OTGENEPERT, RUN_STATE, RUN_PTRAG.
# Set DRY_RUN=1 to validate splits, materialize the single-gene H5AD, and
# generate all manifests/configs without launching model training.

#SBATCH --job-name=norman-sg-all
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:2
#SBATCH --mem=32G
#SBATCH --time=3-00:00:00
#SBATCH --mail-user=sairam.babu@research.iiit.ac.in
#SBATCH --mail-type=BEGIN,END,FAIL
# The parent directory must exist before sbatch submission; Slurm opens these
# files before executing the script.
#SBATCH --output=/scratch/saigum/DistributedscNOT/benchmark_runs/norman_single_gene_all_models-%j.out
#SBATCH --error=/scratch/saigum/DistributedscNOT/benchmark_runs/norman_single_gene_all_models-%j.err

set -Eeuo pipefail

REPO_ROOT="${REPO_ROOT:-/scratch/saigum/DistributedscNOT}"
PYTHON_BIN="${PYTHON_BIN:-/home2/saigum/envs/gts/bin/python}"
SPLIT_ROOT="${SPLIT_ROOT:-$REPO_ROOT/benchmark_runs/norman_true_single_gene_fivefold_20260923/splits}"
H5AD="${H5AD:-$REPO_ROOT/datasets/norman/norman/perturb_processed_embeddings.h5ad}"
RUN_ROOT="${RUN_ROOT:-$REPO_ROOT/benchmark_runs/norman_single_gene_all_models_20260923}"
FILTERED_H5AD="${FILTERED_H5AD:-$RUN_ROOT/norman_single_gene_only.h5ad}"
GENEPT_FALLBACK="/scratch/saigum/DistributedscNOT/ot-gene-pert/dataset/gene_embs.pickle"
GENEPT_PATH="${GENEPT_PATH:-$GENEPT_FALLBACK}"

RUN_SCLAMBDA="${RUN_SCLAMBDA:-1}"
RUN_TXPERT="${RUN_TXPERT:-1}"
RUN_ENTMAX="${RUN_ENTMAX:-1}"
RUN_GEARS="${RUN_GEARS:-1}"
RUN_OTGENEPERT="${RUN_OTGENEPERT:-1}"
RUN_STATE="${RUN_STATE:-1}"
RUN_PTRAG="${RUN_PTRAG:-1}"
DRY_RUN="${DRY_RUN:-0}"

cd "$REPO_ROOT"
mkdir -p "$RUN_ROOT/slurm_logs"
exec >> "$RUN_ROOT/slurm_logs/slurm-${SLURM_JOB_ID:-local}.log" 2>&1

echo "[$(date --iso-8601=seconds)] Norman single-gene five-fold batch starting"
echo "Repository: $REPO_ROOT"
echo "Split root: $SPLIT_ROOT"
echo "H5AD: $H5AD"
echo "Run root: $RUN_ROOT"
echo "Python: $PYTHON_BIN"

if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "ERROR: Python executable is not executable: $PYTHON_BIN" >&2
    exit 2
fi
if [[ ! -f "$H5AD" ]]; then
    echo "ERROR: Norman H5AD not found: $H5AD" >&2
    exit 2
fi
if [[ ! -d "$SPLIT_ROOT/norman" ]]; then
    echo "ERROR: corrected Norman split directory not found: $SPLIT_ROOT/norman" >&2
    exit 2
fi

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONUNBUFFERED=1
export WANDB_MODE=disabled
export WANDB_DISABLED=true
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}"
export NUMBA_CACHE_DIR="$RUN_ROOT/numba_cache"
export MPLCONFIGDIR="$RUN_ROOT/matplotlib"
mkdir -p "$NUMBA_CACHE_DIR" "$MPLCONFIGDIR"

# No model is launched before this check succeeds.  It rejects X+ctrl and
# every multi-gene perturbation from all train/val/test fold lists, and checks
# that the held-out test union is exactly the source single-gene set.
"$PYTHON_BIN" "$REPO_ROOT/benchmark_runs/validate_norman_single_gene_splits.py" \
    --h5ad "$H5AD" \
    --split-root "$SPLIT_ROOT" \
    --dataset norman \
    --folds 0 1 2 3 4 \
    --audit-json "$RUN_ROOT/norman_single_gene_split_audit.json"

# Materialize a shared source containing only ctrl and the 105 true
# single-gene conditions.  Models that read the whole H5AD (rather than only
# the explicit fold lists) therefore cannot accidentally train on Norman
# combinatorial knockouts.
"$PYTHON_BIN" "$REPO_ROOT/benchmark_runs/materialize_norman_single_gene_h5ad.py" \
    --input "$H5AD" \
    --output "$FILTERED_H5AD"

SINGLE_GENE_DATA_ROOT="$RUN_ROOT/single_gene_data"
mkdir -p "$SINGLE_GENE_DATA_ROOT/norman/norman"
ln -sfn "$FILTERED_H5AD" "$SINGLE_GENE_DATA_ROOT/norman/norman/perturb_processed_embeddings.h5ad"

# Prepare every manifest/config before training.  This makes a submitted job
# fail early if a model checkout or required artifact is unavailable.
if (( RUN_SCLAMBDA )); then
    "$PYTHON_BIN" /scratch/saigum/scLAMBDA/scripts/setup_sclambda_fixed_splits.py \
        --datasets norman \
        --folds 0 1 2 3 4 \
        --data-root "$SINGLE_GENE_DATA_ROOT" \
        --split-root "$SPLIT_ROOT" \
        --gene-embeddings "$REPO_ROOT/gembeddings/hig2vec_human_1000dim.pth" \
        --run-root "$RUN_ROOT/sclambda"
fi

if (( RUN_TXPERT )); then
    "$PYTHON_BIN" "$REPO_ROOT/scripts/setup_txpert_fixed_splits.py" \
        --distributedscnot-root "$REPO_ROOT" \
        --split-root "$SPLIT_ROOT" \
        --dataset-h5ad "$FILTERED_H5AD" \
        --run-name norman_true_single_gene_20260923 \
        --datasets norman \
        --folds 0 1 2 3 4 \
        --output-root "$RUN_ROOT/txpert" \
        --max-epochs "${TXPERT_MAX_EPOCHS:-50}" \
        --batch-size "${TXPERT_BATCH_SIZE:-64}" \
        --refresh-cache
fi

if (( RUN_OTGENEPERT )); then
    "$PYTHON_BIN" "$REPO_ROOT/benchmark_runs/prepare_otgenepert_fixed_split_configs.py" \
        --split-root "$SPLIT_ROOT" \
        --output-root "$RUN_ROOT/otgenepert" \
        --h5ad-path "$FILTERED_H5AD" \
        --dataset norman \
        --folds 0 1 2 3 4
fi

if (( RUN_STATE || RUN_PTRAG )); then
    # The PT-RAG checkout's download directory is absent here, but the same
    # GenePT embedding artifact is already present in the OTGenePert checkout.
    # Also recover from an accidentally supplied /path/to/... placeholder.
    if [[ ! -f "$GENEPT_PATH" && -f "$GENEPT_FALLBACK" ]]; then
        echo "WARN: GENEPT_PATH=$GENEPT_PATH is unavailable; using $GENEPT_FALLBACK"
        GENEPT_PATH="$GENEPT_FALLBACK"
    fi
    if [[ ! -f "$GENEPT_PATH" && $RUN_PTRAG -eq 1 ]]; then
        echo "ERROR: PT-RAG requires a GenePT pickle; set GENEPT_PATH to an existing file: $GENEPT_PATH" >&2
        exit 2
    fi
    "$PYTHON_BIN" /scratch/saigum/PT-RAG_ICLR/scripts/setup_canonical_benchmark.py \
        --canonical-splits "$SPLIT_ROOT" \
        --output-root "$RUN_ROOT/state_ptrag/setup" \
        --dataset-path "norman=$FILTERED_H5AD" \
        --datasets norman \
        --folds 0 1 2 3 4
fi

if (( DRY_RUN )); then
    echo "[$(date --iso-8601=seconds)] Dry run complete: no model training launched"
    exit 0
fi

# Run a list of ordinary one-GPU configs sequentially.  This is used for
# OTGenePert, whose existing driver generates Slurm scripts rather than
# exposing a node-local scheduler.
run_config_list() {
    local label="$1"
    local config_list="$2"
    local log_root="$3"
    mapfile -t configs < "$config_list"
    local pids=()
    mkdir -p "$log_root"
    for index in "${!configs[@]}"; do
        local config="${configs[$index]}"
        [[ -n "$config" ]] || continue
        local fold
        fold="$(basename "$config" .yaml)"
        local gpu=0
        local log_path="$log_root/${fold}.log"
        echo "[$(date --iso-8601=seconds)] starting $label $fold on GPU $gpu"
        CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON_BIN" -u "$REPO_ROOT/main.py" \
            --config_path "$config" > "$log_path" 2>&1 &
        pids+=("$!")
        for pid in "${pids[@]}"; do
            wait "$pid"
        done
        pids=()
    done
    for pid in "${pids[@]}"; do
        wait "$pid"
    done
}

FAILED=0

if (( RUN_SCLAMBDA )); then
    set +e
    "$PYTHON_BIN" /scratch/saigum/scLAMBDA/scripts/orchestrate_sclambda_fixed_splits.py \
        --manifest-path "$RUN_ROOT/sclambda/generated_task_manifest.json" \
        --datasets norman \
        --folds 0 1 2 3 4 \
        --gpu-ids 0 \
        --max-parallel 1 \
        --python-bin "$PYTHON_BIN"
    rc=$?
    set -e
    (( rc == 0 )) || FAILED=1
fi

if (( RUN_TXPERT )); then
    set +e
    "$PYTHON_BIN" "$REPO_ROOT/scripts/orchestrate_txpert_fixed_splits.py" \
        --manifest-path "$RUN_ROOT/txpert/norman_true_single_gene_20260923/generated_task_manifest.json" \
        --datasets norman \
        --models gat \
        --folds 0 1 2 3 4 \
        --gpu-ids 0 \
        --max-parallel 1 \
        --python-bin "$PYTHON_BIN" \
        --txpert-inner-root "$REPO_ROOT/TxPert"
    rc=$?
    set -e
    (( rc == 0 )) || FAILED=1
fi

if (( RUN_ENTMAX )); then
    set +e
    "$PYTHON_BIN" "$REPO_ROOT/benchmark_runs/orchestrate_soft_retrieval_five_datasets.py" \
        --run-name norman_true_single_gene_20260923 \
        --python-exe "$PYTHON_BIN" \
        --datasets norman \
        --models retrieval_composed_delta_entmax \
        --folds 0 1 2 3 4 \
        --gpu-ids 0 \
        --max-concurrent 1 \
        --split-root "$SPLIT_ROOT" \
        --h5ad-path "$FILTERED_H5AD" \
        --output-root "$RUN_ROOT/entmax"
    rc=$?
    set -e
    (( rc == 0 )) || FAILED=1
fi

if (( RUN_GEARS )); then
    # Reuse the corrected H5AD in GEARS' expected directory layout without
    # copying the multi-gigabyte expression matrix.  The GEARS driver prefers
    # this local file over its historical downloader artifact.
    GEARS_DATA_ROOT="$RUN_ROOT/gears_data"
    mkdir -p "$GEARS_DATA_ROOT/norman"
    ln -sfn "$FILTERED_H5AD" "$GEARS_DATA_ROOT/norman/perturb_processed.h5ad"
    set +e
    "$PYTHON_BIN" "$REPO_ROOT/benchmark_runs/run_gears_fixed_split_benchmark.py" \
        --datasets norman \
        --split-root "$SPLIT_ROOT" \
        --output-root "$RUN_ROOT/gears" \
        --data-root "$GEARS_DATA_ROOT" \
        --cache-root "$RUN_ROOT/gears/cache" \
        --python-exe "$PYTHON_BIN" \
        --gpu-ids 0 \
        --max-parallel 1 \
        --n-folds 5
    rc=$?
    set -e
    (( rc == 0 )) || FAILED=1
fi

if (( RUN_OTGENEPERT )); then
    set +e
    run_config_list otgenepert \
        "$RUN_ROOT/otgenepert/otgenepert_configs.txt" \
        "$RUN_ROOT/otgenepert/logs"
    rc=$?
    set -e
    (( rc == 0 )) || FAILED=1
fi

if (( RUN_STATE || RUN_PTRAG )); then
    MODELS=()
    (( RUN_STATE )) && MODELS+=(state)
    (( RUN_PTRAG )) && MODELS+=(ptrag)
    set +e
    PYTHONPATH="/scratch/saigum/PT-RAG_ICLR/src:${PYTHONPATH:-}" \
    "$PYTHON_BIN" /scratch/saigum/PT-RAG_ICLR/scripts/orchestrate_canonical_benchmark.py \
        --repo-root /scratch/saigum/PT-RAG_ICLR \
        --manifest "$RUN_ROOT/state_ptrag/setup/manifest.json" \
        --output-root "$RUN_ROOT/state_ptrag/results" \
        --python-bin "$PYTHON_BIN" \
        --gpu-ids 0 \
        --max-parallel 1 \
        --models "${MODELS[@]}" \
        --datasets norman \
        --folds 0 1 2 3 4 \
        --mode all \
        --resume \
        --genept-path "$GENEPT_PATH" \
        --max-steps "${STATE_MAX_STEPS:-50001}" \
        --val-freq "${STATE_VAL_FREQ:-2000}" \
        --ckpt-every-n-steps "${STATE_CKPT_EVERY:-2000}" \
        --batch-size "${STATE_BATCH_SIZE:-4}" \
        --num-workers "${STATE_NUM_WORKERS:-0}"
    rc=$?
    set -e
    (( rc == 0 )) || FAILED=1
fi

echo "[$(date --iso-8601=seconds)] Norman single-gene five-fold batch finished; failed_stages=$FAILED"
if (( FAILED )); then
    exit 1
fi
