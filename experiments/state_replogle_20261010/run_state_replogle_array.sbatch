#!/bin/bash
# STATE on Replogle K562 / RPE1 essential, canonical five-fold splits
# (source/DistributedscNOT/benchmark_runs/retrieval_otgenepert_task_benchmark/splits,
# the same folds as every other model in the comparison table): one Slurm array
# task per (dataset, fold), each running train -> predict -> metrics through
# source/PT-RAG_ICLR/scripts/orchestrate_canonical_benchmark.py.
#
# Array index i: dataset = (k562, rpe1)[i/5], fold = i%5; 0-9 covers all runs.
# Re-submitting the same array (or single indices) resumes: training continues
# from the newest checkpoint unless checkpoints/final.ckpt exists, and finished
# predict/metrics stages are skipped.
#
# Metrics (compute_ptrag_metrics.py) per fold, written to
# $RUN_ROOT/results/runs/<dataset>/fold_k/state/metrics/metrics.json:
#   MSE, PCC, delta-PCC, sign-flip on all genes; DE MSE/PCC/delta-PCC/sign-flip
#   on the top-20 rank_genes_groups_cov_all genes (TxPert convention); exact
#   all-cell W2/EMD per condition; mean-based DEG recovery (overlap, accuracy,
#   precision, recall, F1, Jaccard) against top_non_dropout_de_20, ranking
#   |pred mean - real control mean| as in deg_mean.py.
#
# Submit (the log directory must exist first):
#   mkdir -p /scratch/saigum_2/runs/slurm_logs
#   sbatch /scratch/saigum_2/run_state_replogle_array.sbatch
# Optional (export before sbatch): RUN_ROOT, STATE_MAX_STEPS (6000, as in the
# canonical_25_fullgene_results_6k runs), STATE_VAL_FREQ (500),
# STATE_CKPT_EVERY (500), STATE_BATCH_SIZE (4), STATE_NUM_WORKERS (0).

#SBATCH --job-name=state-replogle
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
# /scratch is node-local; the bundle lives on gnode071.
#SBATCH --nodelist=gnode071
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --array=0-9
#SBATCH --mail-user=sairam.babu@research.iiit.ac.in
#SBATCH --mail-type=END,FAIL
#SBATCH --output=/scratch/saigum_2/runs/slurm_logs/%x-%A_%a.out

set -Eeuo pipefail

BUNDLE=/scratch/saigum_2
PTRAG_ROOT="$BUNDLE/source/PT-RAG_ICLR"
DSCNOT_ROOT="$BUNDLE/source/DistributedscNOT"
PYTHON_BIN="${PYTHON_BIN:-/home2/saigum/envs/gts/bin/python}"
RUN_ROOT="${RUN_ROOT:-$BUNDLE/runs/state_replogle_20261010}"
SPLIT_ROOT="$DSCNOT_ROOT/benchmark_runs/retrieval_otgenepert_task_benchmark/splits"
SETUP_ROOT="$RUN_ROOT/setup"
RESULTS_ROOT="$RUN_ROOT/results"

DATASETS=(replogle_k562_essential replogle_rpe1_essential)
TASK_ID="${SLURM_ARRAY_TASK_ID:-${TASK_ID:-0}}"
if (( TASK_ID < 0 || TASK_ID > 9 )); then
    echo "ERROR: array index $TASK_ID is outside 0-9" >&2
    exit 2
fi
DATASET="${DATASETS[$(( TASK_ID / 5 ))]}"
FOLD=$(( TASK_ID % 5 ))
H5AD="$DSCNOT_ROOT/datasets/$DATASET/$DATASET/perturb_processed_embeddings.h5ad"

for path in "$PYTHON_BIN" "$H5AD" "$SPLIT_ROOT/$DATASET/fold_$FOLD.json"; do
    if [[ ! -e "$path" ]]; then
        echo "ERROR: required path does not exist: $path" >&2
        exit 2
    fi
done

export PYTHONUNBUFFERED=1
export WANDB_MODE=disabled
export WANDB_DISABLED=true
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-8}}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export STATE_KEEP_ALL_PERIODIC_CKPTS=0  # keep only the newest periodic checkpoint
export SCLAMBDA_SCRIPTS="$BUNDLE/source/scLAMBDA/scripts"
mkdir -p "$SETUP_ROOT" "$RESULTS_ROOT/status"

echo "[$(date --iso-8601=seconds)] task=$TASK_ID dataset=$DATASET fold=$FOLD host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-unset}"

# One shared manifest; serialize its (idempotent) generation.  Setup refuses
# H5ADs whose implicit train conditions differ from the split's train list.
(
    flock 9
    if [[ ! -f "$SETUP_ROOT/manifest.json" ]]; then
        args=()
        for ds in "${DATASETS[@]}"; do
            args+=(--dataset-path "$ds=$DSCNOT_ROOT/datasets/$ds/$ds/perturb_processed_embeddings.h5ad")
        done
        "$PYTHON_BIN" "$PTRAG_ROOT/scripts/setup_canonical_benchmark.py" \
            --canonical-splits "$SPLIT_ROOT" \
            --output-root "$SETUP_ROOT" \
            "${args[@]}" \
            --datasets "${DATASETS[@]}" \
            --folds 0 1 2 3 4
    fi
) 9> "$SETUP_ROOT/.setup.lock"

# The orchestrator sets CUDA_VISIBLE_DEVICES for its children; pass the
# device Slurm allocated.
GPU_ID="${CUDA_VISIBLE_DEVICES:-0}"
GPU_ID="${GPU_ID%%,*}"
"$PYTHON_BIN" "$PTRAG_ROOT/scripts/orchestrate_canonical_benchmark.py" \
    --repo-root "$PTRAG_ROOT" \
    --manifest "$SETUP_ROOT/manifest.json" \
    --output-root "$RESULTS_ROOT" \
    --status-path "$RESULTS_ROOT/status/${DATASET}_fold_${FOLD}_state.json" \
    --python-bin "$PYTHON_BIN" \
    --gpu-ids "$GPU_ID" \
    --max-parallel 1 \
    --models state \
    --datasets "$DATASET" \
    --folds "$FOLD" \
    --mode all \
    --resume \
    --in-memory-x \
    --max-steps "${STATE_MAX_STEPS:-6000}" \
    --val-freq "${STATE_VAL_FREQ:-500}" \
    --ckpt-every-n-steps "${STATE_CKPT_EVERY:-500}" \
    --batch-size "${STATE_BATCH_SIZE:-4}" \
    --num-workers "${STATE_NUM_WORKERS:-0}"

echo "[$(date --iso-8601=seconds)] task=$TASK_ID finished"
