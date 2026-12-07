#!/bin/bash
# Rerun failed Norman STATE/PT-RAG folds using a freshly generated manifest,
# then run five-fold GEARS on Replogle K562 Essential and RPE1 Essential.

#SBATCH --job-name=stateptrag-gears-replogle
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
PYTHON_BIN=/home2/saigum/envs/gts/bin/python
RUN_ROOT="$BUNDLE/runs/norman_single_gene_20261005"
SPLIT_ROOT="$BUNDLE/inputs/split_root"
NORMAN_H5AD="$RUN_ROOT/norman_single_gene_only.h5ad"
GENEPT_PATH="$BUNDLE/inputs/genept_gene_embeddings.pickle"
GEARS_RESOURCES="$BUNDLE/inputs/gears_data"
GEARS_SPLIT_ROOT="$REPO_ROOT/benchmark_runs/retrieval_otgenepert_task_benchmark/splits"

# This setup was regenerated from the canonical folds and H5AD under
# /scratch/saigum, avoiding the obsolete /scratch/saigum_2 paths.
STATE_SETUP="$RUN_ROOT/state_ptrag/setup_rerun_20261007"
STATE_OUTPUT="$RUN_ROOT/state_ptrag/results_rerun_20261007"
GEARS_OUTPUT="$BUNDLE/runs/replogle_gears_20261007"
GEARS_DATA="$GEARS_OUTPUT/data"
GEARS_CACHE="$GEARS_OUTPUT/cache"

export PYTHONUNBUFFERED=1
export WANDB_MODE=disabled
export WANDB_DISABLED=true
export OMP_NUM_THREADS=6
export MKL_NUM_THREADS=6
export OPENBLAS_NUM_THREADS=6
export NUMBA_CACHE_DIR="$RUN_ROOT/numba_cache"
export MPLCONFIGDIR="$RUN_ROOT/matplotlib"
export PYTHONPATH="$REPO_ROOT/benchmark_runs:$REPO_ROOT"

mkdir -p "$BUNDLE/runs/slurm_logs" "$RUN_ROOT/slurm_logs" "$STATE_OUTPUT" "$GEARS_DATA"
exec >> "$RUN_ROOT/slurm_logs/stateptrag-gears-replogle-${SLURM_JOB_ID:-local}.log" 2>&1
cd "$REPO_ROOT"

log() { echo "[$(date --iso-8601=seconds)] $*"; }

for path in \
    "$PYTHON_BIN" "$NORMAN_H5AD" "$GENEPT_PATH" \
    "$STATE_SETUP/manifest.json" \
    "$GEARS_RESOURCES/essential_all_data_pert_genes.pkl" \
    "$GEARS_RESOURCES/gene2go_all.pkl" \
    "$GEARS_RESOURCES/go_essential_all/go_essential_all.csv" \
    "$GEARS_SPLIT_ROOT/replogle_k562_essential/fold_0.json" \
    "$GEARS_SPLIT_ROOT/replogle_rpe1_essential/fold_0.json"; do
    if [[ ! -e "$path" ]]; then
        echo "ERROR: required path is missing: $path" >&2
        exit 2
    fi
done

# Guard against accidentally reusing the stale manifest that caused job 10080
# to fail before training.
"$PYTHON_BIN" - "$STATE_SETUP/manifest.json" <<'PY'
import json
import sys
from pathlib import Path

manifest_path = Path(sys.argv[1])
manifest = json.loads(manifest_path.read_text())
bad = []
for task in manifest.get("tasks", []):
    for key in ("source_h5ad", "canonical_split", "toml_config"):
        value = task.get(key)
        if value and ("/scratch/saigum_2/" in value or not Path(value).exists()):
            bad.append((key, value))
if bad:
    raise SystemExit(f"Invalid STATE/PT-RAG manifest paths: {bad[:5]}")
print(f"Validated fresh manifest with {len(manifest.get('tasks', []))} tasks: {manifest_path}")
PY

IFS=, read -r -a GPU_IDS <<< "${CUDA_VISIBLE_DEVICES:-}"
if (( ${#GPU_IDS[@]} < 2 )); then
    echo "ERROR: expected 2 allocated GPUs; CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES:-unset}'" >&2
    exit 2
fi
GPU0="${GPU_IDS[0]}"
GPU1="${GPU_IDS[1]}"
log "starting on $(hostname); GPU IDs=$GPU0,$GPU1"
log "STATE/PT-RAG output=$STATE_OUTPUT; GEARS Replogle output=$GEARS_OUTPUT"

FAILED=()

# Download/prepare Replogle H5ADs serially so parallel GEARS fold workers do
# not race while creating the same dataset directory. If network retrieval
# fails, record the GEARS failure but still proceed to Norman STATE/PT-RAG.
set +e
DOWNLOAD_RC=0
for dataset in replogle_k562_essential replogle_rpe1_essential; do
    log "checking/downloading GEARS dataset $dataset"
    "$PYTHON_BIN" - "$dataset" "$GEARS_DATA" <<'PY'
import sys
from pathlib import Path
from gears import PertData

dataset, root = sys.argv[1], Path(sys.argv[2])
pert = PertData(str(root))
pert.load(data_name=dataset)
h5ad = root / dataset / "perturb_processed.h5ad"
if not h5ad.is_file():
    raise SystemExit(f"GEARS download did not produce {h5ad}")
print(f"Validated {h5ad} ({h5ad.stat().st_size} bytes)")
PY
    DOWNLOAD_RC=$?
    if (( DOWNLOAD_RC != 0 )); then
        log "GEARS dataset preparation failed for $dataset (rc=$DOWNLOAD_RC)"
        break
    fi
done

if (( DOWNLOAD_RC == 0 )); then
    log "GEARS stage: five folds each for Replogle K562 Essential and RPE1 Essential"
    "$PYTHON_BIN" "$REPO_ROOT/benchmark_runs/run_gears_fixed_split_benchmark.py" \
        --datasets replogle_k562_essential replogle_rpe1_essential \
        --split-root "$GEARS_SPLIT_ROOT" \
        --output-root "$GEARS_OUTPUT" \
        --data-root "$GEARS_DATA" \
        --cache-root "$GEARS_CACHE" \
        --gears-resource-dir "$GEARS_RESOURCES" \
        --python-exe "$PYTHON_BIN" \
        --gpu-ids "$GPU0" "$GPU1" \
        --max-parallel 2 \
        --n-folds 5 \
        --skip-de-recompute
    GEARS_RC=$?
else
    GEARS_RC=$DOWNLOAD_RC
fi
set -e
if (( GEARS_RC == 0 )); then
    log "GEARS Replogle stage completed"
else
    log "GEARS Replogle stage failed (rc=$GEARS_RC)"
    FAILED+=(gears_replogle)
fi

log "STATE/PT-RAG stage: Norman folds 0-4, max two jobs"
set +e
PYTHONPATH="$PTRAG_ROOT/src:$PYTHONPATH" \
"$PYTHON_BIN" "$PTRAG_ROOT/scripts/orchestrate_canonical_benchmark.py" \
    --repo-root "$PTRAG_ROOT" \
    --manifest "$STATE_SETUP/manifest.json" \
    --output-root "$STATE_OUTPUT" \
    --status-path "$STATE_OUTPUT/status.json" \
    --python-bin "$PYTHON_BIN" \
    --gpu-ids "$GPU0" "$GPU1" \
    --max-parallel 2 \
    --models state ptrag \
    --datasets norman \
    --folds 0 1 2 3 4 \
    --mode all \
    --resume \
    --in-memory-x \
    --genept-path "$GENEPT_PATH" \
    --max-steps "${STATE_MAX_STEPS:-10000}" \
    --val-freq "${STATE_VAL_FREQ:-1000}" \
    --ckpt-every-n-steps "${STATE_CKPT_EVERY:-1000}" \
    --batch-size "${STATE_BATCH_SIZE:-4}" \
    --num-workers "${STATE_NUM_WORKERS:-0}"
STATE_RC=$?
set -e
if (( STATE_RC == 0 )); then
    log "STATE/PT-RAG Norman stage completed"
else
    log "STATE/PT-RAG Norman stage failed (rc=$STATE_RC)"
    FAILED+=(state_ptrag_norman)
fi

log "rerun finished; failed stages: ${FAILED[*]:-none}"
(( ${#FAILED[@]} == 0 ))
