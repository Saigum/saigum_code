#!/bin/bash
# PT-RAG smoke test, Adamson fold 0, using only /scratch/saigum_code code. GPU 2 on gnode074.
set -Eeuo pipefail
CODE=/scratch/saigum_code
REPO=$CODE/src/PT-RAG_ICLR
PY=/home2/saigum/envs/gts/bin/python
OUT=/tmp/claude-3339/-scratch-finish/1da5abee-48cd-4da7-85e2-9e34c0c34ea6/scratchpad/smoke_out
HERE=$CODE/smoke_tests/ptrag
MODEL=${MODEL:-ptrag}
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 WANDB_MODE=disabled WANDB_DISABLED=true
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 STATE_KEEP_ALL_PERIODIC_CKPTS=0
export CUDA_VISIBLE_DEVICES=2  # orchestrator re-sets CUDA_VISIBLE_DEVICES=<--gpu-ids> for its children
# import logger only (orchestrator prepends $REPO/src to this)
export PYTHONPATH=$CODE/smoke_tests/$MODEL/importlog
export SMOKE_IMPORT_LOG=$CODE/smoke_tests/$MODEL/imports.tsv
: > "$SMOKE_IMPORT_LOG"

# 1. setup (shared by state and ptrag; regenerated idempotently)
$PY $REPO/scripts/setup_canonical_benchmark.py \
  --canonical-splits $CODE/data/splits \
  --output-root $OUT/setup \
  --dataset-path adamson=$CODE/data/datasets/adamson/adamson/perturb_processed_embeddings.h5ad \
  --datasets adamson --folds 0

# 2. train -> predict -> metrics (same flags as run_state_ptrag_gnode074.sbatch except the step budget)
EXTRA=()
[[ $MODEL == ptrag ]] && EXTRA=(--genept-path $CODE/data/embeddings/genept_gene_embeddings.pickle)
$PY $REPO/scripts/orchestrate_canonical_benchmark.py \
  --repo-root $REPO \
  --manifest $OUT/setup/manifest.json \
  --output-root $OUT/$MODEL/results \
  --status-path $OUT/$MODEL/results/status/adamson_fold_0_$MODEL.json \
  --python-bin $PY --gpu-ids 2 --max-parallel 1 \
  --models $MODEL --datasets adamson --folds 0 --mode all --resume --in-memory-x \
  "${EXTRA[@]}" \
  --max-steps 100 --val-freq 50 --ckpt-every-n-steps 50 --batch-size 4 --num-workers 0
