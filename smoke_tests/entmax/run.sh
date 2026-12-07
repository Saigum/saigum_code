#!/bin/bash
# Entmax + retrieval pretraining (alias retrieval_composed_delta_entmax_retrieval_pretrain) Adamson fold-0 smoke test. GPU 0 only.
set -x
export CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled WANDB_DISABLED=true PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8   # as run_entmax_retrieval_only_pretrain.sbatch
export NUMBA_CACHE_DIR=/tmp/claude-3339/-scratch-finish/1da5abee-48cd-4da7-85e2-9e34c0c34ea6/scratchpad/smoke_out/numba_cache MPLCONFIGDIR=/tmp/claude-3339/-scratch-finish/1da5abee-48cd-4da7-85e2-9e34c0c34ea6/scratchpad/smoke_out/matplotlib  # main.py defaults these to ./ (= inside src/)
PY=/home2/saigum/envs/gts/bin/python
SC=/scratch/saigum_code
T=$SC/smoke_tests/_common/trace_run.py
ME=$SC/smoke_tests/entmax
OUT=/tmp/claude-3339/-scratch-finish/1da5abee-48cd-4da7-85e2-9e34c0c34ea6/scratchpad/smoke_out/entmax
mkdir -p $OUT
# 1) train (orchestrate_soft_retrieval_five_datasets.py runs `python -u main.py --config_path <cfg>` with cwd=REPO_ROOT)
cd $SC/src/DistributedscNOT && /usr/bin/time -v $PY -u $T main.py --config_path $ME/fold_0_smoke.yaml > $OUT/train.log 2>&1
# 2) Welch DEG inference: same args as run_entmax_deg_inference.sbatch -> orchestrate_entmax_deg_inference.py -> infer_entmax_deg_metrics.py,
#    but the one-task manifest is written by hand (the orchestrator scans /scratch/saigum/... run roots) and run as a single process
#    (no torchrun; the script falls back to non-distributed when RANK is unset)
$PY - <<PYEOF
import json
json.dump({"schema_version": 1, "description": "smoke: adamson fold 0", "datasets": ["adamson"],
  "variants": ["retrieval_composed_delta_entmax_retrieval_pretrain"], "folds": [0], "skipped_missing_artifacts": [],
  "tasks": [{"dataset": "adamson", "variant": "retrieval_composed_delta_entmax_retrieval_pretrain", "fold": 0,
             "config_path": "$ME/fold_0_smoke.yaml", "split_path": "$SC/data/splits/adamson/fold_0.json",
             "checkpoint_path": "$OUT/train/fold_0/ot_gene_pert_model.pth"}]}, open("$OUT/manifest.json", "w"), indent=1)
PYEOF
cp $OUT/manifest.json $ME/manifest.json
cd $SC/src/DistributedscNOT && /usr/bin/time -v $PY -u $T benchmark_runs/infer_entmax_deg_metrics.py --manifest $OUT/manifest.json --output-root $OUT/deg_inference \
  --prediction-batch-size 512 --deg-top-k 20 --control-mode matched_test \
  --precomputed-label-key top_non_dropout_de_20 --precomputed-rank-key rank_genes_groups_cov_all --seed 0 > $OUT/deg_inference.log 2>&1
# 3) The step above FAILS with src/DistributedscNOT (ValueError: Retrieval bank shape mismatch, see RESULT.md).
#    Retry with the 2026-10-06 Norman-bundle tree src/DistributedscNOT_saigum_source (its infer_entmax_deg_metrics.py +
#    finnish_model.py), on CPU. That tree has no ot-gene-pert/dataset link, so a config copy points ot_gene_pert_root at a
#    shadow dir (symlinks to saigum_source/ot-gene-pert/*.py + dataset -> /scratch/saigum_code/data/ot-gene-pert_dataset).
SH=$OUT/otgp_root_saigum_source; mkdir -p $SH
for f in $SC/src/DistributedscNOT_saigum_source/ot-gene-pert/*.py; do ln -sf $f $SH/; done; ln -sfn $SC/data/ot-gene-pert_dataset $SH/dataset
sed "s#ot_gene_pert_root: ./ot-gene-pert#ot_gene_pert_root: $SH#" $ME/fold_0_smoke.yaml > $ME/fold_0_smoke_saigum_source_infer.yaml
$PY -c "import json;m=json.load(open('$OUT/manifest.json'));m['tasks'][0]['config_path']='$ME/fold_0_smoke_saigum_source_infer.yaml';json.dump(m,open('$OUT/manifest_saigum_source.json','w'),indent=1)"
cd $SC/src/DistributedscNOT_saigum_source && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 /usr/bin/time -v $PY -u $T benchmark_runs/infer_entmax_deg_metrics.py \
  --manifest $OUT/manifest_saigum_source.json --output-root $OUT/deg_inference_saigum_source_cpu \
  --prediction-batch-size 512 --deg-top-k 20 --control-mode matched_test \
  --precomputed-label-key top_non_dropout_de_20 --precomputed-rank-key rank_genes_groups_cov_all --seed 0 > $OUT/deg_inference_saigum_source_cpu.log 2>&1
