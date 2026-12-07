#!/bin/bash
# TxPert Adamson fold-0 smoke test (gnode074, GPU 0). Exact commands run on 2026-10-19.
set -e
PY=/home2/saigum/envs/gts/bin/python
D=/scratch/saigum_code/smoke_tests/txpert
SO=/tmp/claude-3339/-scratch-finish/1da5abee-48cd-4da7-85e2-9e34c0c34ea6/scratchpad/smoke_out/txpert
RUN=$SO/fakeroot/runs/fivefold_fixed_splits/smoke_adamson
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=0 WANDB_MODE=disabled
mkdir -p $SO/fakeroot $SO/work

# 0) data symlinks added (once): /scratch/saigum_code/data/txpert_data/{master_gene_set_sorted.csv,gears_gene_set.csv,pharos_mean_rank.csv}
#    -> /scratch/saigum/source/DistributedscNOT/TxPert/data/* ; graphs -> /scratch/saigum_code/data/txpert_graphs

# 1) cache (de_adata_test.h5ad + splits/train_test_split.pkl + subgroup.pkl) via the original setup script
$PY $D/setup_wrapper.py --datasets adamson --folds 0 --split-root /scratch/saigum_code/data/splits \
    --run-root $RUN --cache-root $SO/cache > $SO/setup.log 2>&1
# smoke config = REGENERATED fold_0.yaml with cache_dir / default_root_dir / checkpoint_dir / max_epochs changed
sed -e "s#cache_dir: /scratch/saigum/TxPert/cache/fixed_splits/adamson#cache_dir: $SO/cache/fixed_splits/adamson#" \
    -e "s#/scratch/saigum/TxPert/runs/fivefold_fixed_splits/adamson_norman_dixit_rerun_20260630#$RUN#" \
    -e "s#max_epochs: 50#max_epochs: 1#" \
    /scratch/saigum_code/experiments/txpert_adamson_train_20260630/generated_configs_REGENERATED/adamson/gat/fold_0.yaml > $D/configs/fold_0.yaml
cp $D/configs/fold_0.yaml $RUN/generated_configs/adamson/gat/fold_0.yaml   # eval script reads configs from <txpert-root>/runs/...
# fake txpert-root so the eval script finds runs/ outside src (symlinks only; python resolves main.py -> src/TxPert)
(cd $SO/fakeroot && ln -sf /scratch/saigum_code/src/TxPert/main.py main.py && ln -sf /scratch/saigum_code/src/TxPert/gspp gspp && ln -sf /scratch/saigum_code/src/TxPert/configs configs)

# 2) train 1 epoch
cd $SO/work
$D/python_txpert_data.sh /scratch/saigum_code/src/TxPert/main.py --config-path $D/configs --config-name fold_0 \
    hydra.run.dir=$SO/work/hydra_train hydra.output_subdir=null > $SO/train.log 2>&1

# 3) predict (main.py mode=predict -> test_results.pkl) + its own OTGenePert metrics (2026-07-11 eval path)
$PY /scratch/saigum_code/smoke_tests/_common/trace_run.py /scratch/saigum_code/src/TxPert/scripts/evaluate_txpert_otgenepert_metrics.py \
    --txpert-root $SO/fakeroot --distributedscnot-root /scratch/saigum_code/src/DistributedscNOT --run-name smoke_adamson \
    --datasets adamson --folds 0 --python-bin $D/python_txpert_data.sh --output-root $SO/eval_otgp_0711 \
    --split-root /scratch/saigum_code/data/splits > $SO/eval_0711.log 2>&1

# 4) table evaluator (as txpert_recomputed_20260918_adamson, but on the local pkl instead of the zip)
mkdir -p $SO/eval_table/predictions/adamson/fold_0
ln -sf $SO/eval_otgp_0711/predictions/adamson/fold_0/test_results.pkl $SO/eval_table/predictions/adamson/fold_0/test_results.pkl
$PY /scratch/saigum_code/smoke_tests/_common/trace_run.py /scratch/saigum_code/src/DistributedscNOT/benchmark_runs/evaluate_saved_txpert_checkpoints.py \
    --txpert-root $SO/fakeroot --distributedscnot-root /scratch/saigum_code/src/DistributedscNOT --datasets adamson --folds 0 \
    --skip-predict --split-root /scratch/saigum_code/data/splits --output-root $SO/eval_table > $SO/eval_table.log 2>&1

# 5) lowmem DEG evaluator (recovered/inline/txpert_adamson_deg_lowmem.sh). The original inserted the absent
#    /scratch/saigum/{scLAMBDA,DistributedscNOT}; we append the finish4_infer DistributedscNOT tree as stand-in.
TRACE_PRE='import sys; sys.path.append("/scratch/saigum_code/src/DistributedscNOT_finish4_infer")' \
$PY /scratch/saigum_code/smoke_tests/_common/trace_run.py /scratch/saigum_code/src/scLAMBDA_ada_ws/scripts/evaluate_prediction_artifact_lowmem.py \
    --dataset adamson --fold 0 --model txpert --data-path /scratch/saigum_code/data/datasets/adamson/adamson/perturb_processed_embeddings.h5ad \
    --split-path /scratch/saigum_code/data/splits/adamson/fold_0.json \
    --results-pkl $SO/eval_otgp_0711/predictions/adamson/fold_0/test_results.pkl \
    --output-path $SO/lowmem/out/txpert/adamson/fold_0/metrics.json > $SO/lowmem.log 2>&1

# 6) identity table
$PY $D/check_identity.py $SO/train.log $SO/eval_0711.log $SO/eval_table.log $SO/lowmem.log $SO/extra_files.txt
