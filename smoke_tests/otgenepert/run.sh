#!/bin/bash
# OTGenePert Adamson fold-0 smoke test (GPU 0 only). Heavy outputs -> smoke_out.
set -x
export CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled WANDB_DISABLED=true OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export NUMBA_CACHE_DIR=/tmp/claude-3339/-scratch-finish/1da5abee-48cd-4da7-85e2-9e34c0c34ea6/scratchpad/smoke_out/numba_cache MPLCONFIGDIR=/tmp/claude-3339/-scratch-finish/1da5abee-48cd-4da7-85e2-9e34c0c34ea6/scratchpad/smoke_out/matplotlib  # main.py defaults these to ./ (= inside src/)
PY=/home2/saigum/envs/gts/bin/python
SC=/scratch/saigum_code
T=$SC/smoke_tests/_common/trace_run.py
ME=$SC/smoke_tests/otgenepert
OUT=/tmp/claude-3339/-scratch-finish/1da5abee-48cd-4da7-85e2-9e34c0c34ea6/scratchpad/smoke_out/otgenepert
# 1) train, main repo (June Adamson run: cwd=repo root, `python -u main.py --config_path ...`), 1 epoch
cd $SC/src/DistributedscNOT && /usr/bin/time -v $PY -u $T main.py --config_path $ME/fold_0_smoke_main.yaml > $OUT/train_main.log 2>&1
# deg_mean.py loads Path.home()/ada_ws/scLAMBDA/scripts/evaluate_prediction_artifact_lowmem.py; point HOME at a shadow home whose
# ada_ws/scLAMBDA -> /scratch/saigum_code/src/scLAMBDA_ada_ws so the saigum_code copy is the one imported (sha identical to ~/ada_ws copy)
export HOME=/tmp/claude-3339/-scratch-finish/1da5abee-48cd-4da7-85e2-9e34c0c34ea6/scratchpad/smoke_out/home
# 2) 2026-10-10 inference (as queues.sh queue C, otgp_adamson): ckpt_infer native scope on the smoke checkpoint
export DSCNOT_REPO=$SC/src/DistributedscNOT_finish4_infer
S=$DSCNOT_REPO/benchmark_runs/missing_metrics_inference_20261010/scripts
cd $OUT && /usr/bin/time -v $PY -u $T $S/ckpt_infer.py --model otgenepert --dataset adamson --folds 0 --scope native \
  --config_pattern "$ME/fold_0_smoke_main.yaml" --split_pattern "$SC/data/splits/adamson/fold_{fold}.json" \
  --ckpt_pattern "$OUT/main_train/fold_{fold}/ot_gene_pert_model.pth" \
  --orig_metrics_pattern "$OUT/main_train/fold_{fold}/ot_gene_pert_metrics.json" --out $OUT/infer > $OUT/ckpt_infer.log 2>&1
# 3) native-scope DEG rescore (deg_mean_based_v2.json), as used for the Adamson OTGenePert DEG cells
cd $OUT && $PY -u $T $S/rescore_native_deg.py adamson $OUT/infer/otgenepert/adamson/fold_0 > $OUT/rescore_native_deg.log 2>&1
(cd $S && $PY -c "import deg_mean; print('LOWMEM_EVAL_IMPORTED_FROM', deg_mean._spec.origin)") >> $OUT/rescore_native_deg.log 2>&1
export HOME=/home2/saigum
# 4) finish4_train tree (K562/RPE1 OTGenePert code): 1 epoch on Adamson, same config except output_dir
cd $SC/src/DistributedscNOT_finish4_train && /usr/bin/time -v $PY -u $T main.py --config_path $ME/fold_0_smoke_finish4_train.yaml > $OUT/train_finish4.log 2>&1
