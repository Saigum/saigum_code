#!/bin/bash
# 2026-10-21: run the REBUILT 2026-09-11 Entmax DEG code (recovered_20261021/entmax_deg_20260911) on the Entmax smoke
# checkpoint, with the same args as step 3 of ../run.sh, and compare it with the saigum_source result. CPU only.
SC=/scratch/saigum_code; R=/tmp/claude-3339/-scratch-saigum-code/666698a6-bed4-4772-80b3-edb1ff1423ec/scratchpad
OUT=/tmp/claude-3339/-scratch-finish/1da5abee-48cd-4da7-85e2-9e34c0c34ea6/scratchpad/smoke_out/entmax   # manifest + ckpt from the 10-19 smoke run
SH=$R/smoke_out/entmax_run_era/tree; rm -rf $SH; mkdir -p $SH/benchmark_runs
# shadow tree = src/DistributedscNOT_saigum_source, except finnish_model.py and benchmark_runs/infer_entmax_deg_metrics.py
for e in $SC/src/DistributedscNOT_saigum_source/*; do b=$(basename $e); case $b in benchmark_runs|finnish_model.py) ;; *) ln -s $e $SH/$b;; esac; done
for e in $SC/src/DistributedscNOT_saigum_source/benchmark_runs/*; do b=$(basename $e); [ $b = infer_entmax_deg_metrics.py ] || ln -s $e $SH/benchmark_runs/$b; done
cp $SC/recovered_20261021/entmax_deg_20260911/finnish_model.py $SH/finnish_model.py
cp $SC/recovered_20261021/entmax_deg_20260911/infer_entmax_deg_metrics.py $SH/benchmark_runs/infer_entmax_deg_metrics.py
cd $SH && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 NUMBA_CACHE_DIR=$R/smoke_out/entmax_run_era/numba MPLCONFIGDIR=$R/smoke_out/entmax_run_era/mpl \
  /home2/saigum/envs/gts/bin/python -B -u $SC/smoke_tests/_common/trace_run.py benchmark_runs/infer_entmax_deg_metrics.py \
  --manifest $OUT/manifest_saigum_source.json --output-root $R/smoke_out/entmax_run_era/deg_out \
  --prediction-batch-size 512 --deg-top-k 20 --control-mode matched_test \
  --precomputed-label-key top_non_dropout_de_20 --precomputed-rank-key rank_genes_groups_cov_all --seed 0 > $R/smoke_out/entmax_run_era/infer.log 2>&1
# result: metrics + per_condition == ../metrics/deg_metrics_saigum_source_infer.json (checked 2026-10-21)
