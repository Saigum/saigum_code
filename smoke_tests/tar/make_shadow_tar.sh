#!/bin/bash
# Builds a shadow "REPO" (symlinks only) standing in for gnode071 /scratch/saigum/DistributedscNOT.
# Code symlinks point into /scratch/saigum_code (read-only); only preds/cache/out/final_eval are real dirs (in smoke_out).
set -e
SC=/scratch/saigum_code
SH=${SHADOW_REPO:?}
rm -rf "$SH"; mkdir -p "$SH/benchmark_runs"
F4=$SC/src/DistributedscNOT_finish4_infer          # copy of gnode071 /scratch/saigum/DistributedscNOT subset
for e in "$F4"/*; do [ "$(basename $e)" = benchmark_runs ] || ln -s "$e" "$SH/$(basename $e)"; done
for e in "$F4"/benchmark_runs/*; do
  b=$(basename $e); case $b in fast_retrieval_lab_20260928|missing_metrics_inference_20261010) ;; *) ln -s "$e" "$SH/benchmark_runs/$b";; esac
done
LAB=$SH/benchmark_runs/fast_retrieval_lab_20260928; mkdir -p $LAB/preds $LAB/final_eval $LAB/cache
for f in $SC/experiments/tar_fast_retrieval_lab_20260928/*.py; do ln -s "$f" "$LAB/"; done
if [ "${CACHE_MODE:-existing}" = existing ]; then for f in $SC/data/tar_cache/adamson_fold*.npz; do ln -s "$f" "$LAB/cache/"; done; fi
mkdir -p $SH/benchmark_runs/tar_missing_metrics_20261010/out
ln -s $SC/recovered/scratch/saigum/DistributedscNOT/benchmark_runs/tar_missing_metrics_20261010/tar_extra_metrics.py $SH/benchmark_runs/tar_missing_metrics_20261010/
mkdir -p $SH/benchmark_runs/missing_metrics_inference_20261010/scripts $SH/benchmark_runs/missing_metrics_inference_20261010/out/tar
for f in $SC/recovered/scratch/saigum/DistributedscNOT/benchmark_runs/missing_metrics_inference_20261010/scripts/*.py; do ln -s "$f" $SH/benchmark_runs/missing_metrics_inference_20261010/scripts/; done
find "$SH" -maxdepth 4 | sort
