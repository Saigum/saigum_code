#!/bin/bash
# GEARS smoke test, Adamson fold 0, 1 epoch; run via smoke_gears.sbatch (gnode074, 1 Slurm GPU). Mirrors
# experiments/gears_replogle_20261016/run_gears_replogle_gnode074.sbatch (prep -> split pickle ->
# train_gears_fold.py worker -> score_gears_fold.py), with /scratch/saigum_code paths.
set -Eeuo pipefail
CODE=/scratch/saigum_code
SRC=$CODE/src/DistributedscNOT_saigum_source          # was /scratch/saigum/source/DistributedscNOT
EXP=$CODE/experiments/gears_replogle_20261016/scripts
HERE=$CODE/smoke_tests/gears
PY=/home2/saigum/envs/gts/bin/python
RUN_ROOT=/tmp/claude-3339/-scratch-finish/1da5abee-48cd-4da7-85e2-9e34c0c34ea6/scratchpad/smoke_out/gears
RESOURCES=$CODE/data/gears_data
DATASET=adamson; FOLD=0
SPLIT_JSON=$CODE/data/splits/$DATASET/fold_$FOLD.json
H5AD=$CODE/data/datasets/adamson/adamson/perturb_processed_embeddings.h5ad
RUN_DIR=$RUN_ROOT/runs/$DATASET/gears/fold_$FOLD
SPLIT_PKL=$RUN_ROOT/splits/$DATASET/fold_$FOLD.pkl

# GPU: the Slurm allocation (smoke_gears.sbatch); never set by hand.
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled WANDB_DISABLED=true
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export NUMBA_CACHE_DIR=$RUN_ROOT/cache/numba MPLCONFIGDIR=$RUN_ROOT/cache/matplotlib
# same as launcher (SRC swapped); importlog/ only adds an exit-time import logger (sitecustomize)
export PYTHONPATH="$HERE/importlog:$SRC/benchmark_runs:$SRC"
export SMOKE_IMPORT_LOG=$HERE/imports.tsv
: > "$SMOKE_IMPORT_LOG"
mkdir -p "$NUMBA_CACHE_DIR" "$MPLCONFIGDIR" "$RUN_ROOT/data/$DATASET"
cd "$RUN_ROOT"
# launcher layout: data/<ds>/perturb_processed.h5ad = canonical h5ad
ln -sfn "$H5AD" "$RUN_ROOT/data/$DATASET/perturb_processed.h5ad"

echo "== prep (launcher STAGE=prep heredoc, SRC swapped)"
if [[ -s "$RUN_ROOT/data/$DATASET/data_pyg/cell_graphs.pkl" ]]; then echo "prep: cell_graphs.pkl exists, skipping (as the launcher prep stage is run once)"; else
"$PY" - "$RUN_ROOT/data" "$DATASET" "$RESOURCES" "$SRC" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[4] + "/benchmark_runs")
import run_gears_fixed_split_benchmark as G
from gears import PertData
import gears
print("[module] gears ->", gears.__file__, "| runner ->", G.__file__)
root, ds, res = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
G.stage_gears_resources(root, res)
pd_ = PertData(str(root))
pd_.load(data_path=str(root / ds))
cg = root / ds / "data_pyg" / "cell_graphs.pkl"
assert cg.is_file(), cg
print(f"{ds}: {pd_.adata.n_obs} cells x {pd_.adata.n_vars} genes after GO filter; "
      f"{pd_.adata.obs.condition.nunique()} conditions; {cg} {cg.stat().st_size/1e9:.2f} GB")
PY
fi

echo "== split pickle (launcher STAGE=train heredoc, SRC swapped)"
"$PY" - "$SPLIT_JSON" "$SPLIT_PKL" "$SRC" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[3] + "/benchmark_runs")
import run_gears_fixed_split_benchmark as G
G.build_custom_split_pickle(Path(sys.argv[1]), Path(sys.argv[2]))
PY

echo "== train (1 epoch instead of the default 20)"
rm -rf "$RUN_DIR"   # fresh fold dir each attempt
"$PY" -u "$HERE/pathmap_run.py" "$EXP/train_gears_fold.py" \
    --worker-dataset "$DATASET" --worker-fold "$FOLD" \
    --worker-split-pickle "$SPLIT_PKL" --worker-output-dir "$RUN_DIR" \
    --output-root "$RUN_ROOT" --data-root "$RUN_ROOT/data" \
    --gears-resource-dir "$RESOURCES" --cache-root "$RUN_ROOT/cache/$DATASET/fold_$FOLD" \
    --device cuda --skip-de-recompute --epochs 1
test -s "$RUN_DIR/summary.json"

echo "== score"
"$PY" -u "$HERE/pathmap_run.py" "$EXP/score_gears_fold.py" \
    --dataset "$DATASET" --fold "$FOLD" --run-root "$RUN_ROOT" \
    --split-json "$SPLIT_JSON" --h5ad "$H5AD"
test -s "$RUN_DIR/metrics.json"
echo "== done"
