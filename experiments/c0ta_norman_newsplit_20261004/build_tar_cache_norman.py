"""Build TAR pipeline caches for Norman on the new split (norman/fold_k.json).

Wraps fast_retrieval_lab_20260928/build_cache.py without editing it: points the
Norman h5ad at the X+ctrl relabelled copy and SPLITS at tar_splits/ (symlinks
to this run root's relabelled splits). Writes cache/norman_fold{k}.npz in the
lab, so TAR's Norman caches/preds correspond to this new split.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, "/scratch/saigum/DistributedscNOT/benchmark_runs/fast_retrieval_lab_20260928")
import build_cache  # noqa: E402

build_cache.H5AD["norman"] = HERE / "data/norman_xctrl_relabelled.h5ad"
build_cache.SPLITS = HERE / "tar_splits"

if __name__ == "__main__":
    sys.argv = [sys.argv[0], "--dataset", "norman", *sys.argv[1:]]
    build_cache.main()
