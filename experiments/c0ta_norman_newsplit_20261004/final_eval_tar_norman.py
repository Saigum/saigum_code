"""Run fast_retrieval_lab_20260928/final_eval.py for Norman on the new split
(relabelled X+ctrl h5ad + tar_splits/), without editing the lab code."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, "/scratch/saigum/DistributedscNOT/benchmark_runs/fast_retrieval_lab_20260928")
import build_cache  # noqa: E402

build_cache.H5AD["norman"] = HERE / "data/norman_xctrl_relabelled.h5ad"
build_cache.SPLITS = HERE / "tar_splits"
import final_eval  # noqa: E402

final_eval.SPLITS = build_cache.SPLITS

if __name__ == "__main__":
    sys.argv = [sys.argv[0], "--dataset", "norman", *sys.argv[1:]]
    final_eval.main()
