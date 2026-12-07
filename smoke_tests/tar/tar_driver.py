"""Thin driver for the TAR smoke test. Runs the ORIGINAL scripts unchanged except that the hard-coded literal
'/scratch/saigum/DistributedscNOT' is pointed at $SHADOW_REPO (see _common/repo_rewrite.py), and module-level output
constants that are derived from Path(__file__).resolve() (which would land inside /scratch/saigum_code) are re-pointed
at the shadow REPO before main() runs.
usage: tar_driver.py <step> [script args...]   step in: build_cache build_cache_all run_tar final_eval tar_extra tar_mean tar_deg"""
import os, sys
from pathlib import Path
sys.path.insert(0, "/scratch/saigum_code/smoke_tests/_common")
from repo_rewrite import load_rewritten, SHADOW_REPO
SC = "/scratch/saigum_code"
EXP = f"{SC}/experiments/tar_fast_retrieval_lab_20260928"
REC = f"{SC}/recovered/scratch/saigum/DistributedscNOT/benchmark_runs"
SH = Path(SHADOW_REPO)
LAB = SH / "benchmark_runs/fast_retrieval_lab_20260928"
step, args = sys.argv[1], sys.argv[2:]
sys.argv = [step] + args
sys.path.insert(0, EXP)  # tar.py / lab.py / methods.py (plain imports, no hard-coded paths)

def lab_mods():
    import lab
    lab.CACHE = LAB / "cache"; lab.ROOT = LAB
    print("[driver] lab.CACHE ->", lab.CACHE, flush=True)
    return lab

if step == "build_cache":
    bc = load_rewritten("build_cache", f"{EXP}/build_cache.py"); bc.main()
elif step == "build_cache_all":
    load_rewritten("build_cache", f"{EXP}/build_cache.py")
    load_rewritten("build_cache_all", f"{EXP}/build_cache_all.py").main()
elif step == "run_tar":
    lab_mods()
    import run_tar
    run_tar.ROOT = LAB; run_tar.CACHE = LAB / "cache"
    run_tar.main()
elif step == "final_eval":
    load_rewritten("build_cache", f"{EXP}/build_cache.py")
    load_rewritten("final_eval", f"{EXP}/final_eval.py").main()
else:
    load_rewritten("build_cache", f"{EXP}/build_cache.py")
    load_rewritten("final_eval", f"{EXP}/final_eval.py")
    T = load_rewritten("tar_extra_metrics", f"{REC}/tar_missing_metrics_20261010/tar_extra_metrics.py")
    T.OUT = SH / "benchmark_runs/tar_missing_metrics_20261010/out"
    if step == "tar_extra":
        T.main()
    elif step == "tar_mean":
        load_rewritten("tar_mean_metrics", f"{REC}/missing_metrics_inference_20261010/scripts/tar_mean_metrics.py", run_as_main=True)
    elif step == "tar_deg":
        sys.path.insert(0, f"{REC}/missing_metrics_inference_20261010/scripts")
        D = load_rewritten("tar_deg_mean", f"{REC}/missing_metrics_inference_20261010/scripts/tar_deg_mean.py")
        D.OUT = SH / "benchmark_runs/missing_metrics_inference_20261010/out/tar"
        D.main()
        print("[driver] deg_mean lowmem evaluator loaded from", sys.modules["deg_mean"]._spec.origin, flush=True)
