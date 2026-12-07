"""Smoke-test wrapper (not original code). Runs an original script UNCHANGED on disk, but with the
hard-coded original absolute paths in its source text mapped to their /scratch/saigum_code copies,
so it imports the consolidated code instead of /scratch/saigum or /scratch/finish:
    /scratch/saigum/source/DistributedscNOT  -> /scratch/saigum_code/src/DistributedscNOT_saigum_source
    /scratch/finish/4_otgenepert_deg_replogle/code/DistributedscNOT_original
                                             -> /scratch/saigum_code/src/DistributedscNOT_finish4_infer
Usage: python pathmap_run.py <script.py> [args...]
Also prints __file__ of the key modules at exit.
"""
import atexit, sys
MAP = [
    ("/scratch/saigum/source/DistributedscNOT", "/scratch/saigum_code/src/DistributedscNOT_saigum_source"),
    ("/scratch/finish/4_otgenepert_deg_replogle/code/DistributedscNOT_original",
     "/scratch/saigum_code/src/DistributedscNOT_finish4_infer"),
]
script = sys.argv[1]
src = open(script).read()
for old, new in MAP:
    n = src.count(old)
    if n:
        print(f"[pathmap] {script}: {old} -> {new} ({n}x)", flush=True)
    src = src.replace(old, new)
sys.argv = sys.argv[1:]

def _report():
    for name in ("gears", "gears.gears", "gears.inference", "gears.pertdata", "run_gears_fixed_split_benchmark",
                 "benchmark_runs.otgenepert_benchmark_common", "evaluate_saved_txpert_checkpoints", "deg_mean",
                 "torch", "torch_geometric"):
        m = sys.modules.get(name)
        print(f"[module] {name} -> {getattr(m, '__file__', None) if m else 'not loaded'}", flush=True)
atexit.register(_report)
g = {"__name__": "__main__", "__file__": script, "__builtins__": __builtins__}
exec(compile(src, script, "exec"), g)
