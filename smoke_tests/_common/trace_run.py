"""Thin smoke-test wrapper: run an original script unchanged (via runpy) and, at exit,
print __file__ of every loaded module that is not stdlib, so we can see where imports resolve.
Usage: python trace_run.py <script.py> [args...]   (cwd is left as the caller set it)
Optional env TRACE_PRE: python code exec'd before the script runs (used only to set module constants)."""
import atexit, os, runpy, sys, sysconfig
script = os.path.abspath(sys.argv[1])
sys.argv = [script] + sys.argv[2:]
sys.path.insert(0, os.path.dirname(script))
STD = sysconfig.get_paths()["stdlib"]
def _report():
    rows = []
    for name, m in list(sys.modules.items()):
        f = getattr(m, "__file__", None)
        if not f or f.startswith(STD) and "site-packages" not in f:
            continue
        top = name.split(".")[0]
        if "site-packages" in f and "." in name:
            continue  # only top-level packages from site-packages
        rows.append((name, os.path.realpath(f)))
    print("=== TRACE_IMPORTS (module -> realpath) ===", flush=True)
    for n, f in sorted(rows, key=lambda r: ("site-packages" in r[1], r[0])):
        print(f"TRACE {n} -> {f}", flush=True)
    print(f"TRACE __main__ -> {script}", flush=True)
atexit.register(_report)
if os.environ.get("TRACE_PRE"):
    exec(os.environ["TRACE_PRE"])
runpy.run_path(script, run_name="__main__")
