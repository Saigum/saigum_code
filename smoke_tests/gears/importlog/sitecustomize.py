# Smoke-test helper (not part of the original code). Put this dir on PYTHONPATH:
# at interpreter exit it appends, for every loaded module whose file is outside the
# Python env, "pid argv0 module file" to $SMOKE_IMPORT_LOG. Key packages are always logged.
import atexit, os, sys

def _dump():
    path = os.environ.get("SMOKE_IMPORT_LOG")
    if not path:
        return
    key = ("state", "gears", "torch", "lightning", "scanpy", "anndata", "cell_eval", "torch_geometric")
    rows = []
    for name, mod in list(sys.modules.items()):
        f = getattr(mod, "__file__", None)
        if not f:
            continue
        top = name.split(".")[0]
        if "/envs/gts/" not in f or (top in key and "." not in name) or name == "__main__":
            rows.append(f"{os.getpid()}\t{' '.join(sys.argv[:3])[:120]}\t{name}\t{os.path.realpath(f)}\n")
    with open(path, "a") as h:
        h.writelines(sorted(rows))

atexit.register(_dump)
