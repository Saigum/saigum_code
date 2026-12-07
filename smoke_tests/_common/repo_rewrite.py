"""Smoke-test helper (no code under /scratch/saigum_code is edited).

The TAR / lab scripts hard-code REPO = Path("/scratch/saigum/DistributedscNOT"), which does not exist on
gnode074, and chdir/sys.path into it at import time, so a constant cannot be set after import.
load_rewritten(name, path) reads the ORIGINAL file, replaces only the literal string
'/scratch/saigum/DistributedscNOT' by SHADOW_REPO (a directory of symlinks into /scratch/saigum_code, see
make_shadow_tar.sh), compiles it under its original filename and registers it in sys.modules.
No other byte of the source is changed; sha256 of the on-disk file is what check_hashes.py reports."""
import importlib.util, os, sys, types
OLD = "/scratch/saigum/DistributedscNOT"
SHADOW_REPO = os.environ["SHADOW_REPO"]
def load_rewritten(name, path, run_as_main=False):
    src = open(path).read()
    n = src.count(OLD)
    src = src.replace(OLD, SHADOW_REPO)
    mod = types.ModuleType("__main__" if run_as_main else name)
    mod.__file__ = path
    if not run_as_main:
        sys.modules[name] = mod
    print(f"[repo_rewrite] {name}: {path} ({n} literal(s) -> {SHADOW_REPO})", flush=True)
    exec(compile(src, path, "exec"), mod.__dict__)
    return mod
