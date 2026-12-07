"""Thin wrapper: run src/TxPert/scripts/setup_txpert_fixed_splits.py unchanged, only redirecting its
hard-coded module constant SOURCE_DATA_ROOT (/scratch/saigum/DistributedscNOT/datasets, absent on gnode074)
to /scratch/saigum_code/data/datasets. Split root is passed via its own --split-root CLI flag."""
import importlib.util, sys
from pathlib import Path
SCRIPT = Path("/scratch/saigum_code/src/TxPert/scripts/setup_txpert_fixed_splits.py")
spec = importlib.util.spec_from_file_location("setup_txpert_fixed_splits", SCRIPT)
mod = importlib.util.module_from_spec(spec)
sys.argv = [str(SCRIPT)] + sys.argv[1:]
spec.loader.exec_module(mod)
mod.SOURCE_DATA_ROOT = Path("/scratch/saigum_code/data/datasets")
print("setup module file:", mod.__file__, "SOURCE_DATA_ROOT ->", mod.SOURCE_DATA_ROOT, flush=True)
raise SystemExit(mod.main())
