#!/bin/bash
# Thin wrapper used as "python" for src/TxPert/main.py (also passed as --python-bin to the eval script).
# src/TxPert/gspp/constants.py hard-codes DATA_DIR = <src/TxPert>/data, which lacks master_gene_set_sorted.csv,
# gears_gene_set.csv, pharos_mean_rank.csv and graphs/. We redirect the module constant (before gspp.data.* import)
# to /scratch/saigum_code/data/txpert_data (symlinks to the on-node files). No source file is modified.
export PYTHONDONTWRITEBYTECODE=1
export TRACE_PRE='import sys; sys.path.insert(0, "/scratch/saigum_code/src/TxPert"); from pathlib import Path; import gspp.constants as _c; _c.DATA_DIR = Path("/scratch/saigum_code/data/txpert_data"); print("TXPERT DATA_DIR ->", _c.DATA_DIR, "| gspp.constants ->", _c.__file__, flush=True)'
exec /home2/saigum/envs/gts/bin/python /scratch/saigum_code/smoke_tests/_common/trace_run.py "$@"
