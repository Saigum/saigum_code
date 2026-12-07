"""Thin wrapper for the recovered 2026-09-13 scLAMBDA DE-only recompute
recovered/scratch/saigum/scLAMBDA/scripts/evaluate_sclambda_de_metrics_only.py.
Inside main() it hard-codes sclambda_repo = /scratch/saigum/scLAMBDA and distributed_root = /scratch/saigum/DistributedscNOT
(neither exists on gnode074) and puts them on sys.path. Both are local variables, so they cannot be patched after import.
This wrapper reads the file, replaces only those two literal strings, compiles it under its original filename and runs it
as __main__. No other byte changes; the on-disk sha256 is what code_identity.md reports.
  /scratch/saigum/scLAMBDA        -> /scratch/saigum_code/src/scLAMBDA (bundle copy of gnode071 /scratch/saigum/scLAMBDA)
  /scratch/saigum/DistributedscNOT -> smoke_tests/sclambda_de_only/shim_dscnot_20260913 (09-13 build_condition_to_de_idx rebuilt
                                      from the codex transcript; every surviving evaluate_saved_txpert_checkpoints.py, incl. d44cb8 in
                                      src/DistributedscNOT, lacks the `single_gene` kw and fails with TypeError — see RESULT.md)"""
import sys
SCRIPT = "/scratch/saigum_code/recovered/scratch/saigum/scLAMBDA/scripts/evaluate_sclambda_de_metrics_only.py"
MAP = {"/scratch/saigum/scLAMBDA": "/scratch/saigum_code/src/scLAMBDA",
       "/scratch/saigum/DistributedscNOT": "/scratch/saigum_code/smoke_tests/sclambda_de_only/shim_dscnot_20260913"}
src = open(SCRIPT).read()
for old, new in MAP.items():
    print(f"[path_rewrite] {old} -> {new} ({src.count(old)} literal(s))", flush=True)
    src = src.replace(old, new)
sys.argv = [SCRIPT] + sys.argv[1:]
g = {"__name__": "__main__", "__file__": SCRIPT}
exec(compile(src, SCRIPT, "exec"), g)
