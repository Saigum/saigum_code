"""Thin wrapper for the recovered 2026-10-10 scorer
recovered/scratch/saigum/DistributedscNOT/benchmark_runs/sclambda_inference_20261010/scripts/sclambda_infer_score.py.
It hard-codes SCLAMBDA_REPO = ~/ada_ws/scLAMBDA (+ SCORER inside it) and DIST_REPO = /scratch/saigum/DistributedscNOT
(absent on gnode074). We load it unchanged by path and redirect only those three module constants to the
/scratch/saigum_code copies, then call its main(). The original ran with `python -I` (no script dir / PYTHONPATH on
sys.path); this wrapper adds nothing else to sys.path, so imports resolve only via the scorer's own inserts."""
import importlib.util, sys
from pathlib import Path
SCRIPT = Path("/scratch/saigum_code/recovered/scratch/saigum/DistributedscNOT/benchmark_runs/sclambda_inference_20261010/scripts/sclambda_infer_score.py")
spec = importlib.util.spec_from_file_location("sclambda_infer_score", SCRIPT)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
mod.SCLAMBDA_REPO = Path("/scratch/saigum_code/src/scLAMBDA_ada_ws")
mod.SCORER = mod.SCLAMBDA_REPO / "scripts" / "evaluate_prediction_artifact_lowmem.py"
mod.DIST_REPO = Path("/scratch/saigum_code/src/DistributedscNOT_finish4_infer")
print("infer_score:", mod.__file__, "SCLAMBDA_REPO->", mod.SCLAMBDA_REPO, "DIST_REPO->", mod.DIST_REPO, flush=True)
sys.argv = [str(SCRIPT)] + sys.argv[1:]
raise SystemExit(mod.main())
