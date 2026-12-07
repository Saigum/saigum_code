# RECOVERED from transcript /home2/saigum/.claude/projects/-scratch-saigum-DistributedscNOT/03a0c672-5b10-4e09-9985-8d32a9784ae4.jsonl at 2026-10-10T12:01:52.608Z; original path /scratch/saigum/DistributedscNOT/benchmark_runs/missing_metrics_inference_20261010/scripts/rescore_gears_norman.py on gnode071; history replayed in order: heredoc-cat@2026-10-10T12:01:52.608Z; may differ from final version if later edited outside the transcripts. 
"""Rescore GEARS Norman DEG from its saved pred_means.npz with the unified truth (deg_mean.truth_sets on the relabelled h5ad, X+ctrl key wins)."""
import json, sys
from pathlib import Path
import numpy as np, anndata as ad
sys.path.insert(0, str(Path(__file__).resolve().parent)); import deg_mean
G = Path("/scratch/saigum/DistributedscNOT/benchmark_runs/gears_norman_newsplit_inference_20261010/outputs")
r = ad.read_h5ad("/scratch/saigum/DistributedscNOT/benchmark_runs/c0_target_aligned_norman_newsplit_20261004/data/norman_xctrl_relabelled.h5ad", backed="r")
g = ad.read_h5ad("/scratch/saigum/DistributedscNOT/benchmark_runs/gears_norman_newsplit_inference_20261010/gears_data/norman_gears_de/perturb_processed.h5ad", backed="r")
assert list(r.var_names) == list(g.var_names)
truth = deg_mean.truth_sets(r)
out = Path(__file__).resolve().parent.parent / "out/gears/norman"; out.mkdir(parents=True, exist_ok=True)
for k in range(5):
    z = np.load(G / f"fold_{k}/pred_means.npz", allow_pickle=True)
    pm = {str(c): m for c, m in zip(z["conds"], z["pred"])}
    agg, per = deg_mean.score_conditions(pm, z["ctrl_mean"], truth, r.n_vars)
    json.dump({**agg, "n_conditions": len(pm), "source": str(G / f"fold_{k}/pred_means.npz"), "per_condition": per}, open(out / f"fold_{k}.json", "w"), indent=1)
    print("GEARS", k, {kk: round(v, 4) for kk, v in agg.items() if isinstance(v, float)}, len(pm))
