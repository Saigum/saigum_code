# RECOVERED inline command from transcript /home2/saigum/.claude/projects/-scratch-saigum-DistributedscNOT/03a0c672-5b10-4e09-9985-8d32a9784ae4.jsonl at 2026-10-10T12:01:52.608Z (gnode071). Norman TAR DEG re-run after deg_mean X+ctrl fix (values used in table).
# Bash tool command, verbatim:
cd /scratch/saigum/DistributedscNOT/benchmark_runs/missing_metrics_inference_20261010; source ~/envs/gts/bin/activate; CUDA_VISIBLE_DEVICES=2 python -u scripts/tar_deg_mean.py --dataset norman > logs/tar_deg_norman_v2.log 2>&1; echo rc=$?; grep TARDEG logs/tar_deg_norman_v2.log | sed 's/test\/deg_//g' | cut -c1-170
cat > scripts/rescore_gears_norman.py <<'EOF'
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
EOF
python scripts/rescore_gears_norman.py 2>&1 | grep GEARS | sed 's/test\/deg_//g' | cut -c1-170

# ---- recorded output (truncated) ----
# rc=0
# TARDEG norman 0 {'overlap': 5.2105, 'accuracy': 0.9935, 'precision': 0.2605, 'recall': 0.2605, 'f1': 0.2605, 'jaccard': 0.1573, 'true_count': 20.0, 'predicted_count': 20.
# TARDEG norman 1 {'overlap': 4.2, 'accuracy': 0.993, 'precision': 0.21, 'recall': 0.21, 'f1': 0.21, 'jaccard': 0.1218, 'true_count': 20.0, 'predicted_count': 20.0} n 20
# TARDEG norman 2 {'overlap': 4.65, 'accuracy': 0.9932, 'precision': 0.2325, 'recall': 0.2325, 'f1': 0.2325, 'jaccard': 0.1353, 'true_count': 20.0, 'predicted_count': 20.0}
# TARDEG norman 3 {'overlap': 4.381, 'accuracy': 0.9931, 'precision': 0.219, 'recall': 0.219, 'f1': 0.219, 'jaccard': 0.1342, 'true_count': 20.0, 'predicted_count': 20.0} n
# TARDEG norman 4 {'overlap': 5.65, 'accuracy': 0.9937, 'precision': 0.2825, 'recall': 0.2825, 'f1': 0.2825, 'jaccard': 0.1743, 'true_count': 20.0, 'predicted_count': 20.0}
# GEARS 0 {'overlap': 4.0476, 'accuracy': 0.9937, 'precision': 0.2024, 'recall': 0.2024, 'f1': 0.2024, 'jaccard': 0.1177, 'true_count': 20.0, 'predicted_count': 20.0} 21
# GEARS 1 {'overlap': 2.9, 'accuracy': 0.9932, 'precision': 0.145, 'recall': 0.145, 'f1': 0.145, 'jaccard': 0.0831, 'true_count': 20.0, 'predicted_count': 20.0} 20
# GEARS 2 {'overlap': 3.5, 'accuracy': 0.9935, 'precision': 0.175, 'recall': 0.175, 'f1': 0.175, 'jaccard': 0.0986, 'true_count': 20.0, 'predicted_count': 20.0} 20
# GEARS 3 {'overlap': 3.3333, 'accuracy': 0.9934, 'precision': 0.1667, 'recall': 0.1667, 'f1': 0.1667, 'jaccard': 0.0953, 'true_count': 20.0, 'predicted_count': 20.0} 21
# GEARS 4 {'overlap': 4.85, 'accuracy': 0.994, 'precision': 0.2425, 'recall': 0.2425, 'f1': 0.2425, 'jaccard': 0.1449, 'true_count': 20.0, 'predicted_count': 20.0} 20
