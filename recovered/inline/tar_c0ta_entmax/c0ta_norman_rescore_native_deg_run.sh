# RECOVERED inline command from transcript /home2/saigum/.claude/projects/-scratch-saigum-DistributedscNOT/03a0c672-5b10-4e09-9985-8d32a9784ae4.jsonl at 2026-10-10T12:03:39.078Z (gnode071). Created rescore_native_deg.py (exists on this node) and ran it on C0-TA Norman folds (v2 DEG used in table).
# Bash tool command, verbatim:
cd /scratch/saigum/DistributedscNOT/benchmark_runs/missing_metrics_inference_20261010; cat > scripts/rescore_native_deg.py <<'EOF'
"""Recompute native-scope DEG from a ckpt_infer fold dir (config.yaml + pred_means.npz) with the current deg_mean
truth rule; same condition set / control mean as ckpt_infer.py. Writes deg_mean_based_v2.json next to the original."""
import json, sys
from pathlib import Path
import numpy as np, yaml, anndata as ad
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, "/scratch/saigum/DistributedscNOT/benchmark_runs")
import deg_mean
import evaluate_saved_txpert_checkpoints as TX
cache = {}
for od in map(Path, sys.argv[2:]):
    ds = sys.argv[1]
    cfg = yaml.safe_load(open(od / "config.yaml")); z = np.load(od / "pred_means.npz", allow_pickle=True)
    cap = {str(c): m for c, m in zip(z["conds"], z["means"])}
    h = cfg["data"]["h5ad_path"]
    if h not in cache: cache[h] = ad.read_h5ad(h)
    ev, feat = TX.align_feature_space(cache[h], z["means"].shape[1], ds)
    assert ev.n_vars == z["means"].shape[1]
    obs = ev.obs["condition"].astype(str).to_numpy(); ctrl = np.asarray(ev.X[obs == "ctrl"].mean(0)).reshape(-1)
    sp = json.load(open(cfg["data"]["split_json_path"])); test = {deg_mean._strip(c) for c in sp["test_conds"]}
    measured = set(ev.var_names.astype(str)) | (set(ev.var["gene_name"].astype(str)) if "gene_name" in ev.var else set())
    conds = sorted(c for c in cap if deg_mean._strip(c) in test and c.split("+")[0] in measured)
    agg, per = deg_mean.score_conditions({c: cap[c] for c in conds}, ctrl, deg_mean.truth_sets(ev), ev.n_vars)
    json.dump({**agg, "n_conditions": len(conds), "n_test_conditions_split": len(test), "feature_space": feat, "per_condition": per},
              open(od / "deg_mean_based_v2.json", "w"), indent=1)
    print("V2", od, {k: round(v, 4) for k, v in agg.items() if isinstance(v, float)}, len(conds), flush=True)
EOF
source ~/envs/gts/bin/activate; python scripts/rescore_native_deg.py norman out/c0ta/norman/fold_{0,1,2,3,4} 2>&1 | grep V2 | sed 's/test\/deg_//g' | cut -c1-200; for k in 0 1 2 3 4; do python -c "import json;d=json.load(open('out/c0ta/norman/fold_$k/deg_mean_based.json'));print($k,round(d['test/deg_overlap'],3),d['n_conditions'],d.get('repro_check',{}).get('test/mse'))"; done

# ---- recorded output (truncated) ----
# V2 out/c0ta/norman/fold_0 {'overlap': 5.2632, 'accuracy': 0.9935, 'precision': 0.2632, 'recall': 0.2632, 'f1': 0.2632, 'jaccard': 0.1579, 'true_count': 20.0, 'predicted_count': 20.0} 19
# V2 out/c0ta/norman/fold_1 {'overlap': 4.5, 'accuracy': 0.9932, 'precision': 0.225, 'recall': 0.225, 'f1': 0.225, 'jaccard': 0.1354, 'true_count': 20.0, 'predicted_count': 20.0} 20
# V2 out/c0ta/norman/fold_2 {'overlap': 4.65, 'accuracy': 0.9932, 'precision': 0.2325, 'recall': 0.2325, 'f1': 0.2325, 'jaccard': 0.1384, 'true_count': 20.0, 'predicted_count': 20.0} 20
# V2 out/c0ta/norman/fold_3 {'overlap': 4.6667, 'accuracy': 0.9932, 'precision': 0.2333, 'recall': 0.2333, 'f1': 0.2333, 'jaccard': 0.1396, 'true_count': 20.0, 'predicted_count': 20.0} 21
# V2 out/c0ta/norman/fold_4 {'overlap': 5.0, 'accuracy': 0.9934, 'precision': 0.25, 'recall': 0.25, 'f1': 0.25, 'jaccard': 0.1484, 'true_count': 20.0, 'predicted_count': 20.0} 20
# 0 5.0 19 [0.004646731494607306, 0.0046627377466249625]
# 1 4.35 20 [0.007829209422925486, 0.007848073556669988]
# 2 4.7 20 [0.00396029650582932, 0.003923402368673124]
# 3 4.905 21 [0.3491272008035421, 0.34912285851203795]
# 4 5.0 20 [0.0046598777873441575, 0.004620268702274189]
