# RECOVERED from transcript /home2/saigum/.claude/projects/-scratch-saigum-DistributedscNOT/03a0c672-5b10-4e09-9985-8d32a9784ae4.jsonl at 2026-10-10T12:03:39.078Z; original path /scratch/saigum/DistributedscNOT/benchmark_runs/missing_metrics_inference_20261010/scripts/rescore_native_deg.py on gnode071; history replayed in order: heredoc-cat@2026-10-10T12:03:39.078Z; may differ from final version if later edited outside the transcripts. VERIFIED identical to .../scripts/rescore_native_deg.py.orig_gnode071 in /scratch/finish/4_otgenepert_deg_replogle/code/DistributedscNOT_original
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
