# RECOVERED from transcript /home2/saigum/.claude/projects/-scratch-saigum-DistributedscNOT/03a0c672-5b10-4e09-9985-8d32a9784ae4/subagents/agent-a4aa9423e32b734bd.jsonl at 2026-10-10T12:00:05.490Z; original path /scratch/saigum/DistributedscNOT/benchmark_runs/txpert_norman_newsplit_eval_20261010/deg_mean_scoring.py on gnode071; history replayed in order: heredoc-cat@2026-10-10T12:00:05.490Z; may differ from final version if later edited outside the transcripts. 
"""Save per-fold predicted means + control mean (pred_means/fold_k.npz) and score mean-based DEG
with missing_metrics_inference_20261010/scripts/deg_mean.py (X+ctrl DE key wins)."""
import json, pickle, sys
from collections import defaultdict
from pathlib import Path
import numpy as np, anndata as ad

R = Path("/scratch/saigum/DistributedscNOT/benchmark_runs/txpert_norman_newsplit_eval_20261010")
sys.path.insert(0, "/scratch/saigum/DistributedscNOT/benchmark_runs/missing_metrics_inference_20261010/scripts")
import deg_mean

H = "/scratch/saigum/DistributedscNOT/benchmark_runs/c0_target_aligned_norman_newsplit_20261004/data/norman_xctrl_relabelled.h5ad"
a = ad.read_h5ad(H, backed="r")
orig = ad.read_h5ad("/scratch/saigum/DistributedscNOT/datasets/norman/norman/perturb_processed_embeddings.h5ad", backed="r")
assert list(a.var_names) == list(orig.var_names)
ctrl_idx = np.flatnonzero(a.obs["condition"].astype(str).to_numpy() == "ctrl")
X = a.X
ctrl_sum = np.zeros(a.n_vars)
for s in range(0, len(ctrl_idx), 1024):
    b = X[ctrl_idx[s:s + 1024]]
    b = b.toarray() if hasattr(b, "toarray") else np.asarray(b)
    ctrl_sum += b.sum(0, dtype=np.float64)
ctrl_mean = (ctrl_sum / len(ctrl_idx)).astype(np.float32)
truth = deg_mean.truth_sets(a)
(R / "pred_means").mkdir(exist_ok=True)
out = {"h5ad_truth_and_ctrl": H, "n_ctrl_cells": int(len(ctrl_idx)), "folds": {}}
for k in range(5):
    p = pickle.load(open(R / f"predictions/norman/fold_{k}/test_results.pkl", "rb"))
    outp = np.asarray(p["output"], dtype=np.float32)
    assert outp.shape[1] == a.n_vars
    rows = defaultdict(list)
    for i, n in enumerate(p["pert_cond_names"]):
        c = str(n).split("_")[1]
        if c != "ctrl":
            rows[c].append(i)
    conds = sorted(rows)
    means = np.stack([outp[rows[c]].mean(0, dtype=np.float64) for c in conds]).astype(np.float32)
    np.savez(R / f"pred_means/fold_{k}.npz", conds=np.array(conds), means=means, ctrl_mean=ctrl_mean,
             var_names=np.array(list(map(str, a.var_names))))
    test = set(json.load(open(f"/scratch/saigum/DistributedscNOT/norman/fold_{k}.json"))["test_conds"]) - {"ctrl"}
    agg, per = deg_mean.score_conditions(dict(zip(conds, means)), ctrl_mean, truth, a.n_vars)
    agg["test/n_test_conditions"] = len(test)
    agg["test/n_predicted_conditions"] = len(conds)
    agg["unscored_test_conditions"] = sorted(c for c in test if c not in per)
    out["folds"][k] = agg
    (R / "deg_mean" / f"fold_{k}").mkdir(parents=True, exist_ok=True)
    json.dump({"aggregate": agg, "per_condition": per}, open(R / f"deg_mean/fold_{k}/metrics.json", "w"), indent=1)
    print(k, json.dumps(agg))
keys = [k for k in deg_mean.DEG_KEYS] + ["test/deg_scored_conditions"]
out["summary"] = {m: {"mean": float(np.mean([out["folds"][k][m] for k in range(5)])),
                      "std": float(np.std([out["folds"][k][m] for k in range(5)]))} for m in keys}
json.dump(out, open(R / "deg_mean/summary.json", "w"), indent=1)
print(json.dumps(out["summary"], indent=1))
