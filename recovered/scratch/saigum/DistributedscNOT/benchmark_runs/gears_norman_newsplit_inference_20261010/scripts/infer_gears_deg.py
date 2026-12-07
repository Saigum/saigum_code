# RECOVERED from transcript /home2/saigum/.claude/projects/-scratch-saigum-DistributedscNOT/03a0c672-5b10-4e09-9985-8d32a9784ae4/subagents/agent-a6fb57f7c0a0861af.jsonl at 2026-10-10T11:34:22.758Z; original path /scratch/saigum/DistributedscNOT/benchmark_runs/gears_norman_newsplit_inference_20261010/scripts/infer_gears_deg.py on gnode071; history replayed in order: heredoc-cat@2026-10-10T11:34:22.758Z; python-patch@2026-10-10T11:36:43.081Z; may differ from final version if later edited outside the transcripts. 
"""Inference-only GEARS Norman new-split DEG recovery (no training).

Reproduces run_gears_fixed_split_benchmark.run_gears_fold up to evaluate(), but
loads the saved model instead of training. Copied inputs only.
"""
import argparse, json, os, pickle, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, "/scratch/saigum/DistributedscNOT/benchmark_runs/missing_metrics_inference_20261010/scripts")
from deg_mean import truth_sets, score_conditions, _strip  # noqa
from gears import GEARS, PertData
# Env compat shim (pandas 2.3/scipy 1.15): GEARS.__init__ indexes a sparse X with a
# boolean pandas Series (only used for ctrl_expression, not by evaluate()).
import scipy.sparse._index as _spi
_orig_getitem = _spi.IndexMixin.__getitem__
def _getitem(self, key):
    if isinstance(key, pd.Series):
        key = key.to_numpy()
    return _orig_getitem(self, key)
_spi.IndexMixin.__getitem__ = _getitem
from gears.inference import evaluate, compute_metrics, deeper_analysis

ap = argparse.ArgumentParser()
ap.add_argument("--fold", type=int, required=True)
ap.add_argument("--device", default="cuda")
a = ap.parse_args()
np.random.seed(0); torch.manual_seed(0)

data_root = R / "gears_data"
for name in ["gene2go_all.pkl", "essential_all_data_pert_genes.pkl", "go_essential_all"]:
    t = data_root / name
    if not t.exists():
        t.symlink_to(R / "inputs" / "gears_data" / name)
fold_dir = R / "inputs" / "runs" / "norman" / "gears" / f"fold_{a.fold}"
out = R / "outputs" / f"fold_{a.fold}"; out.mkdir(parents=True, exist_ok=True)

pd_ = PertData(str(data_root))
pd_.load(data_path=str(data_root / "norman_gears_de"))
pd_.prepare_split(split="custom", split_dict_path=str(fold_dir / "gears_filtered_split.pkl"))
pd_.get_dataloader(batch_size=32, test_batch_size=128)
m = GEARS(pd_, device=a.device)
m.load_pretrained(str(fold_dir / "model"))
cfg = m.config
res = evaluate(m.dataloader["test_loader"], m.model, cfg["uncertainty"], m.device)
overall, per_pert = compute_metrics(res)
deeper = deeper_analysis(pd_.adata, res)

# sanity vs saved per_pert_deeper_metrics / per_pert_metrics
old_deep = pd.read_csv(fold_dir / "per_pert_deeper_metrics.csv").set_index("perturbation")
old_pp = pd.read_csv(fold_dir / "per_pert_metrics.csv").set_index("perturbation")
new_deep = pd.DataFrame(deeper).T; new_pp = pd.DataFrame(per_pert).T
san = {}
for col in ["frac_correct_direction_all", "frac_correct_direction_20"]:
    san[col] = {"new": float(new_deep[col].mean()), "old": float(old_deep[col].mean()),
                "max_abs_perpert_diff": float((new_deep[col] - old_deep.loc[new_deep.index, col]).abs().max())}
for col in ["mse", "mse_de", "pearson_delta", "pearson_de_delta"]:
    if col in new_pp and col in old_pp:
        san[col] = {"new": float(new_pp[col].mean()), "old": float(old_pp[col].mean()),
                    "max_abs_perpert_diff": float((new_pp[col] - old_pp.loc[new_pp.index, col]).abs().max())}
san["overall_mse_new"] = float(overall["mse"])
san["sets_equal"] = sorted(new_deep.index) == sorted(old_deep.index)

# mean-based DEG
ad = pd_.adata
X = ad.X
ctrl_idx = np.where(ad.obs["condition"].astype(str).values == "ctrl")[0]
ctrl_mean = np.asarray(X[ctrl_idx].mean(axis=0)).ravel()
pred_means = {p: res["pred"][res["pert_cat"] == p].mean(axis=0) for p in np.unique(res["pert_cat"])}
truth = truth_sets(ad)
agg, rows = score_conditions(pred_means, ctrl_mean, truth, ad.n_vars)
missing = [p for p in pred_means if not truth.get(_strip(p))]
agg.update({"fold": a.fold, "n_test_conditions_predicted": len(pred_means),
            "n_test_cells": int(len(res["pert_cat"])), "conditions_without_truth": missing,
            "n_ctrl_cells": int(len(ctrl_idx)), "n_vars": int(ad.n_vars),
            "sanity": san, "dropped_conditions": json.load(open(fold_dir / "gears_dropped_conditions.json"))})
pd.DataFrame(rows).T.rename_axis("perturbation").to_csv(out / "per_condition_deg.csv")
np.savez_compressed(out / "pred_means.npz", conds=np.array(list(pred_means)), pred=np.stack(list(pred_means.values())), ctrl_mean=ctrl_mean)
json.dump(agg, open(out / "summary.json", "w"), indent=2, default=float)
print(json.dumps(agg, indent=2, default=float))
