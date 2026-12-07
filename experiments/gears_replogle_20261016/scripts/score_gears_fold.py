"""Score a trained GEARS Replogle fold with the table's TxPert-convention metrics.

Reloads <run_dir>/model with the fold's filtered split, predicts every test
cell (GEARS pairs each test cell with a cached control cell), and scores the
per-condition predicted cells exactly as rescore_c0_txpert_convention.txpert_score
does for OTGenePert/C0 (raw h5ad, all control cells, rank_genes_groups_cov_all
top-20 DE genes), plus mean-based DEG with deg_mean.py.

Writes to <run_dir>: metrics.json (table keys), pred_means.npz,
deg_per_condition.json. Nothing outside <run_dir> is written.
"""
import argparse
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path

import anndata as ad
import numpy as np
import torch

# Same GEARS fork that trained the model (read-only).
sys.path.insert(0, "/scratch/saigum/source/DistributedscNOT/benchmark_runs")
from gears import GEARS, PertData  # noqa: E402
from gears.inference import evaluate  # noqa: E402

INFER = Path("/scratch/finish/4_otgenepert_deg_replogle/code/DistributedscNOT_original/benchmark_runs")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TX = _load("evaluate_saved_txpert_checkpoints", INFER / "evaluate_saved_txpert_checkpoints.py")
DM = _load("deg_mean", INFER / "missing_metrics_inference_20261010/scripts/deg_mean.py")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--fold", type=int, required=True)
    p.add_argument("--run-root", type=Path, required=True)
    p.add_argument("--split-json", type=Path, required=True)
    p.add_argument("--h5ad", type=Path, required=True)
    a = p.parse_args()

    rd = a.run_root / "runs" / a.dataset / "gears" / f"fold_{a.fold}"
    torch.manual_seed(a.fold)
    pert_data = PertData(str(a.run_root / "data"))
    pert_data.load(data_path=str(a.run_root / "data" / a.dataset))
    pert_data.prepare_split(split="custom", split_dict_path=str(rd / "gears_filtered_split.pkl"))
    pert_data.get_dataloader(batch_size=32, test_batch_size=128)
    model = GEARS(pert_data, device="cuda" if torch.cuda.is_available() else "cpu")
    model.load_pretrained(str(rd / "model"))
    res = evaluate(model.dataloader["test_loader"], model.best_model, model.config["uncertainty"], model.device)

    cells = defaultdict(list)
    for c, row in zip(res["pert_cat"], res["pred"]):
        cells[str(c)].append(row)
    preds_all = {c: np.stack(v).astype(np.float32) for c, v in cells.items()}
    n_vars = next(iter(preds_all.values())).shape[1]

    full = ad.read_h5ad(a.h5ad)
    eval_adata, feat = TX.align_feature_space(full, n_vars, a.dataset)
    if eval_adata.n_vars != n_vars:
        raise ValueError(f"feature mismatch {eval_adata.n_vars} vs {n_vars}")
    test_adata = TX.build_test_adata(eval_adata, a.split_json)
    cond2de = TX.build_condition_to_de_idx(test_adata)
    held = TX.condition_set_from_split(a.split_json)
    extra = sorted(set(preds_all) - held)
    if extra:
        raise ValueError(f"predicted conditions outside the split's test set: {extra[:10]}")
    conds = sorted(c for c in preds_all if TX.valid_de_gene_indices(cond2de.get(c, []), test_adata.n_vars).size == 20)

    preds = {i: [torch.from_numpy(r) for r in preds_all[c]] for i, c in enumerate(conds)}
    idx2pert = dict(enumerate(conds))
    mse = TX.mean_aggregated_pseudobulk_mse_exact(preds, test_adata, cond2de, idx2pert)
    flip = TX.sign_flip_exact(preds, test_adata, cond2de, idx2pert)
    pcc = TX.pseudobulk_pearson_exact(preds, test_adata, idx2pert, cond2de)
    dpcc = TX.pseudobulk_delta_pearson_exact(preds, test_adata, idx2pert, cond2de)
    dist = TX.distribution_metrics_exact(preds, test_adata, idx2pert, seed=a.fold)

    obs = eval_adata.obs["condition"].astype(str).to_numpy()
    ctrl_mean = np.asarray(eval_adata.X[obs == "ctrl"].mean(0)).reshape(-1)
    means = {c: preds_all[c].mean(0) for c in conds}
    deg, deg_rows = DM.score_conditions(means, ctrl_mean, DM.truth_sets(eval_adata), eval_adata.n_vars)

    dropped = json.load(open(rd / "gears_dropped_conditions.json"))
    m = {
        "dataset": a.dataset, "model": "gears", "fold": a.fold,
        "test/mse": mse["pertwide_mse"], "test/de_mse": mse["pertwide_demse"],
        "test/pseudo_bulked_pcc": pcc["pcc_mean_gears"], "test/pseudo_bulked_pcc_de": pcc["pcc_mean_gears_de"],
        "test/pseudo_bulked_delta_pcc": dpcc["pcc_delta_mean"], "test/pseudo_bulked_delta_pcc_de": dpcc["pcc_delta_mean_de"],
        "test/signflip_percentage": flip["pertwide_flip_all"], "test/singflip_percentage_de": flip["pertwide_flip_de"],
        "test/wass2_dist": dist["wass2_mean"], "test/emd_dist": dist["emd_mean"],
        "test/sinkhorn_dist": dist["sinkhorn_mean"], "test/sliced_wasserstein_dist": dist["sliced_wasserstein_mean"],
        "test/mmd": dist["mmd_mean"],
        "test/n_heldout_conditions": len(held), "test/n_predicted_conditions": len(preds_all),
        "test/n_scored_conditions": len(conds), "test/n_test_cells_predicted": int(len(res["pert_cat"])),
        "test/dropped_not_in_go": dropped.get("test", []),
        "feature_space": feat, "split": str(a.split_json), "h5ad": str(a.h5ad), "model_dir": str(rd / "model"),
    }
    m.update(deg)
    json.dump(m, open(rd / "metrics.json", "w"), indent=1, default=float)
    json.dump(deg_rows, open(rd / "deg_per_condition.json", "w"), indent=1, default=float)
    np.savez_compressed(rd / "pred_means.npz", conds=np.array(conds), means=np.stack([means[c] for c in conds]))
    print(json.dumps({k: v for k, v in m.items() if isinstance(v, (int, float))}, indent=1, default=float))


if __name__ == "__main__":
    main()
