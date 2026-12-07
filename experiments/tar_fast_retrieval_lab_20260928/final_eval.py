"""Full pipeline evaluation of saved predicted deltas.

Rebuilds the test split exactly as main.py does (read h5ad ->
perform_qc_log_data -> split JSON -> PerturbationDataset(test_adata)), then
generates predicted cells the way collect_ot_gene_pert_predictions consumes
the test loader: for each embeddable test condition, sample as many control
cells as that condition has (ot-gene-pert data._sample_indices) and add the
predicted delta. All metrics are then computed with the same calls main.py
makes, including compute_distribution_metrics (W2 / EMD / Sinkhorn / SW / MMD).
"""
import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

REPO = Path("/scratch/saigum/DistributedscNOT")
sys.path.insert(0, str(REPO))
os.chdir(REPO)
os.environ.setdefault("WANDB_MODE", "disabled")

import scanpy as sc  # noqa: E402

from datasets import PerturbationDataset  # noqa: E402
from finnish_model import (  # noqa: E402
    _ensure_gene_name_column,
    _filter_conditions_with_embeddings,
    _load_llm_embeddings,
)
from main import compute_distribution_metrics  # noqa: E402
from utils import (  # noqa: E402
    CollectPValues,
    MeanAggregatedPseduoBulkMSE,
    PseudoBulkDeltaPearson,
    PseudoBulkPearson,
    PseudoBulkSignFlipPercentage,
    perform_qc_log_data,
)

sys.path.insert(0, str(REPO / "benchmark_runs/fast_retrieval_lab_20260928"))
from build_cache import H5AD, SPLITS  # noqa: E402

LAB = REPO / "benchmark_runs/fast_retrieval_lab_20260928"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def sample_indices(size, sample_size):
    if size >= sample_size:
        return np.random.choice(size, sample_size, replace=False)
    return np.random.randint(size, size=sample_size, dtype=np.int64)


def generate(ctrl_cells, delta, ctrl_mu, mode):
    """Predicted cells with (approximately) the predicted mean ctrl_mu + delta.

    add:    x + d                       (mean exact, creates negative values)
    clip:   max(x + d, 0)
    mult:   x * m / mu  (mu > eps), additive otherwise; m = max(mu + d, 0)
    hybrid: decreases multiplicative (keeps zeros at zero); increases added
            only to non-zero cells, scaled by 1 / nonzero fraction, so the
            zero pattern of control cells is preserved.
    """
    x = ctrl_cells
    if mode.startswith("shrink"):
        s = float(mode[len("shrink"):])
        return (ctrl_mu + delta)[None] + s * (x - ctrl_mu[None])
    if mode == "add":
        return x + delta[None]
    if mode == "clip":
        return np.maximum(x + delta[None], 0.0)
    m = np.maximum(ctrl_mu + delta, 0.0)
    eps = 1e-3
    ratio = np.where(ctrl_mu > eps, m / np.maximum(ctrl_mu, eps), 1.0)
    if mode == "mult":
        out = x * ratio[None]
        low = ctrl_mu <= eps
        out[:, low] = x[:, low] + delta[None, low]
        return np.maximum(out, 0.0)
    if mode == "hybrid":
        nz = (x > 0).mean(0)
        out = x.copy()
        dec = delta < 0
        out[:, dec] = x[:, dec] * ratio[None, dec]
        inc = (~dec) & (nz > 0)
        add = delta[inc] / np.maximum(nz[inc], 1e-3)
        out[:, inc] = np.where(x[:, inc] > 0, x[:, inc] + add[None], 0.0)
        zero_all = (~dec) & (nz == 0)
        out[:, zero_all] = x[:, zero_all] + delta[None, zero_all]
        return out
    raise ValueError(mode)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--folds", default="0,1,2,3,4")
    p.add_argument("--tags", default="tar_base")
    p.add_argument("--pvalues", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gens", default="hybrid")
    p.add_argument("--split", default="test", choices=["test", "val"])
    a = p.parse_args()
    ds = a.dataset
    adata = sc.read_h5ad(H5AD[ds])
    adata = perform_qc_log_data(adata)
    gene_embs_map = _load_llm_embeddings(REPO / "ot-gene-pert")
    for fold in [int(f) for f in a.folds.split(",")]:
        sp = json.load(open(SPLITS / ds / f"fold_{fold}.json"))
        test_adata = adata[adata.obs["condition"].isin(sp[f"{a.split}_conds"])]
        test_dataset = PerturbationDataset(adata_object=test_adata)
        idx2gene = {i: g for g, i in test_dataset.gene2num.items()}
        tef = _filter_conditions_with_embeddings(_ensure_gene_name_column(test_adata), gene_embs_map)
        obs = tef.obs["condition"].astype(str).to_numpy()
        ctrl_x = tef.X[obs == "ctrl"]
        ctrl_x = np.asarray(ctrl_x.toarray() if hasattr(ctrl_x, "toarray") else ctrl_x, dtype=np.float32)
        pert_names = [c for c in tef.obs["condition"].astype(str).unique() if c != "ctrl"]
        ctrl_mu = ctrl_x.mean(0)
        for tag, gen in [(t, g) for t in a.tags.split(",") for g in a.gens.split(",")]:
            z = np.load(LAB / "preds" / tag / f"{ds}_fold{fold}.npz", allow_pickle=True)
            delta = dict(zip(list(z[f"{a.split}_conds"]), z[f"{a.split}_delta"]))
            np.random.seed(a.seed)
            torch.manual_seed(a.seed)
            preds = defaultdict(list)
            n_missing = 0
            for c in pert_names:
                gene = c.split("+")[0]
                pn = test_dataset.gene2num.get(gene)
                if pn is None:
                    continue  # the pipeline skips unmeasured targets too
                if c not in delta:
                    n_missing += 1
                    continue
                n = int((obs == c).sum())
                cells = generate(ctrl_x[sample_indices(len(ctrl_x), n)], delta[c], ctrl_mu, gen)
                preds[pn] = torch.from_numpy(cells.astype(np.float32)).to(DEV)
            dist = compute_distribution_metrics(
                PertPredictions=preds, eval_adata=test_dataset.adata, idx2pert=idx2gene,
                use_latent=False, seed=a.seed,
            )
            mse = MeanAggregatedPseduoBulkMSE(PertPredictions=preds, adata=test_dataset.adata, Pert2De=test_dataset.pert2de, idx2pert=idx2gene)
            flip = PseudoBulkSignFlipPercentage(PertPredictions=preds, adata=test_dataset.adata, Pert2De=test_dataset.pert2de, idx2pert=idx2gene)
            pcc = PseudoBulkPearson(PertPredictions=preds, adata=test_dataset.adata, idx2pert=idx2gene, Pert2De=test_dataset.pert2de)
            dpcc = PseudoBulkDeltaPearson(PertPredictions=preds, adata=test_dataset.adata, idx2pert=idx2gene, Pert2De=test_dataset.pert2de)
            out = {
                "test/mse": float(mse["pertwide_mse"]),
                "test/de_mse": float(mse["pertwide_demse"]),
                "test/pseudo_bulked_pcc": float(pcc["pcc_mean_gears"]),
                "test/pseudo_bulked_pcc_de": float(pcc["pcc_mean_gears_de"]),
                "test/pseudo_bulked_delta_pcc": float(dpcc["pcc_delta_mean"]),
                "test/pseudo_bulked_delta_pcc_de": float(dpcc["pcc_delta_mean_de"]),
                "test/signflip_percentage": float(flip["pertwide_flip_all"]),
                "test/singflip_percentage_de": float(flip["pertwide_flip_de"]),
                "test/wass2_dist": float(dist["wass2_mean"]),
                "test/emd_dist": float(dist["emd_mean"]),
                "test/sinkhorn_dist": float(dist["sinkhorn_mean"]),
                "test/sliced_wasserstein_dist": float(dist["sliced_wasserstein_mean"]),
                "test/mmd": float(dist["mmd_mean"]),
                "test/n_scored_conditions": len(preds),
                "test/n_missing_predictions": n_missing,
            }
            if a.pvalues:
                pdict = CollectPValues(preds, test_dataset)
                out["test/avg_pvalue"] = float(np.mean([np.mean(v) for v in pdict.values()])) if pdict else float("nan")
            od = LAB / "final_eval" / f"{tag}__{gen}" / a.split
            od.mkdir(parents=True, exist_ok=True)
            json.dump(out, open(od / f"{ds}_fold{fold}.json", "w"), indent=1)
            print("RESULT", tag, gen, a.split, ds, fold, json.dumps({k: round(v, 5) for k, v in out.items()}), flush=True)


if __name__ == "__main__":
    main()
