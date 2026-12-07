# RECOVERED from transcript /home2/saigum/.claude/projects/-scratch-saigum-DistributedscNOT/03a0c672-5b10-4e09-9985-8d32a9784ae4.jsonl at 2026-10-10T11:10:54.067Z (output of `cat tar_extra_metrics.py`, i.e. the final on-disk version after the 08:32 patch); originally written by heredoc in /home2/saigum/.claude/projects/-scratch-saigum-DistributedscNOT/b23ef22e-079e-428a-861b-96c2eb952279.jsonl at 2026-10-10T08:28:43.250Z; original path /scratch/saigum/DistributedscNOT/benchmark_runs/tar_missing_metrics_20261010/tar_extra_metrics.py on gnode071; may differ from final version if later edited
"""Fill TAR's missing comparison metrics from its saved predicted deltas.

txpert scope (adamson / replogle_k562_essential / replogle_rpe1_essential):
  same conventions as fast_retrieval_lab_20260928/rescore_c0_txpert_convention.py
  (raw h5ad, all control cells, evaluator DE-20, evaluate_saved_txpert_checkpoints
  metric functions). Predicted cells = sampled control cells transformed with
  final_eval.generate(..., gen). Adds DEG recovery (finnish_model.
  compute_deg_inference_metrics, Welch top-20, same protocol as main.py).
native scope (norman, new split): final_eval.py data path on the relabelled
  X+ctrl h5ad + new split, plus compute_deg_inference_metrics.
Predictions come from fast_retrieval_lab_20260928/preds/tar_base (test_all_* for
txpert scope, test_* for native). Nothing in the lab directory is modified.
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
LAB = REPO / "benchmark_runs/fast_retrieval_lab_20260928"
OUT = Path(__file__).resolve().parent / "out"
NORMAN_ROOT = REPO / "benchmark_runs/c0_target_aligned_norman_newsplit_20261004"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "benchmark_runs"))
sys.path.insert(0, str(LAB))
os.chdir(REPO)
os.environ.setdefault("WANDB_MODE", "disabled")

import anndata as ad  # noqa: E402
import scanpy as sc  # noqa: E402

import build_cache  # noqa: E402

build_cache.H5AD["norman"] = NORMAN_ROOT / "data/norman_xctrl_relabelled.h5ad"
import final_eval as FE  # noqa: E402
import evaluate_saved_txpert_checkpoints as TX  # noqa: E402
from finnish_model import compute_deg_inference_metrics  # noqa: E402

DEG_KEYS = ["test/deg_overlap", "test/deg_accuracy", "test/deg_precision", "test/deg_recall",
            "test/deg_f1", "test/deg_jaccard", "test/deg_true_count", "test/deg_predicted_count",
            "test/deg_scored_conditions"]
DEV = FE.DEV


def dense(x):
    return np.asarray(x.toarray() if hasattr(x, "toarray") else x, dtype=np.float32)


def deg_metrics(preds, adata, idx2pert):
    # expects {pert_idx: list of per-cell tensors}, as main.py collects them
    preds = {k: (list(v) if torch.is_tensor(v) else v) for k, v in preds.items()}
    m = compute_deg_inference_metrics(predictions=preds, adata=adata, idx2pert=idx2pert, top_k=20)
    return {k: float(m[k]) for k in DEG_KEYS if k in m}


def txpert_fold(ds, fold, full_adata, gens):
    z = np.load(LAB / "preds/tar_base" / f"{ds}_fold{fold}.npz", allow_pickle=True)
    delta = dict(zip([str(c) for c in z["test_all_conds"]], z["test_all_delta"]))
    split_json = REPO / f"benchmark_runs/retrieval_otgenepert_task_benchmark/splits/{ds}/fold_{fold}.json"
    n_vars = next(iter(delta.values())).shape[0]
    eval_adata, feat = TX.align_feature_space(full_adata, n_vars, ds)
    test_adata = TX.build_test_adata(eval_adata, split_json)
    cond2de = TX.build_condition_to_de_idx(test_adata)
    held = TX.condition_set_from_split(split_json)
    conds = sorted(c for c in delta if c in held and TX.valid_de_gene_indices(cond2de.get(c, []), test_adata.n_vars).size == 20)
    obs = test_adata.obs["condition"].astype(str).to_numpy()
    ctrl_x = dense(test_adata.X[obs == "ctrl"])
    ctrl_mu = ctrl_x.mean(0)
    out = {}
    for gen in gens:
        np.random.seed(fold)
        torch.manual_seed(fold)
        preds, idx2pert = {}, {}
        for i, c in enumerate(conds):
            n = int((obs == c).sum())
            cells = FE.generate(ctrl_x[FE.sample_indices(len(ctrl_x), n)], delta[c], ctrl_mu, gen)
            preds[i] = list(torch.from_numpy(cells.astype(np.float32)))
            idx2pert[i] = c
        mse = TX.mean_aggregated_pseudobulk_mse_exact(preds, test_adata, cond2de, idx2pert)
        flip = TX.sign_flip_exact(preds, test_adata, cond2de, idx2pert)
        pcc = TX.pseudobulk_pearson_exact(preds, test_adata, idx2pert, cond2de)
        dpcc = TX.pseudobulk_delta_pearson_exact(preds, test_adata, idx2pert, cond2de)
        dist = TX.distribution_metrics_exact(preds, test_adata, idx2pert, seed=fold)
        # compute_deg_inference_metrics keys conditions as f"{pert}+ctrl"
        deg = deg_metrics(preds, test_adata,
                          {i: c.split("+")[0] for i, c in idx2pert.items()})
        out[gen] = {
            "test/mse": mse["pertwide_mse"], "test/de_mse": mse["pertwide_demse"],
            "test/pseudo_bulked_pcc": pcc["pcc_mean_gears"], "test/pseudo_bulked_pcc_de": pcc["pcc_mean_gears_de"],
            "test/pseudo_bulked_delta_pcc": dpcc["pcc_delta_mean"], "test/pseudo_bulked_delta_pcc_de": dpcc["pcc_delta_mean_de"],
            "test/signflip_percentage": flip["pertwide_flip_all"], "test/singflip_percentage_de": flip["pertwide_flip_de"],
            "test/wass2_dist": dist["wass2_mean"], "test/emd_dist": dist["emd_mean"],
            "test/sinkhorn_dist": dist["sinkhorn_mean"], "test/sliced_wasserstein_dist": dist["sliced_wasserstein_mean"],
            "test/mmd": dist["mmd_mean"], **deg,
            "test/n_heldout_conditions": len(held), "test/n_scored_conditions": len(conds),
            "feature_space": feat, "scope": "txpert_convention", "generator": gen,
        }
    return out


def native_fold(ds, fold, adata, gene_embs_map, gens):
    from datasets import PerturbationDataset
    sp = json.load(open(NORMAN_ROOT / "tar_splits" / ds / f"fold_{fold}.json"))
    test_adata = adata[adata.obs["condition"].isin(sp["test_conds"])]
    test_dataset = PerturbationDataset(adata_object=test_adata)
    idx2gene = {i: g for g, i in test_dataset.gene2num.items()}
    tef = FE._filter_conditions_with_embeddings(FE._ensure_gene_name_column(test_adata), gene_embs_map)
    obs = tef.obs["condition"].astype(str).to_numpy()
    ctrl_x = dense(tef.X[obs == "ctrl"])
    ctrl_mu = ctrl_x.mean(0)
    pert_names = [c for c in tef.obs["condition"].astype(str).unique() if c != "ctrl"]
    z = np.load(LAB / "preds/tar_base" / f"{ds}_fold{fold}.npz", allow_pickle=True)
    delta = dict(zip([str(c) for c in z["test_conds"]], z["test_delta"]))
    out = {}
    for gen in gens:
        np.random.seed(0)  # final_eval.py default seed, so cells match final_eval/tar_base__<gen>
        torch.manual_seed(0)
        preds = defaultdict(list)
        for c in pert_names:
            pn = test_dataset.gene2num.get(c.split("+")[0])
            if pn is None or c not in delta:
                continue
            n = int((obs == c).sum())
            cells = FE.generate(ctrl_x[FE.sample_indices(len(ctrl_x), n)], delta[c], ctrl_mu, gen)
            preds[pn] = torch.from_numpy(cells.astype(np.float32))
        out[gen] = {**deg_metrics(preds, test_dataset.adata, idx2gene),
                    "scope": "native", "generator": gen, "split": "norman/fold_k.json (relabelled X+ctrl)"}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--folds", default="0,1,2,3,4")
    p.add_argument("--gens", default="shrink0.3,add")
    a = p.parse_args()
    gens = a.gens.split(",")
    OUT.mkdir(parents=True, exist_ok=True)
    if a.dataset == "norman":
        adata = FE.perform_qc_log_data(sc.read_h5ad(build_cache.H5AD["norman"]))
        embs = FE._load_llm_embeddings(REPO / "ot-gene-pert")
        run = lambda f: native_fold("norman", f, adata, embs, gens)
    else:
        full = ad.read_h5ad(REPO / "datasets" / a.dataset / a.dataset / "perturb_processed_embeddings.h5ad")
        run = lambda f: txpert_fold(a.dataset, f, full, gens)
    for fold in [int(f) for f in a.folds.split(",")]:
        res = run(fold)
        json.dump(res, open(OUT / f"{a.dataset}_fold{fold}.json", "w"), indent=1)
        print("RESULT", a.dataset, fold, json.dumps({g: {k: (round(v, 5) if isinstance(v, float) else v) for k, v in m.items()} for g, m in res.items()}), flush=True)


if __name__ == "__main__":
    main()
