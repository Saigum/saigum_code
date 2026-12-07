"""Build per-(dataset, fold) pseudobulk caches for fast retrieval screening.

Mirrors main.py's data path exactly: read h5ad -> perform_qc_log_data ->
split by the canonical split JSON -> drop conditions without LLM embeddings
(as prepare_ot_gene_pert_data does) -> PerturbationDataset on each split for
evaluation-side cell QC, control means, and DE-20 indices.

Bank deltas are computed exactly as prepare_ot_gene_pert_data does
(train condition mean - train control mean, on the un-QC'd train split).
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import scanpy as sc

REPO = Path("/scratch/saigum/DistributedscNOT")
sys.path.insert(0, str(REPO))
os.chdir(REPO)

import json  # noqa: E402

from datasets import PerturbationDataset  # noqa: E402
from finnish_model import (  # noqa: E402
    _adata_mean_vector,
    _ensure_gene_name_column,
    _filter_conditions_with_embeddings,
    _load_llm_embeddings,
    prepare_ot_gene_pert_data,
)
from utils import perform_qc_log_data  # noqa: E402

H5AD = {
    "adamson": REPO / "datasets/adamson/adamson/perturb_processed_embeddings.h5ad",
    "replogle_k562_essential": REPO / "datasets/replogle_k562_essential/replogle_k562_essential/perturb_processed_embeddings.h5ad",
    "replogle_rpe1_essential": REPO / "datasets/replogle_rpe1_essential/replogle_rpe1_essential/perturb_processed_embeddings.h5ad",
    "norman": REPO / "datasets/norman/norman/perturb_processed_embeddings.h5ad",
}
USE_GO = {"adamson": True, "replogle_rpe1_essential": True, "replogle_k562_essential": False, "norman": True}
SPLITS = REPO / "benchmark_runs/retrieval_otgenepert_task_benchmark/splits"
OUT = REPO / "benchmark_runs/fast_retrieval_lab_20260928/cache"


def split_eval(ds_obj, conds):
    """True means / DE idx / cell counts from a PerturbationDataset (eval side)."""
    ad = ds_obj.adata
    obs_cond = ad.obs["condition"].astype(str).to_numpy()
    X = ds_obj._expr_cache
    ctrl_mean = X[obs_cond == "ctrl"].mean(0)
    means, de, ncell, keep = [], [], [], []
    for c in conds:
        m = obs_cond == c
        if not m.any():
            continue
        gene = c.split("+")[0]
        pn = ds_obj.gene2num.get(gene, -1)
        if pn not in ds_obj.pert2de:
            continue
        keep.append(c)
        means.append(X[m].mean(0))
        de.append(np.asarray(ds_obj.pert2de[pn], dtype=np.int64))
        ncell.append(int(m.sum()))
    return keep, np.stack(means).astype(np.float32), np.stack(de), np.asarray(ncell), ctrl_mean.astype(np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--folds", default="0,1,2,3,4")
    a = p.parse_args()
    ds = a.dataset
    OUT.mkdir(parents=True, exist_ok=True)
    adata = sc.read_h5ad(H5AD[ds])
    adata = perform_qc_log_data(adata)
    adata = _ensure_gene_name_column(adata)
    gene_embs_map = _load_llm_embeddings(REPO / "ot-gene-pert")
    for fold in [int(f) for f in a.folds.split(",")]:
        out = OUT / f"{ds}_fold{fold}.npz"
        if out.exists():
            print("exists", out)
            continue
        sp = json.load(open(SPLITS / ds / f"fold_{fold}.json"))
        tr = adata[adata.obs["condition"].isin(sp["train_conds"])]
        va = adata[adata.obs["condition"].isin(sp["val_conds"])]
        te = adata[adata.obs["condition"].isin(sp["test_conds"])]
        # gene embeddings aligned to sorted pert-gene list (same as the model)
        art = prepare_ot_gene_pert_data(
            adata=adata, train_adata=tr, val_adata=va, test_adata=te, batch_size=64,
            dataset_name=ds, ot_gene_pert_root=str(REPO / "ot-gene-pert"),
            use_go=USE_GO[ds], use_string=True, use_hig2vec=True,
            hig2vec_path=str(REPO / "gembeddings/hig2vec_human_1000dim.pth"),
            build_loaders=False,
        )
        emb_names = ["llm", "hig2vec"] + (["go"] if USE_GO[ds] else []) + ["string"]
        embs = {f"emb_{n}": e.numpy().astype(np.float32) for n, e in zip(emb_names, art.gene_embs_list)}
        trf = _filter_conditions_with_embeddings(tr, gene_embs_map)
        vaf = _filter_conditions_with_embeddings(va, gene_embs_map)
        tef = _filter_conditions_with_embeddings(te, gene_embs_map)
        conds_all = pd_unique(trf, vaf, tef)
        pert_genes = sorted({g for c in conds_all if c != "ctrl" for g in c.split("+") if g != "ctrl"})
        bank_conds = [c for c in trf.obs["condition"].astype(str).unique() if c != "ctrl"]
        tr_ctrl_mean = _adata_mean_vector(trf[trf.obs["condition"].astype(str) == "ctrl"])
        bank_means = np.stack([_adata_mean_vector(trf[trf.obs["condition"].astype(str) == c]) for c in bank_conds])
        bank_deltas = bank_means - tr_ctrl_mean[None]
        # control cells (train split) for co-expression features / cell generation
        ctrl_X = trf[trf.obs["condition"].astype(str) == "ctrl"].X
        ctrl_X = ctrl_X.toarray() if hasattr(ctrl_X, "toarray") else np.asarray(ctrl_X)
        rng = np.random.default_rng(0)
        sel = rng.choice(ctrl_X.shape[0], size=min(6000, ctrl_X.shape[0]), replace=False)
        ctrl_sub = ctrl_X[sel].astype(np.float32)

        payload = dict(
            genes=trf.var["gene_name"].astype(str).to_numpy(),
            pert_genes=np.asarray(pert_genes),
            bank_conds=np.asarray(bank_conds),
            bank_deltas=bank_deltas.astype(np.float32),
            tr_ctrl_mean=tr_ctrl_mean,
            ctrl_sub=ctrl_sub,
            **embs,
        )
        # train split evaluation-side (for LOO fitting with DE20 labels)
        for name, split_ad in (("train", tr), ("val", va), ("test", te)):
            ds_obj = PerturbationDataset(adata_object=split_ad)
            filt = {"train": trf, "val": vaf, "test": tef}[name]
            conds = [c for c in filt.obs["condition"].astype(str).unique() if c != "ctrl"]
            keep, means, de, ncell, cmean = split_eval(ds_obj, conds)
            payload[f"{name}_conds"] = np.asarray(keep)
            payload[f"{name}_means"] = means
            payload[f"{name}_de"] = de
            payload[f"{name}_ncell"] = ncell
            payload[f"{name}_ctrl_mean"] = cmean
            print(ds, fold, name, len(keep), "conds; DE pad frac", float((de < 0).mean()))
        np.savez_compressed(out, **payload)
        print("wrote", out)


def pd_unique(*ads):
    seen = []
    for a in ads:
        for c in a.obs["condition"].astype(str).unique():
            if c not in seen:
                seen.append(c)
    return seen


if __name__ == "__main__":
    main()
