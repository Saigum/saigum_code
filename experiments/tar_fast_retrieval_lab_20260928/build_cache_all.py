"""All held-out test conditions under the TxPert-recomputation conventions
(benchmark_runs/evaluate_saved_txpert_checkpoints.py): raw h5ad, no cell QC,
control mean over every control cell, DE-20 resolved with the evaluator's own
build_condition_to_de_idx. Only conditions TAR can embed (LLM embedding
present, same filter as the pipeline) are kept; the TxPert comparison is then
restricted to this same condition set.
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import scanpy as sc

REPO = Path("/scratch/saigum/DistributedscNOT")
sys.path.insert(0, str(REPO / "benchmark_runs"))
from evaluate_saved_txpert_checkpoints import build_condition_to_de_idx  # noqa: E402

sys.path.insert(0, str(REPO / "benchmark_runs/fast_retrieval_lab_20260928"))
from build_cache import H5AD, SPLITS, OUT  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--folds", default="0,1,2,3,4")
    a = p.parse_args()
    ds = a.dataset
    adata = sc.read_h5ad(H5AD[ds])
    emb = pickle.load(open(REPO / "ot-gene-pert/dataset/gene_embs.pickle", "rb"))
    de_map = build_condition_to_de_idx(adata, n_genes=20)
    X = adata.X
    obs = adata.obs["condition"].astype(str).to_numpy()
    ctrl = np.asarray(X[obs == "ctrl"].mean(0)).reshape(-1).astype(np.float32)
    var_genes = adata.var["gene_name"].astype(str).to_numpy() if "gene_name" in adata.var else adata.var_names.astype(str).to_numpy()
    for fold in [int(f) for f in a.folds.split(",")]:
        sp = json.load(open(SPLITS / ds / f"fold_{fold}.json"))
        payload = {"genes": var_genes, "ctrl_mean": ctrl}
        for split in ("val", "test"):
            conds, means, des = [], [], []
            for c in sp[f"{split}_conds"]:
                if c == "ctrl":
                    continue
                g = [x for x in c.split("+") if x != "ctrl"]
                if not all(x in emb for x in g):
                    continue
                m = obs == c
                if not m.any() or c not in de_map or len(de_map[c]) != 20:
                    continue
                conds.append(c)
                means.append(np.asarray(X[m].mean(0)).reshape(-1))
                des.append(de_map[c])
            payload[f"{split}_conds"] = np.asarray(conds)
            payload[f"{split}_means"] = np.stack(means).astype(np.float32)
            payload[f"{split}_de"] = np.stack(des)
            print(ds, fold, split, len(conds))
        np.savez_compressed(OUT / f"{ds}_fold{fold}_all.npz", **payload)


if __name__ == "__main__":
    main()
