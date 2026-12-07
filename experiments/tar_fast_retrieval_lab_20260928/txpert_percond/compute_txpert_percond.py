#!/usr/bin/env python3
"""Per-condition TxPert test metrics, reproducing evaluate_saved_txpert_checkpoints.py exactly.

Calls the evaluator's own exact metric functions per condition (single-entry prediction dicts),
with the same adata / feature alignment / split / DE-20 resolution conventions.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import anndata as ad
import numpy as np
import pandas as pd

ROOT = Path("/scratch/saigum/DistributedscNOT")
sys.path.insert(0, str(ROOT / "benchmark_runs"))
import evaluate_saved_txpert_checkpoints as ev  # noqa: E402

ARCHIVE = Path("/scratch/saigum/perturbation-model-reproducibility-20260807.zip")
OUT = ROOT / "benchmark_runs/fast_retrieval_lab_20260928/txpert_percond"
FOLD_DIRS = {
    "adamson": ROOT / "benchmark_runs/txpert_recomputed_20260918_adamson/runs/adamson/txpert",
    "replogle_k562_essential": ROOT / "benchmark_runs/txpert_recomputed_20260918/runs/replogle_k562_essential/txpert",
    "replogle_rpe1_essential": ROOT / "benchmark_runs/txpert_recomputed_20260918/runs/replogle_rpe1_essential/txpert",
}
CHECK = {
    "mse": "test/mse", "de_mse": "test/de_mse", "dpcc": "test/pseudo_bulked_delta_pcc",
    "dpcc_de": "test/pseudo_bulked_delta_pcc_de", "pcc_de": "test/pseudo_bulked_pcc_de",
    "flip_de": "test/singflip_percentage_de", "flip": "test/signflip_percentage",
}


def main(datasets):
    check_rows = []
    for dataset in datasets:
        full = ad.read_h5ad(ROOT / "datasets" / dataset / dataset / "perturb_processed_embeddings.h5ad")
        rows = []
        for fold in range(5):
            fdir = FOLD_DIRS[dataset] / f"fold_{fold}"
            val = json.load(open(fdir / "validation.json"))
            recorded = json.load(open(fdir / "ot_gene_pert_metrics.json"))
            payload, src = ev.load_prediction_payload(results_pkl_path=Path("/nonexistent"),
                                                      prediction_archive=ARCHIVE, dataset=dataset, fold=fold)
            assert src == val["prediction_source"], (src, val["prediction_source"])
            outputs = np.asarray(payload["output"], dtype=np.float32)
            eval_adata, _ = ev.align_feature_space(full, outputs.shape[1], dataset)
            split = Path(val["split_path"])
            assert ev.sha256_file(split) == val["split_sha256"]
            test_adata = ev.build_test_adata(eval_adata, split)
            # densify once (metric math identical; avoids repeated sparse slicing)
            if hasattr(test_adata.X, "toarray"):
                test_adata.X = np.asarray(test_adata.X.toarray(), dtype=np.float32)
            cond2de = ev.build_condition_to_de_idx(test_adata)
            preds, idx2pert, _ = ev.build_prediction_dict(payload)
            feat_names = set(map(str, test_adata.var_names))
            if "gene_name" in test_adata.var:
                feat_names |= set(test_adata.var["gene_name"].astype(str))
            conds = test_adata.obs["condition"].astype(str).to_numpy()
            # Shrink adata to ctrl + one condition per call so ctrl mean / cond means are identical to evaluator.
            ctrl_idx = np.where(conds == "ctrl")[0]
            for pnum, samples in preds.items():
                cond = idx2pert[pnum]
                cidx = np.where(conds == cond)[0]
                if cidx.size == 0:
                    continue
                sub = test_adata[np.concatenate([ctrl_idx, cidx])]
                one = {0: samples}; i2p = {0: cond}
                m = ev.mean_aggregated_pseudobulk_mse_exact(one, sub, cond2de, i2p)
                s = ev.sign_flip_exact(one, sub, cond2de, i2p)
                p = ev.pseudobulk_pearson_exact(one, sub, i2p, cond2de)
                d = ev.pseudobulk_delta_pearson_exact(one, sub, i2p, cond2de)
                targets = [g for g in cond.split("+") if g != "ctrl"]
                rows.append(dict(
                    dataset=dataset, fold=fold, condition=cond, target_gene="+".join(targets),
                    target_measured=bool(targets) and all(g in feat_names for g in targets),
                    n_cells=int(cidx.size),
                    n_de=int(ev.valid_de_gene_indices(cond2de.get(cond, []), test_adata.n_vars).size),
                    mse=m["pertwide_mse"], de_mse=m["pertwide_demse"],
                    dpcc=d["pcc_delta_mean"], dpcc_de=d["pcc_delta_mean_de"],
                    pcc=p["pcc_mean_gears"], pcc_de=p["pcc_mean_gears_de"],
                    flip=s["pertwide_flip_all"], flip_de=s["pertwide_flip_de"],
                ))
            fr = pd.DataFrame([r for r in rows if r["fold"] == fold])
            for col, key in CHECK.items():
                check_rows.append(dict(dataset=dataset, fold=fold, metric=col, recorded=recorded[key],
                                       percond_mean=float(fr[col].mean()),
                                       abs_diff=abs(float(fr[col].mean()) - recorded[key])))
            print(dataset, fold, len(fr), int(fr.target_measured.sum()),
                  max(c["abs_diff"] for c in check_rows[-len(CHECK):]), flush=True)
        pd.DataFrame(rows).to_csv(OUT / f"{dataset}.csv", index=False)
        del full
    cdf = pd.DataFrame(check_rows)
    name = "reproduction_check.csv" if len(datasets) == 3 else f"reproduction_check_{'_'.join(datasets)}.csv"
    cdf.to_csv(OUT / name, index=False)
    print(cdf.abs_diff.max())


if __name__ == "__main__":
    main(sys.argv[1:] or list(FOLD_DIRS))
