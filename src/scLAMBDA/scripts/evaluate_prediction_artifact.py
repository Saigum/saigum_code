#!/usr/bin/env python3
"""Score an existing ``test_results.pkl`` with common and DEG metrics.

This is intended for TxPert prediction artifacts and any compatible prediction
pickle. It does not assume the model family, so the output can be merged into
the fused tables under the supplied ``--model`` name.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--split-path", type=Path, required=True)
    parser.add_argument("--results-pkl", type=Path, required=True)
    parser.add_argument("--output-path", type=Path, required=True)
    return parser.parse_args()


def load_split(path: Path) -> dict[str, list[str]]:
    if path.suffix == ".pkl":
        import pickle

        with path.open("rb") as handle:
            payload = pickle.load(handle)
    else:
        with path.open() as handle:
            payload = json.load(handle)
    if {"train", "val", "test"}.issubset(payload):
        return {key: [str(value) for value in payload[key]] for key in ("train", "val", "test")}
    if {"train_conds", "val_conds", "test_conds"}.issubset(payload):
        return {
            "train": [str(value) for value in payload["train_conds"]],
            "val": [str(value) for value in payload["val_conds"]],
            "test": [str(value) for value in payload["test_conds"]],
        }
    raise ValueError(f"Unsupported split format: {path}")


def main() -> int:
    args = parse_args()
    sclambda_repo = Path("/scratch/saigum/scLAMBDA").resolve()
    distributed_repo = Path("/scratch/saigum/DistributedscNOT").resolve()
    for path in (sclambda_repo, distributed_repo):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    scripts_dir = sclambda_repo / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))

    import anndata as ad
    import torch
    from benchmark_runs.evaluate_saved_txpert_checkpoints import (
        build_condition_to_de_idx,
        build_prediction_dict,
        collect_pvalues_exact,
        distribution_metrics_exact,
        mean_aggregated_pseudobulk_mse_exact,
        pseudobulk_delta_pearson_exact,
        pseudobulk_pearson_exact,
        sign_flip_exact,
    )
    from de_metrics import compute_de_metrics

    full_adata = ad.read_h5ad(args.data_path)
    split = load_split(args.split_path)
    test_conditions = set(split["test"])
    test_mask = full_adata.obs["condition"].astype(str).isin(test_conditions | {"ctrl"}).to_numpy()
    test_adata = full_adata[test_mask].copy()
    cond2de = build_condition_to_de_idx(test_adata)
    pert_predictions, idx2pert = build_prediction_dict(args.results_pkl)
    prediction_matrices = {
        idx2pert[index]: np.stack([tensor.numpy() for tensor in tensors], axis=0)
        for index, tensors in pert_predictions.items()
    }
    pvalues = collect_pvalues_exact(pert_predictions, test_adata, idx2pert)
    mse = mean_aggregated_pseudobulk_mse_exact(pert_predictions, test_adata, cond2de, idx2pert)
    signflip = sign_flip_exact(pert_predictions, test_adata, cond2de, idx2pert)
    pearson = pseudobulk_pearson_exact(pert_predictions, test_adata, idx2pert, cond2de)
    delta = pseudobulk_delta_pearson_exact(pert_predictions, test_adata, idx2pert, cond2de)
    distances = distribution_metrics_exact(pert_predictions, test_adata, idx2pert, seed=args.fold)
    de = compute_de_metrics(prediction_matrices, test_adata)
    metrics = {
        "dataset": args.dataset,
        "model": args.model,
        "fold": args.fold,
        "test/mse": mse["pertwide_mse"],
        "test/de_mse": mse["pertwide_demse"],
        "test/avg_pvalue": float(np.mean([np.mean(value) for value in pvalues.values()])) if pvalues else float("nan"),
        "test/pseudo_bulked_pcc": pearson["pcc_mean_gears"],
        "test/pseudo_bulked_pcc_de": pearson["pcc_mean_gears_de"],
        "test/pseudo_bulked_delta_pcc": delta["pcc_delta_mean"],
        "test/pseudo_bulked_delta_pcc_de": delta["pcc_delta_mean_de"],
        "test/signflip_percentage": signflip["pertwide_flip_all"],
        "test/singflip_percentage_de": signflip["pertwide_flip_de"],
        "test/wass2_dist": distances["wass2_mean"],
        "test/emd_dist": distances["emd_mean"],
        "test/sinkhorn_dist": distances["sinkhorn_mean"],
        "test/sliced_wasserstein_dist": distances["sliced_wasserstein_mean"],
        "test/mmd": distances["mmd_mean"],
        "test/deg_overlap": de["test/deg_overlap"],
        "test/deg_accuracy": de["test/deg_accuracy"],
        "test/deg_precision": de["test/deg_precision"],
        "test/deg_recall": de["test/deg_recall"],
        "test/deg_f1": de["test/deg_f1"],
        "test/deg_jaccard": de["test/deg_jaccard"],
        "test/deg_true_count": de["test/deg_true_count"],
        "test/deg_predicted_count": de["test/deg_predicted_count"],
        "test/deg_scored_conditions": de["test/deg_scored_conditions"],
        "prediction_path": str(args.results_pkl),
        "split_path": str(args.split_path),
    }
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    with args.output_path.open("w") as handle:
        json.dump(metrics, handle, indent=2, allow_nan=True)
        handle.write("\n")
    print(json.dumps(metrics, indent=2, allow_nan=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
