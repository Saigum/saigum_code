#!/usr/bin/env python3
"""Evaluate one trained scLAMBDA fixed-split checkpoint on its held-out test conditions.

The metric implementation is shared with DistributedscNOT's TxPert evaluator so
the emitted ``test/*`` fields have the same definitions and names as the fused
result set.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sclambda-root", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--gpu-id", default=None)
    parser.add_argument(
        "--distributedscnot-root",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "DistributedscNOT",
        help="DistributedscNOT checkout providing the shared metric helpers.",
    )
    parser.add_argument("--batch-size", type=int, default=256)
    return parser.parse_args()


def load_json(path: Path):
    with path.open() as handle:
        return json.load(handle)


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")


def predict_test_conditions(model, test_conditions: list[str], batch_size: int) -> dict[int, list[object]]:
    """Return one predicted cell per control cell for every test perturbation."""
    import torch

    model.Net.eval()
    ctrl_x = model.ctrl_x
    predictions: dict[int, list[object]] = {}
    with torch.no_grad():
        for condition_idx, condition in enumerate(test_conditions):
            genes = [gene for gene in str(condition).split("+") if gene and gene.lower() != "ctrl"]
            if not genes:
                continue
            perturbation = sum((model.gene_emb[gene] for gene in genes), np.zeros(model.p_dim, dtype=np.float32))
            outputs = []
            for start in range(0, ctrl_x.shape[0], batch_size):
                ctrl_batch = ctrl_x[start : start + batch_size]
                perturbation_batch = torch.from_numpy(
                    np.tile(perturbation, (ctrl_batch.shape[0], 1))
                ).float().to(model.device)
                output = model.Net(ctrl_batch, perturbation_batch)[0]
                output = output.detach().cpu().numpy() + model.ctrl_mean.reshape(1, -1)
                outputs.append(output.astype(np.float32, copy=False))
            prediction_matrix = np.concatenate(outputs, axis=0)
            predictions[condition_idx] = [torch.from_numpy(row) for row in prediction_matrix]
    return predictions


def main() -> int:
    args = parse_args()
    if args.gpu_id is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
    os.environ.setdefault("MPLCONFIGDIR", str(args.output_root / "matplotlib"))

    sclambda_repo = Path(__file__).resolve().parents[1]
    distributed_repo = args.distributedscnot_root.resolve()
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
        collect_pvalues_exact,
        distribution_metrics_exact,
        mean_aggregated_pseudobulk_mse_exact,
        pseudobulk_delta_pearson_exact,
        pseudobulk_pearson_exact,
        sign_flip_exact,
    )
    from run_sclambda_fixed_split import load_gene_embeddings, prepare_adata
    from sclambda.model import Model
    from de_metrics import compute_de_metrics

    run_dir = args.sclambda_root / "runs" / args.dataset / f"fold_{args.fold}"
    metadata_path = run_dir / "run_metadata.json"
    checkpoint_path = run_dir / "model" / "ckpt.pth"
    if not metadata_path.exists():
        raise FileNotFoundError(f"Missing scLAMBDA metadata: {metadata_path}")
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing trained checkpoint: {checkpoint_path}")
    metadata = load_json(metadata_path)

    data_path = Path(metadata["data_path"])
    split_path = Path(metadata["split_path"])
    embedding_path = Path(metadata["gene_embeddings"])
    single_gene = args.dataset in {
        "replogle_k562_essential",
        "replogle_rpe1_essential",
        "replogle_62",
    }
    split = load_json(split_path)
    # The canonical Norman folds intentionally contain only single-gene
    # perturbations, while the source H5AD also contains combinations.  Keep
    # evaluation consistent with training by excluding those unassigned rows.
    adata = prepare_adata(
        data_path,
        split,
        single_gene=single_gene,
        drop_unassigned=args.dataset == "norman",
    )
    gene_embeddings = load_gene_embeddings(embedding_path)

    genes = {
        gene
        for condition in adata.obs["condition"].unique()
        for gene in str(condition).split("+")
        if gene and gene.lower() != "ctrl"
    }
    missing = sorted(genes - set(gene_embeddings))
    if missing:
        embedding_dim = next(iter(gene_embeddings.values())).shape[0]
        for gene in missing:
            gene_embeddings[gene] = np.zeros(embedding_dim, dtype=np.float32)

    # Keep the test perturbations and shared controls in the original data scale.
    test_mask = (adata.obs["split"].to_numpy() == "test") | (
        adata.obs["condition"].astype(str).to_numpy() == "ctrl"
    )
    test_adata = adata[test_mask].copy()
    test_conditions = sorted(
        condition
        for condition in test_adata.obs["condition"].astype(str).unique()
        if condition != "ctrl"
    )
    if not test_conditions:
        raise ValueError(f"No test perturbations found for {args.dataset} fold {args.fold}")

    model = Model(
        adata,
        gene_embeddings,
        split_name="split",
        latent_dim=int(metadata["latent_dim"]),
        hidden_dim=int(metadata["hidden_dim"]),
        training_epochs=int(metadata["epochs"]),
        batch_size=int(metadata["batch_size"]),
        lambda_MI=float(metadata["lambda_mi"]),
        seed=int(metadata["seed"]),
        model_path=str(checkpoint_path.parent),
        multi_gene=not single_gene,
    )
    model.load_pretrain()

    pert_predictions = predict_test_conditions(model, test_conditions, args.batch_size)
    idx2pert = {index: condition for index, condition in enumerate(test_conditions)}
    prediction_matrices = {
        idx2pert[index]: np.stack([tensor.numpy() for tensor in tensors], axis=0)
        for index, tensors in pert_predictions.items()
    }
    cond2de = build_condition_to_de_idx(test_adata)
    pvalues = collect_pvalues_exact(pert_predictions, test_adata, idx2pert)
    mse_metrics = mean_aggregated_pseudobulk_mse_exact(pert_predictions, test_adata, cond2de, idx2pert)
    signflip_metrics = sign_flip_exact(pert_predictions, test_adata, cond2de, idx2pert)
    pearson_metrics = pseudobulk_pearson_exact(pert_predictions, test_adata, idx2pert, cond2de)
    delta_metrics = pseudobulk_delta_pearson_exact(pert_predictions, test_adata, idx2pert, cond2de)
    distribution_metrics = distribution_metrics_exact(
        pert_predictions, test_adata, idx2pert, seed=args.fold
    )
    de_metrics = compute_de_metrics(prediction_matrices, test_adata)

    metrics = {
        "dataset": args.dataset,
        "model": "sclambda",
        "fold": args.fold,
        "test/mse": mse_metrics["pertwide_mse"],
        "test/de_mse": mse_metrics["pertwide_demse"],
        "test/avg_pvalue": float(np.mean([np.mean(value) for value in pvalues.values()])) if pvalues else float("nan"),
        "test/pseudo_bulked_pcc": pearson_metrics["pcc_mean_gears"],
        "test/pseudo_bulked_pcc_de": pearson_metrics["pcc_mean_gears_de"],
        "test/pseudo_bulked_delta_pcc": delta_metrics["pcc_delta_mean"],
        "test/pseudo_bulked_delta_pcc_de": delta_metrics["pcc_delta_mean_de"],
        "test/signflip_percentage": signflip_metrics["pertwide_flip_all"],
        "test/singflip_percentage_de": signflip_metrics["pertwide_flip_de"],
        "test/wass2_dist": distribution_metrics["wass2_mean"],
        "test/emd_dist": distribution_metrics["emd_mean"],
        "test/sinkhorn_dist": distribution_metrics["sinkhorn_mean"],
        "test/sliced_wasserstein_dist": distribution_metrics["sliced_wasserstein_mean"],
        "test/mmd": distribution_metrics["mmd_mean"],
        "test/deg_overlap": de_metrics["test/deg_overlap"],
        "test/deg_accuracy": de_metrics["test/deg_accuracy"],
        "test/deg_precision": de_metrics["test/deg_precision"],
        "test/deg_recall": de_metrics["test/deg_recall"],
        "test/deg_f1": de_metrics["test/deg_f1"],
        "test/deg_jaccard": de_metrics["test/deg_jaccard"],
        "test/deg_true_count": de_metrics["test/deg_true_count"],
        "test/deg_predicted_count": de_metrics["test/deg_predicted_count"],
        "test/deg_scored_conditions": de_metrics["test/deg_scored_conditions"],
        "test/n_test_conditions": len(test_conditions),
        "test/n_test_cells": int((test_adata.obs["split"] == "test").sum()),
        "test/n_control_cells": int((test_adata.obs["condition"] == "ctrl").sum()),
        "test/n_de_conditions": len(cond2de),
        "checkpoint_path": str(checkpoint_path),
        "data_path": str(data_path),
        "split_path": str(split_path),
        "missing_embedding_count": len(missing),
    }
    output_path = args.output_root / "runs" / args.dataset / f"fold_{args.fold}" / "sclambda_test_metrics.json"
    write_json(output_path, metrics)
    print(json.dumps(metrics, indent=2, allow_nan=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
