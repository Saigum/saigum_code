#!/usr/bin/env python3
# RECOVERED from codex transcript /home2/saigum/.codex/sessions/2026/09/07/rollout-2026-09-07T15-48-57-01a07b60-d0ee-7cc0-b70f-ae74be5f096d.jsonl ; original path /scratch/saigum/scLAMBDA/scripts/evaluate_sclambda_de_metrics_only.py (gnode071/gnode075 /scratch/saigum); replayed patches: add@2026-09-13T15:19:30, update@2026-09-13T15:42:56, update@2026-09-13T15:48:06
"""Recompute only scLAMBDA DE metrics from an existing checkpoint.

The existing fold metrics JSON is updated in place. All non-DE metrics are
preserved. This evaluator computes the three DE fields below using the full
set of control cells by default:

* ``test/de_mse``
* ``test/pseudo_bulked_pcc_de``
* ``test/pseudo_bulked_delta_pcc_de``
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
    parser.add_argument("--gpu-id", default="0")
    parser.add_argument("--prediction-batch-size", type=int, default=16)
    parser.add_argument(
        "--prediction-control-cells",
        type=int,
        default=0,
        help="Controls used for prediction; 0 uses all controls.",
    )
    return parser.parse_args()


def write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w") as handle:
        json.dump(payload, handle, indent=2, allow_nan=True)
        handle.write("\n")
    os.replace(temporary, path)


def main() -> int:
    args = parse_args()
    if args.prediction_batch_size < 1 or args.prediction_control_cells < 0:
        raise ValueError("prediction-batch-size must be positive and control-cell limit cannot be negative")
    if args.gpu_id is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
    os.environ.setdefault("OMP_NUM_THREADS", "8")
    os.environ.setdefault("MKL_NUM_THREADS", "8")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "8")
    os.environ.setdefault("WANDB_MODE", "disabled")
    os.environ.setdefault("MPLCONFIGDIR", str(args.output_root / "matplotlib"))
    os.environ.setdefault("NUMBA_CACHE_DIR", str(args.output_root / "numba_cache"))
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    Path(os.environ["NUMBA_CACHE_DIR"]).mkdir(parents=True, exist_ok=True)

    # ``--sclambda-root`` follows the other fixed-split evaluators and points
    # to the run bundle. The source checkout is separate from that bundle.
    run_root = args.sclambda_root.resolve()
    sclambda_repo = Path("/scratch/saigum/scLAMBDA").resolve()
    scripts_dir = sclambda_repo / "scripts"
    distributed_root = Path("/scratch/saigum/DistributedscNOT").resolve()
    for path in (sclambda_repo, scripts_dir, distributed_root):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))

    import anndata as ad
    import torch

    from benchmark_runs.evaluate_saved_txpert_checkpoints import (
        build_condition_to_de_idx,
        valid_de_gene_indices,
    )
    from evaluate_sclambda_fixed_split_test_lowmem import (
        build_split_labels,
        dense_rows,
        mean_and_sum_rows,
        perturbation_embedding,
        predict_condition,
        safe_pearson,
        sample_indices,
    )
    from run_sclambda_fixed_split import load_gene_embeddings, load_split
    from sclambda.networks import Net
    from sclambda.retrieval import DeltaRetrievalBank

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; this DE-only evaluator requires the requested GPU")

    run_dir = run_root / "runs" / args.dataset / f"fold_{args.fold}"
    metadata_path = run_dir / "run_metadata.json"
    checkpoint_path = run_dir / "model" / "ckpt.pth"
    metrics_path = args.output_root / "runs" / args.dataset / f"fold_{args.fold}" / "sclambda_test_metrics.json"
    for path in (metadata_path, checkpoint_path, metrics_path):
        if not path.exists():
            raise FileNotFoundError(path)

    with metadata_path.open() as handle:
        metadata = json.load(handle)
    split = load_split(Path(metadata["split_path"]))
    single_gene = args.dataset in {
        "replogle_k562_essential",
        "replogle_rpe1_essential",
        "replogle_62",
    }
    adata = ad.read_h5ad(metadata["data_path"], backed="r")
    raw_conditions = np.asarray(adata.obs["condition"].astype(str).to_numpy())
    conditions, split_map = build_split_labels(raw_conditions, split, single_gene=single_gene)
    split_labels = np.asarray([split_map[condition] for condition in conditions], dtype=str)
    test_conditions = sorted(set(conditions[split_labels == "test"]) - {"ctrl"})
    if not test_conditions:
        raise ValueError(f"No test perturbations found for {args.dataset} fold {args.fold}")

    embeddings = load_gene_embeddings(Path(metadata["gene_embeddings"]))
    missing_embeddings = sorted(
        {
            gene
            for condition in conditions
            for gene in condition.split("+")
            if gene and gene.lower() != "ctrl"
        }
        - set(embeddings)
    )
    if missing_embeddings:
        dimension = next(iter(embeddings.values())).shape[0]
        for gene in missing_embeddings:
            embeddings[gene] = np.zeros(dimension, dtype=np.float32)

    all_control_idx = np.flatnonzero(conditions == "ctrl").astype(np.int64)
    if not len(all_control_idx):
        raise ValueError("No control cells found")
    ctrl_mean, _ = mean_and_sum_rows(adata.X, all_control_idx)
    rng = np.random.default_rng(int(metadata["seed"]) + args.fold)
    prediction_control_idx = sample_indices(all_control_idx, args.prediction_control_cells, rng)
    ctrl_centered = dense_rows(adata.X, prediction_control_idx) - ctrl_mean.reshape(1, -1)

    device = torch.device("cuda")
    retrieval_enabled = bool(metadata.get("retrieval", False))
    net = Net(
        x_dim=adata.n_vars,
        p_dim=next(iter(embeddings.values())).shape[0],
        latent_dim=int(metadata["latent_dim"]),
        hidden_dim=int(metadata["hidden_dim"]),
        retrieval_enabled=retrieval_enabled,
    ).to(device)
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=device)
    net.load_state_dict(checkpoint["Net"])
    net.eval()

    retrieval_bank = None
    if retrieval_enabled:
        train_mask = split_labels == "train"
        bank_keys, bank_deltas, bank_labels = [], [], []
        for condition in sorted(set(conditions[train_mask]) - {"ctrl"}):
            condition_mask = train_mask & (conditions == condition)
            if not condition_mask.any():
                continue
            key, _ = perturbation_embedding(condition, embeddings, single_gene=single_gene)
            rows = np.flatnonzero(condition_mask).astype(np.int64)
            condition_mean, _ = mean_and_sum_rows(adata.X, rows)
            bank_keys.append(key)
            bank_deltas.append(condition_mean - ctrl_mean)
            bank_labels.append(condition)
        if bank_keys:
            retrieval_bank = DeltaRetrievalBank(
                top_k=int(metadata.get("retrieval_top_k", 5)),
                temperature=float(metadata.get("retrieval_temperature", 0.1)),
            )
            retrieval_bank.set(np.stack(bank_keys), np.stack(bank_deltas), bank_labels)

    cond2de = build_condition_to_de_idx(adata, single_gene=single_gene)
    missing_de = [
        condition
        for condition in test_conditions
        if not valid_de_gene_indices(cond2de.get(condition, []), adata.n_vars).size
    ]
    if missing_de:
        raise ValueError(f"No resolved DE genes for held-out conditions: {missing_de[:10]}")

    de_mse_values = []
    pcc_de_values = []
    delta_pcc_de_values = []
    for condition_number, condition in enumerate(test_conditions, start=1):
        print(
            f"[de-only] {args.dataset} fold {args.fold}: "
            f"{condition} ({condition_number}/{len(test_conditions)})",
            flush=True,
        )
        prediction = predict_condition(
            net,
            ctrl_centered,
            perturbation_embedding(condition, embeddings, single_gene=single_gene)[0],
            ctrl_mean,
            args.prediction_batch_size,
            device,
            retrieval_bank=retrieval_bank,
        )
        gt_idx = np.flatnonzero(conditions == condition).astype(np.int64)
        gt_mean, _ = mean_and_sum_rows(adata.X, gt_idx)
        pred_mean = prediction.mean(axis=0)
        de_idx = valid_de_gene_indices(cond2de[condition], adata.n_vars)
        true_de = gt_mean[de_idx]
        predicted_de = pred_mean[de_idx]
        de_mse_values.append(float(np.mean((predicted_de - true_de) ** 2)))
        pcc_de_values.append(safe_pearson(true_de, predicted_de))
        delta_pcc_de_values.append(
            safe_pearson(
                (gt_mean - ctrl_mean)[de_idx],
                (pred_mean - ctrl_mean)[de_idx],
            )
        )
        del prediction

    with metrics_path.open() as handle:
        metrics = json.load(handle)
    metrics.update(
        {
            "test/de_mse": float(np.mean(de_mse_values)),
            "test/pseudo_bulked_pcc_de": float(np.mean(pcc_de_values)),
            "test/pseudo_bulked_delta_pcc_de": float(np.mean(delta_pcc_de_values)),
            "test/n_de_scored_conditions": len(test_conditions),
            "test/de_gene_count": int(np.mean([len(cond2de[c]) for c in test_conditions])),
            "test/de_metrics_recomputed": True,
            "test/de_metric_prediction_control_cells": int(len(prediction_control_idx)),
            "test/de_metric_definition": "top-20 DE genes; pseudobulk mean; delta from control mean",
        }
    )
    write_json_atomic(metrics_path, metrics)
    print(
        json.dumps(
            {
                "dataset": args.dataset,
                "fold": args.fold,
                "metrics_path": str(metrics_path),
                "test/de_mse": metrics["test/de_mse"],
                "test/pseudo_bulked_pcc_de": metrics["test/pseudo_bulked_pcc_de"],
                "test/pseudo_bulked_delta_pcc_de": metrics["test/pseudo_bulked_delta_pcc_de"],
                "test/n_de_scored_conditions": metrics["test/n_de_scored_conditions"],
                "test/de_gene_count": metrics["test/de_gene_count"],
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
