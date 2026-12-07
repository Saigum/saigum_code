#!/usr/bin/env python3
"""Low-memory held-out evaluator for a scLAMBDA fixed-split checkpoint.

This evaluator is intentionally optimized for speed and bounded memory:

* reads sparse H5AD data in row chunks instead of densifying the whole file;
* constructs the scLAMBDA ``Net`` directly, avoiding the training ``Model``
  object's full-dataset perturbation caches;
* predicts one perturbation at a time and retains only that perturbation's
  predictions;
* does not compute p-values;
* computes distribution metrics on the full set by default; a positive sample
  size can be supplied explicitly for a bounded approximation;
* optionally computes only the distribution metrics, leaving existing scalar
  metrics untouched when the results are merged.

The common metric field names are retained. Distribution metrics are marked as
approximate only when a positive sample size is requested, and DEG ranking uses
absolute predicted mean effect because p-value computation is disabled.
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
    parser.add_argument("--prediction-batch-size", type=int, default=64)
    parser.add_argument(
        "--prediction-control-cells",
        type=int,
        default=0,
        help="Controls passed through the model per perturbation; 0 uses all controls.",
    )
    parser.add_argument(
        "--deg-control-cells",
        type=int,
        default=1024,
        help="Controls used for DEG ranking; 0 uses all controls.",
    )
    parser.add_argument(
        "--max-control-cells",
        type=int,
        default=None,
        help="Deprecated alias for --deg-control-cells.",
    )
    parser.add_argument(
        "--distribution-sample-size",
        type=int,
        default=0,
        help="Rows per distribution comparison; 0 uses the full set.",
    )
    parser.add_argument(
        "--pvalue-reference-size",
        type=int,
        default=0,
        help="Maximum per-condition reference cells for approximate kNN p-values; 0 disables them.",
    )
    parser.add_argument(
        "--distribution-only",
        action="store_true",
        help="Emit only W2/EMD/Sinkhorn/sliced-Wasserstein/MMD metrics.",
    )
    args = parser.parse_args()
    if args.max_control_cells is not None:
        args.deg_control_cells = args.max_control_cells
    return args


def load_json(path: Path):
    with path.open() as handle:
        return json.load(handle)


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(payload, handle, indent=2, allow_nan=True)
        handle.write("\n")


def dense_rows(x, indices: np.ndarray) -> np.ndarray:
    """Read a sorted row index array and return one bounded dense block."""
    block = x[np.asarray(indices, dtype=np.int64)]
    if hasattr(block, "toarray"):
        block = block.toarray()
    return np.asarray(block, dtype=np.float32)


def mean_and_sum_rows(x, indices: np.ndarray, chunk_size: int = 512) -> tuple[np.ndarray, np.ndarray]:
    total = np.zeros(x.shape[1], dtype=np.float64)
    count = 0
    for start in range(0, len(indices), chunk_size):
        block = dense_rows(x, indices[start : start + chunk_size])
        total += block.sum(axis=0, dtype=np.float64)
        count += block.shape[0]
    if count == 0:
        return np.zeros(x.shape[1], dtype=np.float32), total.astype(np.float32)
    return (total / count).astype(np.float32), total.astype(np.float32)


def sample_indices(indices: np.ndarray, limit: int, rng: np.random.Generator) -> np.ndarray:
    if limit <= 0 or len(indices) <= limit:
        return indices.copy()
    sampled = np.asarray(rng.choice(indices, size=limit, replace=False), dtype=np.int64)
    sampled.sort()
    return sampled


def approximate_knn_pvalue_mean(
    predicted: np.ndarray,
    reference: np.ndarray,
    *,
    query_batch_size: int = 128,
) -> float:
    """Compute mean rank p-value against a bounded reference in query batches."""
    if len(predicted) == 0 or len(reference) < 2:
        return float("nan")
    from sklearn.neighbors import NearestNeighbors

    neighbors = NearestNeighbors(n_neighbors=2, n_jobs=1).fit(reference)
    reference_scores = neighbors.kneighbors(reference, n_neighbors=2, return_distance=True)[0][:, 1]
    pvalue_sum = 0.0
    n_queries = 0
    for start in range(0, len(predicted), query_batch_size):
        batch = predicted[start : start + query_batch_size]
        query_scores = neighbors.kneighbors(batch, n_neighbors=1, return_distance=True)[0][:, 0]
        pvalue_sum += float(np.sum(np.sum(reference_scores[None, :] >= query_scores[:, None], axis=1) + 1))
        n_queries += len(batch)
    return pvalue_sum / (n_queries * (len(reference_scores) + 1))


def safe_pearson(left: np.ndarray, right: np.ndarray) -> float:
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    mask = np.isfinite(left) & np.isfinite(right)
    left = left[mask]
    right = right[mask]
    if left.size < 2 or np.std(left) == 0.0 or np.std(right) == 0.0:
        return 0.0
    value = np.corrcoef(left, right)[0, 1]
    return float(value) if np.isfinite(value) else 0.0


def normalized_log(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    total = float(values.sum())
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        result = np.log1p((values / (total + 1e-8)) * 1e4)
    return np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)


def canonical_condition(condition: str, *, single_gene: bool) -> str:
    parts = [part for part in str(condition).split("+") if part]
    if single_gene:
        genes = [part for part in parts if part.lower() != "ctrl"]
        return genes[0] if genes else "ctrl"
    return "+".join(parts) if parts else "ctrl"


def build_split_labels(raw_conditions: np.ndarray, split: dict, *, single_gene: bool) -> tuple[np.ndarray, dict[str, str]]:
    split_map: dict[str, str] = {}
    for split_name in ("train", "val", "test"):
        for raw_condition in split[split_name]:
            condition = canonical_condition(raw_condition, single_gene=single_gene)
            if condition == "ctrl":
                if split_name == "train":
                    split_map[condition] = "train"
                continue
            previous = split_map.setdefault(condition, split_name)
            if previous != split_name:
                raise ValueError(f"Condition {condition!r} appears in both {previous} and {split_name}")
    conditions = np.asarray(
        [canonical_condition(value, single_gene=single_gene) for value in raw_conditions],
        dtype=str,
    )
    unknown = sorted(set(conditions) - set(split_map))
    if unknown:
        raise ValueError(f"Dataset contains conditions absent from the fixed split: {unknown[:10]}")
    return conditions, split_map


def perturbation_embedding(condition: str, embeddings: dict[str, np.ndarray], *, single_gene: bool) -> tuple[np.ndarray, list[str]]:
    genes = [gene for gene in str(condition).split("+") if gene and gene.lower() != "ctrl"]
    if single_gene:
        genes = genes[:1]
    if not genes:
        return np.zeros(next(iter(embeddings.values())).shape[0], dtype=np.float32), []
    result = np.zeros_like(next(iter(embeddings.values())), dtype=np.float32)
    for gene in genes:
        result += embeddings.get(gene, np.zeros_like(result))
    return result, genes


def true_de_sets(adata) -> dict[str, set[int]]:
    labels = adata.uns.get("top_non_dropout_de_20", {})
    gene_to_index = {str(gene): index for index, gene in enumerate(adata.var_names)}
    # DE labels are often Ensembl IDs while var_names are gene symbols.
    for column in ("gene_name", "ensembl_id"):
        if column in adata.var:
            for index, gene in enumerate(adata.var[column].astype(str).to_numpy()):
                gene_to_index.setdefault(gene, index)
    result: dict[str, set[int]] = {}
    if not hasattr(labels, "items"):
        return result
    for key, genes in labels.items():
        parts = str(key).split("_")
        condition = "+".join(part for part in (parts[1] if len(parts) > 1 else str(key)).split("+") if part)
        indices = {
            gene_to_index[str(gene)]
            for gene in np.asarray(genes).reshape(-1)
            if str(gene) in gene_to_index
        }
        if indices:
            result[condition] = indices
    # Norman labels are ctrl+GENE while DE keys may be GENE+ctrl; exact wins.
    for condition in list(result):
        parts = condition.split("+")
        if len(parts) == 2 and parts[1].lower() == "ctrl" and parts[0].lower() != "ctrl":
            result.setdefault(f"{parts[1]}+{parts[0]}", result[condition])
    return result


def effect_rank_de(predicted: np.ndarray, control: np.ndarray, n_genes: int) -> set[int]:
    effect = np.abs(
        np.nan_to_num(predicted.mean(axis=0), nan=0.0)
        - np.nan_to_num(control.mean(axis=0), nan=0.0)
    )
    count = max(0, min(int(n_genes), effect.shape[0]))
    if count == 0:
        return set()
    top = np.argpartition(effect, -count)[-count:]
    return {int(index) for index in top}


def score_de(predicted: set[int], truth: set[int], total_genes: int) -> dict[str, float]:
    intersection = predicted & truth
    union = predicted | truth
    tp = len(intersection)
    fp = len(predicted - truth)
    fn = len(truth - predicted)
    tn = max(0, int(total_genes) - len(union))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "test/deg_overlap": float(tp),
        "test/deg_accuracy": float((tp + tn) / total_genes) if total_genes else 0.0,
        "test/deg_precision": float(precision),
        "test/deg_recall": float(recall),
        "test/deg_f1": float(f1),
        "test/deg_jaccard": float(tp / len(union)) if union else 0.0,
        "test/deg_true_count": float(len(truth)),
        "test/deg_predicted_count": float(len(predicted)),
    }


def approximate_distribution_metrics(
    predicted: np.ndarray,
    truth: np.ndarray,
    sample_size: int,
    seed: int,
) -> dict[str, float]:
    if predicted.shape[0] == 0 or truth.shape[0] == 0:
        return {}
    from sklearn.metrics import pairwise_distances

    rng = np.random.default_rng(seed)
    pred_idx = sample_indices(np.arange(predicted.shape[0]), sample_size, rng)
    truth_idx = sample_indices(np.arange(truth.shape[0]), sample_size, rng)
    pred = np.nan_to_num(predicted[pred_idx].astype(np.float32), nan=0.0, posinf=1e4, neginf=-1e4)
    gt = np.nan_to_num(truth[truth_idx].astype(np.float32), nan=0.0, posinf=1e4, neginf=-1e4)
    pooled = np.concatenate((pred, gt), axis=0)
    center = pooled.mean(axis=0, keepdims=True)
    scale = np.clip(pooled.std(axis=0, keepdims=True), 1e-4, None)
    pred_std = np.clip((pred - center) / scale, -20.0, 20.0)
    gt_std = np.clip((gt - center) / scale, -20.0, 20.0)
    w_pred = np.ones(len(pred), dtype=np.float64) / len(pred)
    w_gt = np.ones(len(gt), dtype=np.float64) / len(gt)
    output: dict[str, float] = {}
    try:
        import ot

        sq = pairwise_distances(pred, gt, metric="sqeuclidean")
        output["test/wass2_dist"] = float(np.sqrt(ot.emd2(w_pred, w_gt, sq, numItermax=100000)))
        euclidean = pairwise_distances(pred, gt, metric="euclidean")
        output["test/emd_dist"] = float(ot.emd2(w_pred, w_gt, euclidean, numItermax=100000))
        sink = ot.sinkhorn2(
            w_pred,
            w_gt,
            pairwise_distances(pred_std, gt_std, metric="sqeuclidean"),
            reg=1.0,
            numIterMax=1000,
            stopThr=1e-5,
            method="sinkhorn_log",
            warn=False,
        )
        output["test/sinkhorn_dist"] = float(sink)
        output["test/sliced_wasserstein_dist"] = float(
            ot.sliced_wasserstein_distance(
                __import__("torch").from_numpy(pred),
                __import__("torch").from_numpy(gt),
                n_projections=25,
                seed=seed,
            )
        )
    except Exception:
        pass
    try:
        from ignite.engine import Engine
        from ignite.metrics import MaximumMeanDiscrepancy
        import torch

        engine = Engine(lambda engine, batch: batch)
        metric = MaximumMeanDiscrepancy(var=1.0)
        metric.attach(engine, "mmd")
        state = engine.run([(torch.from_numpy(pred), torch.from_numpy(gt))], max_epochs=1)
        output["test/mmd"] = float(state.metrics["mmd"])
    except Exception:
        pass
    return {key: value for key, value in output.items() if np.isfinite(value)}


def predict_condition(net, ctrl_centered: np.ndarray, embedding: np.ndarray, ctrl_mean: np.ndarray, batch_size: int, device, retrieval_bank=None) -> np.ndarray:
    import torch

    outputs = []
    embedding_tensor = torch.as_tensor(embedding, dtype=torch.float32, device=device)
    with torch.inference_mode():
        for start in range(0, ctrl_centered.shape[0], batch_size):
            ctrl_batch = torch.from_numpy(ctrl_centered[start : start + batch_size]).to(device)
            pert_batch = embedding_tensor.unsqueeze(0).expand(ctrl_batch.shape[0], -1)
            retrieval_delta = (
                retrieval_bank.query(pert_batch)
                if retrieval_bank is not None
                else None
            )
            output = net(ctrl_batch, pert_batch, retrieval_delta=retrieval_delta)[0].detach().cpu().numpy().astype(np.float32, copy=False)
            outputs.append(output + ctrl_mean.reshape(1, -1))
            del ctrl_batch, pert_batch, output
    return np.concatenate(outputs, axis=0)


def main() -> int:
    args = parse_args()
    if args.gpu_id is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
    os.environ.setdefault("MPLCONFIGDIR", str(args.output_root / "matplotlib"))
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
    os.environ.setdefault("NUMBA_CACHE_DIR", str(args.output_root / "numba_cache"))

    if (
        args.prediction_batch_size < 1
        or args.prediction_control_cells < 0
        or args.deg_control_cells < 0
        or args.distribution_sample_size < 0
        or args.pvalue_reference_size < 0
    ):
        raise ValueError("prediction-batch-size must be positive; cell limits cannot be negative")

    sclambda_repo = Path(__file__).resolve().parents[1]
    distributed_repo = args.distributedscnot_root.resolve()
    for path in (sclambda_repo, distributed_repo, sclambda_repo / "scripts"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))

    import anndata as ad
    import torch
    from sclambda.networks import Net
    from sclambda.retrieval import DeltaRetrievalBank
    from run_sclambda_fixed_split import load_gene_embeddings, load_split
    from benchmark_runs.evaluate_saved_txpert_checkpoints import (
        build_condition_to_de_idx,
        valid_de_gene_indices,
    )

    run_dir = args.sclambda_root / "runs" / args.dataset / f"fold_{args.fold}"
    metadata = load_json(run_dir / "run_metadata.json")
    checkpoint_path = run_dir / "model" / "ckpt.pth"
    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)

    single_gene = args.dataset in {"replogle_k562_essential", "replogle_rpe1_essential", "replogle_62"}
    split = load_split(Path(metadata["split_path"]))
    adata = ad.read_h5ad(metadata["data_path"], backed="r")
    raw_conditions = np.asarray(adata.obs["condition"].astype(str).to_numpy())
    conditions, split_map = build_split_labels(raw_conditions, split, single_gene=single_gene)
    split_labels = np.asarray([split_map[condition] for condition in conditions], dtype=str)
    test_conditions = sorted(set(conditions[split_labels == "test"]) - {"ctrl"})
    if not test_conditions:
        raise ValueError(f"No test perturbations found for {args.dataset} fold {args.fold}")

    embeddings = load_gene_embeddings(Path(metadata["gene_embeddings"]))
    missing = sorted({gene for condition in conditions for gene in condition.split("+") if gene and gene != "ctrl"} - set(embeddings))
    if missing:
        dimension = next(iter(embeddings.values())).shape[0]
        for gene in missing:
            embeddings[gene] = np.zeros(dimension, dtype=np.float32)

    all_control_idx = np.flatnonzero(conditions == "ctrl").astype(np.int64)
    if len(all_control_idx) == 0:
        raise ValueError("No control cells found")
    evaluation_idx = np.flatnonzero((split_labels == "test") | (conditions == "ctrl")).astype(np.int64)
    ctrl_mean, ctrl_sum = mean_and_sum_rows(adata.X, all_control_idx)
    rng = np.random.default_rng(int(metadata["seed"]) + args.fold)
    prediction_control_idx = sample_indices(all_control_idx, args.prediction_control_cells, rng)
    ctrl_centered = dense_rows(adata.X, prediction_control_idx) - ctrl_mean.reshape(1, -1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    retrieval_enabled = bool(metadata.get("retrieval", False))
    net = Net(
        x_dim=adata.n_vars,
        p_dim=next(iter(embeddings.values())).shape[0],
        latent_dim=int(metadata["latent_dim"]),
        hidden_dim=int(metadata["hidden_dim"]),
        retrieval_enabled=retrieval_enabled,
    ).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    net.load_state_dict(checkpoint["Net"])
    net.eval()

    retrieval_bank = None
    if retrieval_enabled:
        bank_keys = []
        bank_deltas = []
        bank_labels = []
        train_mask = split_labels == "train"
        for condition in sorted(set(conditions[train_mask]) - {"ctrl"}):
            condition_mask = train_mask & (conditions == condition)
            if not condition_mask.any():
                continue
            key, _ = perturbation_embedding(condition, embeddings, single_gene=single_gene)
            rows = np.flatnonzero(condition_mask).astype(np.int64)
            delta, _ = mean_and_sum_rows(adata.X, rows)
            bank_keys.append(key)
            bank_deltas.append(delta - ctrl_mean)
            bank_labels.append(condition)
        if bank_keys:
            retrieval_bank = DeltaRetrievalBank(
                top_k=int(metadata.get("retrieval_top_k", 5)),
                temperature=float(metadata.get("retrieval_temperature", 0.1)),
            )
            retrieval_bank.set(np.stack(bank_keys), np.stack(bank_deltas), bank_labels)

    cond2de = build_condition_to_de_idx(adata) if not args.distribution_only else {}
    truth_de = true_de_sets(adata) if not args.distribution_only else {}
    deg_control_idx = sample_indices(all_control_idx, args.deg_control_cells, rng)
    ctrl_sample = dense_rows(adata.X, deg_control_idx) if not args.distribution_only else None
    results: list[dict[str, float]] = []
    de_results: list[dict[str, float]] = []
    pvalue_means: list[float] = []
    distribution_cell_counts: list[int] = []
    for condition_number, condition in enumerate(test_conditions):
        print(f"[lowmem] {args.dataset} fold {args.fold}: {condition} ({condition_number + 1}/{len(test_conditions)})", flush=True)
        pred_matrix = predict_condition(
            net,
            ctrl_centered,
            perturbation_embedding(condition, embeddings, single_gene=single_gene)[0],
            ctrl_mean,
            args.prediction_batch_size,
            device,
            retrieval_bank=retrieval_bank,
        )
        gt_idx = np.flatnonzero(conditions == condition).astype(np.int64)
        result: dict[str, float] = {}
        if not args.distribution_only:
            gt_mean, gt_sum = mean_and_sum_rows(adata.X, gt_idx)
            pred_mean = pred_matrix.mean(axis=0)
            pred_sum = pred_matrix.sum(axis=0, dtype=np.float64).astype(np.float32)
            de_idx = valid_de_gene_indices(cond2de.get(condition, []), len(gt_mean))

            result = {
                "mse": float(np.mean((pred_mean - gt_mean) ** 2)),
                "de_mse": float(np.mean((pred_mean[de_idx] - gt_mean[de_idx]) ** 2)) if len(de_idx) else 0.0,
            }
            result["pcc"] = safe_pearson(gt_mean, pred_mean)
            result["pcc_de"] = safe_pearson(gt_mean[de_idx], pred_mean[de_idx]) if len(de_idx) else 0.0
            gt_log = normalized_log(gt_sum)
            pred_log = normalized_log(pred_sum)
            result["delta_pcc"] = safe_pearson(gt_log - normalized_log(ctrl_sum), pred_log - normalized_log(ctrl_sum))
            result["delta_pcc_de"] = (
                safe_pearson((gt_log - normalized_log(ctrl_sum))[de_idx], (pred_log - normalized_log(ctrl_sum))[de_idx])
                if len(de_idx)
                else 0.0
            )
            true_diff = gt_mean - ctrl_mean
            pred_diff = pred_mean - ctrl_mean
            flips = np.sign(true_diff) != np.sign(pred_diff)
            result["signflip"] = float(np.mean(flips))
            result["signflip_de"] = float(np.mean(flips[de_idx])) if len(de_idx) else 0.0

        if args.pvalue_reference_size > 0:
            reference_pool = evaluation_idx[conditions[evaluation_idx] != condition]
            reference_idx = sample_indices(
                reference_pool,
                args.pvalue_reference_size,
                np.random.default_rng(int(metadata["seed"]) + args.fold + condition_number),
            )
            if len(reference_idx) >= 2:
                reference = dense_rows(adata.X, reference_idx)
                pvalue_mean = approximate_knn_pvalue_mean(pred_matrix, reference)
                if np.isfinite(pvalue_mean):
                    pvalue_means.append(pvalue_mean)
                del reference

        matched_count = min(
            len(pred_matrix),
            len(gt_idx),
            args.distribution_sample_size if args.distribution_sample_size > 0 else min(len(pred_matrix), len(gt_idx)),
        )
        distribution_cell_counts.append(matched_count)
        pred_sample_idx = sample_indices(np.arange(len(pred_matrix)), matched_count, rng)
        truth_sample_idx = sample_indices(gt_idx, matched_count, rng)
        pred_sample = pred_matrix[pred_sample_idx]
        gt_sample = dense_rows(adata.X, truth_sample_idx)
        if len(pred_sample) and len(gt_sample):
            result.update(
                {
                    key.removeprefix("test/"): value
                    for key, value in approximate_distribution_metrics(
                        pred_sample,
                        gt_sample,
                        0,
                        seed=args.fold + condition_number,
                    ).items()
                }
            )

        if not args.distribution_only:
            truth = truth_de.get(condition, set())
            if truth:
                predicted = effect_rank_de(pred_matrix, ctrl_sample, len(truth))
                scores = score_de(predicted, truth, adata.n_vars)
                de_results.append(scores)
        results.append(result)
        del pred_matrix, gt_sample
        if device.type == "cuda":
            torch.cuda.empty_cache()

    metrics = {
        "dataset": args.dataset,
        "model": "sclambda",
        "fold": args.fold,
        "test/n_test_conditions": len(test_conditions),
        "test/n_test_cells": int(np.sum(split_labels == "test")),
        "test/n_control_cells": int(len(all_control_idx)),
        "test/prediction_control_cells": int(len(prediction_control_idx)),
        "test/deg_control_cells": int(len(deg_control_idx)),
        "test/pvalue_skipped": True,
        "test/distribution_metrics_approximate": args.distribution_sample_size > 0,
        "test/distribution_sample_size": args.distribution_sample_size,
        "test/distribution_equal_cell_counts": True,
        "test/distribution_cells_per_condition_min": min(distribution_cell_counts) if distribution_cell_counts else 0,
        "test/distribution_cells_per_condition_mean": float(np.mean(distribution_cell_counts)) if distribution_cell_counts else 0.0,
        "test/distribution_cells_per_condition_max": max(distribution_cell_counts) if distribution_cell_counts else 0,
        "test/pvalue_reference_size": args.pvalue_reference_size,
        "test/distribution_only": args.distribution_only,
        "checkpoint_path": str(checkpoint_path),
        "data_path": str(metadata["data_path"]),
        "split_path": str(metadata["split_path"]),
        "missing_embedding_count": len(missing),
    }
    if pvalue_means:
        metrics["test/avg_pvalue"] = float(np.mean(pvalue_means))
        metrics["test/pvalue_skipped"] = False
    if not args.distribution_only:
        metrics.update({
            "test/mse": float(np.mean([row["mse"] for row in results])),
            "test/de_mse": float(np.mean([row["de_mse"] for row in results])),
            "test/pseudo_bulked_pcc": float(np.mean([row["pcc"] for row in results])),
            "test/pseudo_bulked_pcc_de": float(np.mean([row["pcc_de"] for row in results])),
            "test/pseudo_bulked_delta_pcc": float(np.mean([row["delta_pcc"] for row in results])),
            "test/pseudo_bulked_delta_pcc_de": float(np.mean([row["delta_pcc_de"] for row in results])),
            "test/signflip_percentage": float(np.mean([row["signflip"] for row in results])),
            "test/singflip_percentage_de": float(np.mean([row["signflip_de"] for row in results])),
            "test/n_de_conditions": len(cond2de),
            "test/deg_method": "top absolute predicted mean effect; p-values skipped",
        })
    for metric in ("test/wass2_dist", "test/emd_dist", "test/sinkhorn_dist", "test/sliced_wasserstein_dist", "test/mmd"):
        short = metric.removeprefix("test/")
        values = [row[short] for row in results if short in row]
        if values:
            metrics[metric] = float(np.mean(values))
    for metric in (
        "test/deg_overlap", "test/deg_accuracy", "test/deg_precision", "test/deg_recall",
        "test/deg_f1", "test/deg_jaccard", "test/deg_true_count", "test/deg_predicted_count",
    ):
        values = [row[metric] for row in de_results if metric in row]
        if values:
            metrics[metric] = float(np.mean(values))
    if not args.distribution_only:
        metrics["test/deg_scored_conditions"] = len(de_results)
    output_path = args.output_root / "runs" / args.dataset / f"fold_{args.fold}" / "sclambda_test_metrics.json"
    write_json(output_path, metrics)
    print(json.dumps(metrics, indent=2, allow_nan=True), flush=True)
    adata.file.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
