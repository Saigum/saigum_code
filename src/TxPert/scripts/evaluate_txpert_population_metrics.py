#!/usr/bin/env python3
"""Evaluate population-level TxPert predictions.

For every perturbation this computes:

* empirical 2-Wasserstein distance between predicted and real perturbed cells;
* Pearson correlation between predicted and real pseudobulk perturbation deltas.

Both metrics are reported on all genes and on the top DE genes recorded in the
cached H5AD's ``rank_genes_groups_cov_all`` annotation.
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
from collections import defaultdict
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import ot
from scipy.spatial.distance import cdist


DEFAULT_RUN_NAME = "replogle_txpert_fixed_splits_20260726"
DEFAULT_DATASETS = ("replogle_k562_essential", "replogle_rpe1_essential")
DEFAULT_FOLDS = (0, 1, 2, 3, 4)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--txpert-root", type=Path, default=Path("."))
    parser.add_argument("--run-name", default=DEFAULT_RUN_NAME)
    parser.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS))
    parser.add_argument("--models", nargs="+", default=["gat"])
    parser.add_argument("--folds", nargs="+", type=int, default=list(DEFAULT_FOLDS))
    parser.add_argument(
        "--prediction-root",
        type=Path,
        default=None,
        help="Root containing <dataset>/<model>/fold_<n>/test_results.pkl.",
    )
    parser.add_argument(
        "--cache-root",
        type=Path,
        default=None,
        help="Root containing <dataset>/fold_<n>/de_adata_test.h5ad.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Directory for per-fold and aggregate metric files.",
    )
    parser.add_argument(
        "--de-top-k",
        type=int,
        default=20,
        help="Number of ranked DE genes per perturbation; <=0 uses all ranked genes.",
    )
    parser.add_argument(
        "--control-source",
        choices=("dataset", "saved_base_state"),
        default="dataset",
        help=(
            "Use matched real control cells from the cached H5AD, or the control "
            "vectors saved in test_results.pkl."
        ),
    )
    parser.add_argument(
        "--max-w2-samples",
        type=int,
        default=512,
        help="Maximum cells per population for W2; 0 uses every saved cell.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--skip-missing",
        action="store_true",
        help="Continue when a requested prediction or cache artifact is missing.",
    )
    args = parser.parse_args()
    root = args.txpert_root.resolve()
    args.prediction_root = args.prediction_root or (
        root / "runs" / "fivefold_fixed_splits" / args.run_name / "inference_predictions"
    )
    args.cache_root = args.cache_root or (root / "cache" / "fixed_splits")
    args.output_root = args.output_root or (
        root / "runs" / "fivefold_fixed_splits" / args.run_name / "population_metrics"
    )
    return args


def dense_2d(value: Any) -> np.ndarray:
    if hasattr(value, "toarray"):
        value = value.toarray()
    result = np.asarray(value, dtype=np.float32)
    if result.ndim == 1:
        result = result.reshape(1, -1)
    return result


def safe_pearson(x: np.ndarray, y: np.ndarray) -> float | None:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if x.shape != y.shape or x.size == 0:
        return None
    x -= x.mean()
    y -= y.mean()
    denominator = np.linalg.norm(x) * np.linalg.norm(y)
    if not np.isfinite(denominator) or denominator <= 1e-12:
        return None
    result = float(np.dot(x, y) / denominator)
    return result if np.isfinite(result) else None


def condition_parts(condition_name: str) -> tuple[str | None, str]:
    parts = str(condition_name).split("_")
    if len(parts) >= 3:
        return parts[0], parts[1]
    if len(parts) == 2:
        return parts[0], parts[1]
    return None, parts[0]


def valid_indices(indices: Any, n_genes: int) -> np.ndarray:
    values = np.asarray(indices, dtype=np.int64).reshape(-1)
    return values[(values >= 0) & (values < n_genes)]


def load_de_indices(
    adata: ad.AnnData, de_top_k: int, n_genes: int
) -> dict[tuple[str | None, str], np.ndarray]:
    ranked = adata.uns.get("rank_genes_groups_cov_all", {})
    gene_to_index = {str(gene): i for i, gene in enumerate(adata.var_names)}
    # The ranking annotation in these Replogle caches uses Ensembl IDs while
    # the matrix var_names are symbols. Include both identifiers when present.
    for column in ("gene_name", "ensembl_id"):
        if column in adata.var:
            for index, gene in enumerate(adata.var[column].astype(str)):
                gene_to_index.setdefault(gene, index)
    result: dict[tuple[str | None, str], np.ndarray] = {}
    if not hasattr(ranked, "keys"):
        return result
    for key in ranked.keys():
        cell_type, perturbation = condition_parts(str(key))
        names = [str(gene) for gene in ranked[key]]
        indices = [gene_to_index[name] for name in names if name in gene_to_index]
        if de_top_k > 0:
            indices = indices[:de_top_k]
        result[(cell_type, perturbation)] = valid_indices(indices, n_genes)
    return result


def find_cache_path(cache_root: Path, dataset: str, fold: int) -> Path:
    candidates = (
        cache_root / dataset / f"fold_{fold}" / "de_adata_test.h5ad",
        cache_root / dataset / "de_adata_test.h5ad",
        cache_root / f"{dataset}_fold_{fold}" / "de_adata_test.h5ad",
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError("Could not find cache; checked: " + ", ".join(map(str, candidates)))


def load_results(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        payload = pickle.load(handle)
    required = ("output", "ground_truth", "pert_cond_names")
    missing = [key for key in required if key not in payload]
    if missing:
        raise KeyError(f"{path} is missing inference fields: {missing}")
    return payload


def group_results(payload: dict[str, Any]) -> dict[tuple[str, str], np.ndarray]:
    names = np.asarray(payload["pert_cond_names"]).reshape(-1)
    cell_types = np.asarray(payload.get("cell_types", ["unknown"] * len(names))).reshape(-1)
    if len(names) != len(cell_types):
        raise ValueError("pert_cond_names and cell_types have different lengths")
    groups: dict[tuple[str, str], list[int]] = defaultdict(list)
    for index, name in enumerate(names):
        cell_type, perturbation = condition_parts(str(name))
        if perturbation != "ctrl":
            groups[(cell_type or str(cell_types[index]), perturbation)].append(index)
    return {key: np.asarray(indices, dtype=np.int64) for key, indices in groups.items()}


def sample_rows(rows: np.ndarray, max_samples: int, rng: np.random.Generator) -> np.ndarray:
    if max_samples <= 0 or len(rows) <= max_samples:
        return rows
    indices = rng.choice(len(rows), size=max_samples, replace=False)
    return rows[np.sort(indices)]


def empirical_w2(
    predicted: np.ndarray,
    real: np.ndarray,
    max_samples: int,
    rng: np.random.Generator,
) -> float | None:
    if len(predicted) == 0 or len(real) == 0:
        return None
    predicted = sample_rows(predicted, max_samples, rng).astype(np.float64, copy=False)
    real = sample_rows(real, max_samples, rng).astype(np.float64, copy=False)
    cost = cdist(predicted, real, metric="sqeuclidean")
    cost = np.nan_to_num(cost, nan=0.0, posinf=np.finfo(np.float64).max / 4)
    weights_predicted = np.full(len(predicted), 1.0 / len(predicted), dtype=np.float64)
    weights_real = np.full(len(real), 1.0 / len(real), dtype=np.float64)
    squared_w2 = float(ot.emd2(weights_predicted, weights_real, cost))
    return float(np.sqrt(max(squared_w2, 0.0)))


def observation_values(adata: ad.AnnData, column: str, fallback: str) -> np.ndarray:
    if column in adata.obs:
        return adata.obs[column].astype(str).to_numpy()
    return np.full(adata.n_obs, fallback, dtype=object)


def dataset_control_mean(
    adata: ad.AnnData,
    cell_type: str,
    batches: np.ndarray,
    cache: dict[tuple[str, tuple[tuple[str, int], ...]], np.ndarray | None],
) -> np.ndarray | None:
    batch_strings = batches.astype(str)
    cache_key = (
        str(cell_type),
        tuple((batch, int(np.sum(batch_strings == batch))) for batch in np.unique(batch_strings)),
    )
    if cache_key in cache:
        return cache[cache_key]
    conditions = adata.obs["condition"].astype(str).to_numpy()
    control_mask = conditions == "ctrl"
    if not np.any(control_mask):
        cache[cache_key] = None
        return None
    cell_values = observation_values(adata, "cell_line", "unknown")
    if np.all(cell_values == "unknown") and "cell_type" in adata.obs:
        cell_values = observation_values(adata, "cell_type", "unknown")
    cell_mask = cell_values == str(cell_type)
    if not np.any(control_mask & cell_mask):
        cell_mask = np.ones(adata.n_obs, dtype=bool)
    batch_values = observation_values(adata, "batch", "unknown")
    means: list[np.ndarray] = []
    weights: list[int] = []
    for batch in np.unique(batch_strings):
        selected = control_mask & cell_mask & (batch_values == batch)
        if not np.any(selected):
            selected = control_mask & cell_mask
        if np.any(selected):
            means.append(dense_2d(adata[selected].X).mean(axis=0))
            weights.append(int(np.sum(batch_strings == batch)))
    if not means:
        cache[cache_key] = None
        return None
    result = np.average(np.stack(means), axis=0, weights=np.asarray(weights, dtype=np.float64))
    cache[cache_key] = result
    return result


def saved_control_mean(
    base_state: Any, indices: np.ndarray, n_genes: int
) -> np.ndarray | None:
    if base_state is None:
        return None
    values = dense_2d(base_state)
    if values.shape[1] != n_genes:
        raise ValueError(
            "saved_base_state is not in expression space: "
            f"found {values.shape[1]} features, expected {n_genes}. "
            "Use --control-source dataset."
        )
    values = values[indices]
    return values.mean(axis=0) if len(values) else None


def lookup_de(
    de_indices: dict[tuple[str | None, str], np.ndarray],
    cell_type: str,
    perturbation: str,
) -> np.ndarray:
    return de_indices.get((cell_type, perturbation), de_indices.get((None, perturbation), np.array([], dtype=np.int64)))


def evaluate_fold(
    payload: dict[str, Any],
    adata: ad.AnnData,
    de_top_k: int,
    control_source: str,
    max_w2_samples: int,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    predicted = dense_2d(payload["output"])
    real = dense_2d(payload["ground_truth"])
    if predicted.shape != real.shape:
        raise ValueError(f"output and ground_truth shapes differ: {predicted.shape} vs {real.shape}")
    groups = group_results(payload)
    de_indices = load_de_indices(adata, de_top_k, predicted.shape[1])
    base_state = payload.get("base_state")
    batches = np.asarray(payload.get("experimental_batches", ["unknown"] * len(predicted))).reshape(-1)
    control_cache: dict[tuple[str, tuple[tuple[str, int], ...]], np.ndarray | None] = {}
    rows: list[dict[str, Any]] = []
    for (cell_type, perturbation), indices in sorted(groups.items()):
        pred_group = predicted[indices]
        real_group = real[indices]
        de = lookup_de(de_indices, cell_type, perturbation)
        control = (
            saved_control_mean(base_state, indices, predicted.shape[1])
            if control_source == "saved_base_state"
            else dataset_control_mean(adata, cell_type, batches[indices], control_cache)
        )
        pred_bulk = pred_group.mean(axis=0)
        real_bulk = real_group.mean(axis=0)
        row: dict[str, Any] = {
            "cell_type": cell_type,
            "perturbation": perturbation,
            "n_predicted": int(len(pred_group)),
            "n_real": int(len(real_group)),
            "de_gene_count": int(len(de)),
            "w2_all": empirical_w2(pred_group, real_group, max_w2_samples, rng),
            "w2_de": empirical_w2(pred_group[:, de], real_group[:, de], max_w2_samples, rng)
            if len(de)
            else None,
            "pseudobulk_delta_pearson_all": None,
            "pseudobulk_delta_pearson_de": None,
        }
        if control is not None:
            pred_delta = pred_bulk - control
            real_delta = real_bulk - control
            row["pseudobulk_delta_pearson_all"] = safe_pearson(pred_delta, real_delta)
            if len(de):
                row["pseudobulk_delta_pearson_de"] = safe_pearson(pred_delta[de], real_delta[de])
        rows.append(row)
    return rows


def mean_metric(rows: list[dict[str, Any]], key: str) -> float | None:
    values = [float(row[key]) for row in rows if row.get(key) is not None and np.isfinite(row[key])]
    return float(np.mean(values)) if values else None


def summarize_rows(rows: list[dict[str, Any]], dataset: str, model: str, fold: int) -> dict[str, Any]:
    return {
        "dataset": dataset,
        "model": model,
        "fold": fold,
        "n_perturbations": len(rows),
        "n_de_perturbations": sum(row["de_gene_count"] > 0 for row in rows),
        "w2_all_mean": mean_metric(rows, "w2_all"),
        "w2_de_mean": mean_metric(rows, "w2_de"),
        "pseudobulk_delta_pearson_all_mean": mean_metric(rows, "pseudobulk_delta_pearson_all"),
        "pseudobulk_delta_pearson_de_mean": mean_metric(rows, "pseudobulk_delta_pearson_de"),
    }


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        if not rows:
            return
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(payload, handle, indent=2, allow_nan=False)


def main() -> None:
    args = parse_args()
    fold_summaries: list[dict[str, Any]] = []
    rng = np.random.default_rng(args.seed)
    for dataset in args.datasets:
        for model in args.models:
            for fold in args.folds:
                prediction_path = args.prediction_root / dataset / model / f"fold_{fold}" / "test_results.pkl"
                try:
                    cache_path = find_cache_path(args.cache_root, dataset, fold)
                    payload = load_results(prediction_path)
                except (FileNotFoundError, KeyError) as error:
                    if args.skip_missing:
                        print(f"Skipping {dataset}/{model}/fold_{fold}: {error}")
                        continue
                    raise
                print(f"Evaluating {dataset}/{model}/fold_{fold}")
                adata = ad.read_h5ad(cache_path, backed="r")
                try:
                    rows = evaluate_fold(
                        payload,
                        adata,
                        args.de_top_k,
                        args.control_source,
                        args.max_w2_samples,
                        rng,
                    )
                finally:
                    adata.file.close() if adata.isbacked else None
                fold_dir = args.output_root / dataset / model / f"fold_{fold}"
                write_rows(fold_dir / "per_perturbation.csv", rows)
                summary = summarize_rows(rows, dataset, model, fold)
                summary["control_source"] = args.control_source
                summary["de_top_k"] = args.de_top_k
                summary["max_w2_samples"] = args.max_w2_samples
                write_json(fold_dir / "fold_summary.json", summary)
                fold_summaries.append(summary)

    write_rows(args.output_root / "fold_summaries.csv", fold_summaries)
    write_json(args.output_root / "fold_summaries.json", fold_summaries)
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for summary in fold_summaries:
        grouped[(summary["dataset"], summary["model"])].append(summary)
    aggregate_rows: list[dict[str, Any]] = []
    metric_names = (
        "w2_all_mean",
        "w2_de_mean",
        "pseudobulk_delta_pearson_all_mean",
        "pseudobulk_delta_pearson_de_mean",
    )
    for (dataset, model), summaries in sorted(grouped.items()):
        aggregate: dict[str, Any] = {
            "dataset": dataset,
            "model": model,
            "n_folds": len(summaries),
        }
        for metric in metric_names:
            values = [s[metric] for s in summaries if s[metric] is not None]
            aggregate[f"{metric}_mean"] = float(np.mean(values)) if values else None
            aggregate[f"{metric}_std"] = float(np.std(values)) if values else None
        aggregate_rows.append(aggregate)
    write_rows(args.output_root / "aggregate_summary.csv", aggregate_rows)
    write_json(args.output_root / "aggregate_summary.json", aggregate_rows)


if __name__ == "__main__":
    main()
