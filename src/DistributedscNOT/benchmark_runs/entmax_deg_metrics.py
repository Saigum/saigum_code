"""Metrics for comparing predicted and observed differential expression."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np


DEG_METRIC_NAMES = (
    "test/deg_overlap",
    "test/deg_accuracy",
    "test/deg_precision",
    "test/deg_recall",
    "test/deg_f1",
    "test/deg_jaccard",
    "test/deg_true_count",
    "test/deg_predicted_count",
    "test/deg100_delta_pcc",
    "test/deg_100_pcc",
    "test/deg200delta_pcc",
    "test/deg_200delta_pcc",
    "test/deg_200_pcc",
)


def safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    """Return a finite centered Pearson correlation, or 0 for a degenerate pair."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if x.shape != y.shape or x.size < 2:
        return 0.0
    x = x - x.mean()
    y = y - y.mean()
    denominator = float(np.linalg.norm(x) * np.linalg.norm(y))
    if not np.isfinite(denominator) or denominator <= 1e-12:
        return 0.0
    value = float(np.dot(x, y) / denominator)
    return value if np.isfinite(value) else 0.0


def top_welch_genes(
    perturbed: np.ndarray,
    control: np.ndarray,
    top_k: int,
) -> np.ndarray:
    """Rank genes by absolute Welch t-statistic.

    This is the same two-sample differential-expression question for both
    observed test cells and model-generated cells.  The implementation avoids
    materializing p-value arrays and is deterministic under tied statistics.
    """
    perturbed = np.asarray(perturbed, dtype=np.float64)
    control = np.asarray(control, dtype=np.float64)
    if perturbed.ndim != 2 or control.ndim != 2 or perturbed.shape[1] != control.shape[1]:
        raise ValueError("perturbed and control must be two-dimensional with equal gene dimensions")
    if top_k < 1:
        return np.empty(0, dtype=np.int64)
    n_perturbed, n_control = perturbed.shape[0], control.shape[0]
    return top_welch_genes_from_stats(
        n_perturbed=n_perturbed,
        perturbed_mean=perturbed.mean(axis=0),
        perturbed_var=perturbed.var(axis=0, ddof=1) if n_perturbed > 1 else np.zeros(perturbed.shape[1]),
        n_control=n_control,
        control_mean=control.mean(axis=0),
        control_var=control.var(axis=0, ddof=1) if n_control > 1 else np.zeros(control.shape[1]),
        top_k=top_k,
    )


def top_welch_genes_from_stats(
    *,
    n_perturbed: int,
    perturbed_mean: np.ndarray,
    perturbed_var: np.ndarray,
    n_control: int,
    control_mean: np.ndarray,
    control_var: np.ndarray,
    top_k: int,
) -> np.ndarray:
    """Rank genes by Welch statistic from streaming sufficient statistics."""
    perturbed_mean = np.asarray(perturbed_mean, dtype=np.float64).reshape(-1)
    perturbed_var = np.asarray(perturbed_var, dtype=np.float64).reshape(-1)
    control_mean = np.asarray(control_mean, dtype=np.float64).reshape(-1)
    control_var = np.asarray(control_var, dtype=np.float64).reshape(-1)
    if not (perturbed_mean.shape == perturbed_var.shape == control_mean.shape == control_var.shape):
        raise ValueError("Welch sufficient statistics must have equal gene dimensions")
    if top_k < 1:
        return np.empty(0, dtype=np.int64)
    delta = perturbed_mean - control_mean
    if n_perturbed < 2 or n_control < 2:
        statistic = np.abs(delta)
    else:
        standard_error = np.sqrt(
            np.maximum(perturbed_var, 0.0) / n_perturbed
            + np.maximum(control_var, 0.0) / n_control
        )
        statistic = np.divide(
            np.abs(delta),
            standard_error,
            out=np.zeros_like(delta),
            where=standard_error > 1e-12,
        )
        statistic[(standard_error <= 1e-12) & (np.abs(delta) > 1e-12)] = np.inf
    statistic = np.nan_to_num(statistic, nan=-np.inf, posinf=np.inf, neginf=-np.inf)
    order = np.argsort(-statistic, kind="stable")
    return order[: min(int(top_k), order.size)].astype(np.int64, copy=False)


def _as_index_set(indices: Iterable[int], n_genes: int) -> set[int]:
    return {
        int(index)
        for index in indices
        if isinstance(index, (int, np.integer)) and 0 <= int(index) < n_genes
    }


def set_metrics(true_indices: Iterable[int], predicted_indices: Iterable[int], n_genes: int) -> dict[str, float]:
    """Compute set-agreement metrics for one perturbation.

    ``deg_overlap`` is the true-positive count.  ``deg_accuracy`` is binary
    accuracy over all genes; the remaining fields use the usual set-based
    definitions.  Counts are retained because accuracy is dominated by true
    negatives when only a small DEG set is used.
    """
    true_set = _as_index_set(true_indices, n_genes)
    predicted_set = _as_index_set(predicted_indices, n_genes)
    true_count = len(true_set)
    predicted_count = len(predicted_set)
    true_positive = len(true_set & predicted_set)
    false_positive = predicted_count - true_positive
    false_negative = true_count - true_positive
    true_negative = max(n_genes - true_positive - false_positive - false_negative, 0)
    union = len(true_set | predicted_set)

    precision = true_positive / predicted_count if predicted_count else 0.0
    recall = true_positive / true_count if true_count else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    jaccard = true_positive / union if union else 0.0
    accuracy = (true_positive + true_negative) / n_genes if n_genes else 0.0
    return {
        "test/deg_overlap": float(true_positive),
        "test/deg_accuracy": float(accuracy),
        "test/deg_precision": float(precision),
        "test/deg_recall": float(recall),
        "test/deg_f1": float(f1),
        "test/deg_jaccard": float(jaccard),
        "test/deg_true_count": float(true_count),
        "test/deg_predicted_count": float(predicted_count),
    }


def top_k_pcc_metrics(
    predicted_mean: np.ndarray,
    true_mean: np.ndarray,
    control_mean: np.ndarray,
    ranked_true_indices: Iterable[int],
) -> dict[str, float]:
    """Compute expression and centered-delta PCC over true top-K gene ranks."""
    predicted_mean = np.asarray(predicted_mean, dtype=np.float64)
    true_mean = np.asarray(true_mean, dtype=np.float64)
    control_mean = np.asarray(control_mean, dtype=np.float64)
    ranked = np.asarray(list(ranked_true_indices), dtype=np.int64)
    ranked = ranked[(ranked >= 0) & (ranked < predicted_mean.size)]
    if ranked.size == 0:
        return {"pcc": 0.0, "delta_pcc": 0.0}
    return {
        "pcc": safe_pearson(predicted_mean[ranked], true_mean[ranked]),
        "delta_pcc": safe_pearson(
            predicted_mean[ranked] - control_mean[ranked],
            true_mean[ranked] - control_mean[ranked],
        ),
    }


def aggregate_rows(rows: list[dict[str, Any]]) -> dict[str, float]:
    """Average per-condition metric rows, with an explicit scored count."""
    if not rows:
        return {name: 0.0 for name in DEG_METRIC_NAMES} | {"test/deg_scored_conditions": 0.0}
    output: dict[str, float] = {}
    for name in DEG_METRIC_NAMES:
        values = [float(row[name]) for row in rows if name in row and np.isfinite(float(row[name]))]
        output[name] = float(np.mean(values)) if values else 0.0
    output["test/deg_scored_conditions"] = float(len(rows))
    return output
