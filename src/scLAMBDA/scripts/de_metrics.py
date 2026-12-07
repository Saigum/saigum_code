#!/usr/bin/env python3
"""Shared differential-expression overlap metrics for held-out predictions."""

from __future__ import annotations

import re
from typing import Any

import numpy as np


def _condition_from_de_key(key: str) -> str:
    parts = str(key).split("_")
    return parts[1] if len(parts) > 1 else str(key)


def _normalise_condition(condition: str) -> str:
    return "+".join(part for part in str(condition).split("+") if part)


def true_de_sets(adata) -> dict[str, set[int]]:
    """Read the supplied top-20 ground-truth DEG labels and map them to var indices."""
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
        condition = _normalise_condition(_condition_from_de_key(str(key)))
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


def predicted_de_set(predicted: np.ndarray, control: np.ndarray, n_genes: int) -> set[int]:
    """Select the top n_genes predicted DE genes by Welch-test p-value."""
    from scipy.stats import ttest_ind

    predicted = np.asarray(predicted, dtype=np.float32)
    control = np.asarray(control, dtype=np.float32)
    if predicted.ndim != 2 or control.ndim != 2 or predicted.shape[1] != control.shape[1]:
        return set()
    _, pvalues = ttest_ind(predicted, control, axis=0, equal_var=False, nan_policy="omit")
    effect = np.abs(np.nanmean(predicted, axis=0) - np.nanmean(control, axis=0))
    pvalues = np.nan_to_num(pvalues, nan=1.0, posinf=1.0, neginf=0.0)
    effect = np.nan_to_num(effect, nan=0.0, posinf=0.0, neginf=0.0)
    order = np.lexsort((-effect, pvalues))
    return set(int(index) for index in order[: max(0, min(n_genes, predicted.shape[1]))])


def score_de_sets(predicted: set[int], truth: set[int], total_genes: int) -> dict[str, float]:
    intersection = predicted & truth
    union = predicted | truth
    tp = len(intersection)
    fp = len(predicted - truth)
    fn = len(truth - predicted)
    tn = max(0, int(total_genes) - len(union))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (tp + tn) / total_genes if total_genes else 0.0
    return {
        "test/deg_overlap": float(tp),
        "test/deg_accuracy": float(accuracy),
        "test/deg_precision": float(precision),
        "test/deg_recall": float(recall),
        "test/deg_f1": float(f1),
        "test/deg_jaccard": float(tp / len(union)) if union else 0.0,
        "test/deg_true_count": float(len(truth)),
        "test/deg_predicted_count": float(len(predicted)),
    }


def compute_de_metrics(predictions: dict[str, np.ndarray], adata) -> dict[str, Any]:
    """Aggregate DEG scores over predicted perturbations in ``adata``."""
    conditions = adata.obs["condition"].astype(str).to_numpy()
    control = np.asarray(adata[conditions == "ctrl"].X, dtype=np.float32)
    truth_by_condition = true_de_sets(adata)
    per_condition = []
    for condition, prediction in predictions.items():
        truth = truth_by_condition.get(_normalise_condition(condition))
        if not truth:
            continue
        predicted = predicted_de_set(np.asarray(prediction), control, len(truth))
        scores = score_de_sets(predicted, truth, adata.n_vars)
        scores["condition"] = condition
        per_condition.append(scores)
    metric_names = [
        "test/deg_overlap",
        "test/deg_accuracy",
        "test/deg_precision",
        "test/deg_recall",
        "test/deg_f1",
        "test/deg_jaccard",
        "test/deg_true_count",
        "test/deg_predicted_count",
    ]
    result: dict[str, Any] = {name: 0.0 for name in metric_names}
    result["test/deg_scored_conditions"] = len(per_condition)
    if per_condition:
        for name in metric_names:
            result[name] = float(np.mean([row[name] for row in per_condition]))
    result["test/deg_per_condition"] = per_condition
    return result
