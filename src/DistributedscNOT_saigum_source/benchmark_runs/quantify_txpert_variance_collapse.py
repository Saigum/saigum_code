#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import math
import pickle
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TXPERT_ROOT = REPO_ROOT / "benchmark_runs" / "txpert_otgenepert_metrics_eval_20260711"
DEFAULT_COMPARISON = REPO_ROOT / "benchmark_runs" / "retrieval_family_results_three_datasets_with_txpert_and_ablations"
DEFAULT_OUTPUT = DEFAULT_COMPARISON / "txpert_variance_collapse"
DATASETS = ["adamson", "dixit", "norman"]
RETRIEVAL_MODELS = {
    "retrieval",
    "retrieval_composed_delta",
    "retrieval_full",
    "retrieval_no_prior",
    "retrieval_only",
    "retrieval_uniform_fusion",
    "retrieval_only_metric_pretrain_finetune",
    "retrieval_only_metric_pretrain_freeze",
    "retrieval_only_metric_pretrain_finetune_long",
    "retrieval_only_metric_pretrain_freeze_long",
}
LOWER_BETTER = {"test/mse", "test/signflip_percentage", "test/wass2_dist", "test/emd_dist", "test/sliced_wasserstein_dist", "test/mmd"}
HIGHER_BETTER = {"test/pseudo_bulked_pcc", "test/pseudo_bulked_delta_pcc"}


def parse_txpert_condition(condition_name: str) -> str:
    parts = str(condition_name).split("_")
    return parts[1] if len(parts) >= 3 else str(condition_name)


def safe_float(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(out) else out


def safe_corr(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if x.shape != y.shape or x.size == 0:
        return 0.0
    x = x - x.mean()
    y = y - y.mean()
    denom = np.linalg.norm(x) * np.linalg.norm(y)
    if not np.isfinite(denom) or denom <= 1e-12:
        return 0.0
    value = float(np.dot(x, y) / denom)
    return value if np.isfinite(value) else 0.0


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if fieldnames:
            writer.writeheader()
            writer.writerows(rows)


def summarize_txpert_predictions(txpert_root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    condition_rows: list[dict[str, Any]] = []
    fold_rows: list[dict[str, Any]] = []
    for dataset in DATASETS:
        for fold_idx in range(5):
            path = txpert_root / "predictions" / dataset / f"fold_{fold_idx}" / "test_results.pkl"
            if not path.exists():
                continue
            with path.open("rb") as handle:
                payload = pickle.load(handle)
            pred = np.asarray(payload["output"], dtype=np.float32)
            truth = np.asarray(payload["ground_truth"], dtype=np.float32)
            base = np.asarray(payload["base_state"], dtype=np.float32)
            conditions = np.asarray([parse_txpert_condition(c) for c in payload["pert_cond_names"]])
            for condition in sorted(set(conditions)):
                if condition == "ctrl":
                    continue
                idx = np.where(conditions == condition)[0]
                if idx.size < 2:
                    continue
                pred_cond = pred[idx]
                truth_cond = truth[idx]
                base_cond = base[idx]
                pred_mean = pred_cond.mean(axis=0)
                truth_mean = truth_cond.mean(axis=0)
                base_mean = base_cond.mean(axis=0)
                true_var = float(truth_cond.var(axis=0).mean())
                pred_var = float(pred_cond.var(axis=0).mean())
                condition_rows.append(
                    {
                        "dataset": dataset,
                        "fold": fold_idx,
                        "condition": condition,
                        "n_cells": int(idx.size),
                        "pred_gene_variance_mean": pred_var,
                        "true_gene_variance_mean": true_var,
                        "pred_true_variance_ratio": pred_var / (true_var + 1e-12),
                        "pseudobulk_mse": float(np.mean((pred_mean - truth_mean) ** 2)),
                        "pseudobulk_pcc": safe_corr(pred_mean, truth_mean),
                        "paired_base_delta_pcc": safe_corr(pred_mean - base_mean, truth_mean - base_mean),
                        "delta_norm_ratio": float(np.linalg.norm(pred_mean - base_mean) / (np.linalg.norm(truth_mean - base_mean) + 1e-12)),
                    }
                )
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in condition_rows:
        grouped[(str(row["dataset"]), int(row["fold"]))].append(row)
    for (dataset, fold_idx), rows in sorted(grouped.items()):
        ratios = np.asarray([float(row["pred_true_variance_ratio"]) for row in rows], dtype=float)
        delta_pcc = np.asarray([float(row["paired_base_delta_pcc"]) for row in rows], dtype=float)
        delta_norm = np.asarray([float(row["delta_norm_ratio"]) for row in rows], dtype=float)
        fold_rows.append(
            {
                "dataset": dataset,
                "fold": fold_idx,
                "num_conditions": len(rows),
                "median_pred_true_variance_ratio": float(np.median(ratios)),
                "mean_pred_true_variance_ratio": float(np.mean(ratios)),
                "max_pred_true_variance_ratio": float(np.max(ratios)),
                "mean_paired_base_delta_pcc": float(np.mean(delta_pcc)),
                "mean_delta_norm_ratio": float(np.mean(delta_norm)),
            }
        )
    return condition_rows, fold_rows


def load_metric_rows(comparison_root: Path) -> list[dict[str, str]]:
    with (comparison_root / "fold_metrics.csv").open() as handle:
        return list(csv.DictReader(handle))


def best_retrieval_by_fold(rows: list[dict[str, str]], metric: str) -> dict[tuple[str, int], tuple[str, float]]:
    higher = metric in HIGHER_BETTER
    out: dict[tuple[str, int], tuple[str, float]] = {}
    for row in rows:
        if row.get("model") not in RETRIEVAL_MODELS:
            continue
        dataset = row.get("dataset", "")
        if dataset not in DATASETS:
            continue
        fold = int(float(row["fold"]))
        value = safe_float(row.get(metric))
        if value is None:
            continue
        key = (dataset, fold)
        if key not in out:
            out[key] = (row["model"], value)
            continue
        _, current = out[key]
        if (higher and value > current) or ((not higher) and value < current):
            out[key] = (row["model"], value)
    return out


def metric_comparison_rows(comparison_root: Path) -> list[dict[str, Any]]:
    rows = load_metric_rows(comparison_root)
    comparisons: list[dict[str, Any]] = []
    for metric in sorted(LOWER_BETTER | HIGHER_BETTER):
        best_retrieval = best_retrieval_by_fold(rows, metric)
        higher = metric in HIGHER_BETTER
        for row in rows:
            if row.get("model") != "txpert" or row.get("dataset") not in DATASETS:
                continue
            dataset = row["dataset"]
            fold = int(float(row["fold"]))
            txpert_value = safe_float(row.get(metric))
            if txpert_value is None or (dataset, fold) not in best_retrieval:
                continue
            retrieval_model, retrieval_value = best_retrieval[(dataset, fold)]
            txpert_wins = txpert_value > retrieval_value if higher else txpert_value < retrieval_value
            comparisons.append(
                {
                    "dataset": dataset,
                    "fold": fold,
                    "metric": metric,
                    "higher_is_better": higher,
                    "txpert": txpert_value,
                    "best_retrieval": retrieval_value,
                    "best_retrieval_model": retrieval_model,
                    "txpert_wins": txpert_wins,
                    "retrieval_advantage": (retrieval_value - txpert_value) if higher else (txpert_value - retrieval_value),
                }
            )
    return comparisons


def aggregate_metric_comparisons(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["dataset"]), str(row["metric"]))].append(row)
    out: list[dict[str, Any]] = []
    for (dataset, metric), group in sorted(grouped.items()):
        advantages = np.asarray([float(row["retrieval_advantage"]) for row in group], dtype=float)
        out.append(
            {
                "dataset": dataset,
                "metric": metric,
                "num_folds": len(group),
                "txpert_wins": sum(1 for row in group if row["txpert_wins"]),
                "retrieval_wins": sum(1 for row in group if not row["txpert_wins"]),
                "mean_retrieval_advantage": float(np.mean(advantages)),
                "median_retrieval_advantage": float(np.median(advantages)),
            }
        )
    return out


def write_markdown(output_dir: Path, fold_rows: list[dict[str, Any]], metric_summary: list[dict[str, Any]]) -> None:
    lines = [
        "# TxPert Variance Collapse Quantification",
        "",
        "TxPert prediction pickles were evaluated by comparing within-condition predicted gene variance against true within-condition gene variance.",
        "",
        "## Variance Collapse",
        "",
        "| dataset | mean median pred/true variance ratio | max fold median ratio | mean delta norm ratio |",
        "|---|---:|---:|---:|",
    ]
    by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in fold_rows:
        by_dataset[str(row["dataset"])].append(row)
    for dataset in DATASETS:
        rows = by_dataset.get(dataset, [])
        if not rows:
            continue
        median_ratios = np.asarray([float(row["median_pred_true_variance_ratio"]) for row in rows])
        norm_ratios = np.asarray([float(row["mean_delta_norm_ratio"]) for row in rows])
        lines.append(
            f"| {dataset} | {float(np.mean(median_ratios)):.3e} | {float(np.max(median_ratios)):.3e} | {float(np.mean(norm_ratios)):.3f} |"
        )
    lines.extend(
        [
            "",
            "## Retrieval Distribution Advantage",
            "",
            "Positive retrieval advantage means the best retrieval-family model beats TxPert on that metric. For lower-is-better metrics, this is `txpert - best_retrieval`; for higher-is-better metrics, this is `best_retrieval - txpert`.",
            "",
            "| dataset | metric | retrieval wins | txpert wins | mean retrieval advantage |",
            "|---|---|---:|---:|---:|",
        ]
    )
    keep_metrics = {"test/wass2_dist", "test/emd_dist", "test/sliced_wasserstein_dist", "test/mmd", "test/pseudo_bulked_delta_pcc", "test/mse"}
    for row in metric_summary:
        if row["metric"] not in keep_metrics:
            continue
        lines.append(
            f"| {row['dataset']} | {row['metric']} | {row['retrieval_wins']} | {row['txpert_wins']} | {row['mean_retrieval_advantage']:.6g} |"
        )
    (output_dir / "txpert_variance_collapse_report.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Quantify TxPert variance collapse and retrieval distribution advantages.")
    parser.add_argument("--txpert-root", type=Path, default=DEFAULT_TXPERT_ROOT)
    parser.add_argument("--comparison-root", type=Path, default=DEFAULT_COMPARISON)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    condition_rows, fold_rows = summarize_txpert_predictions(args.txpert_root)
    comparison_rows = metric_comparison_rows(args.comparison_root)
    metric_summary = aggregate_metric_comparisons(comparison_rows)
    write_csv(args.output_dir / "txpert_condition_variance.csv", condition_rows)
    write_csv(args.output_dir / "txpert_fold_variance_summary.csv", fold_rows)
    write_csv(args.output_dir / "txpert_vs_best_retrieval_fold_metrics.csv", comparison_rows)
    write_csv(args.output_dir / "txpert_vs_best_retrieval_metric_summary.csv", metric_summary)
    write_markdown(args.output_dir, fold_rows, metric_summary)
    print(f"Wrote TxPert variance-collapse report to {args.output_dir}")


if __name__ == "__main__":
    main()
