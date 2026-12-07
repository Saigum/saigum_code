#!/usr/bin/env python3
"""Analyze fitted delta coefficients against donor/prediction directions.

This is a post-hoc oracle analysis.  Coefficients were fitted using the held
out target, so the output describes the geometry of the response bank rather
than a deployable predictor.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmark_runs.diagnose_delta_bank_representability import (  # noqa: E402
    E0_ROOT,
    SPLIT_ROOT,
    _load_data,
)


DATASETS = ("adamson", "norman", "replogle_k562_essential", "replogle_rpe1_essential")
METHODS = ("signed_ridge", "convex_simplex")
DEFAULT_COEFFICIENT_ROOT = REPO_ROOT / "benchmark_runs" / "delta_bank_representability" / "v1"
DEFAULT_OUTPUT = REPO_ROOT / "benchmark_runs" / "delta_coefficient_direction_analysis" / "v1"


def _canonical_condition(condition: str) -> str:
    parts = sorted(part.lower() for part in str(condition).split("+") if part.lower() != "ctrl")
    return "+".join(parts)


def _rank(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values), dtype=np.float64)
    sorted_values = values[order]
    start = 0
    while start < len(values):
        stop = start + 1
        while stop < len(values) and sorted_values[stop] == sorted_values[start]:
            stop += 1
        ranks[order[start:stop]] = 0.5 * (start + stop - 1)
        start = stop
    return ranks


def _corr(left: np.ndarray, right: np.ndarray) -> tuple[float, float]:
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    left = left - left.mean()
    right = right - right.mean()
    denominator = np.linalg.norm(left) * np.linalg.norm(right)
    pearson = float(left.dot(right) / denominator) if denominator > 1e-12 else 0.0
    return pearson, float(_corr_no_center(_rank(np.asarray(left)), _rank(np.asarray(right))))


def _corr_no_center(left: np.ndarray, right: np.ndarray) -> float:
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    left = left - left.mean()
    right = right - right.mean()
    denominator = np.linalg.norm(left) * np.linalg.norm(right)
    return float(left.dot(right) / denominator) if denominator > 1e-12 else 0.0


def _cosines(bank: np.ndarray, vector: np.ndarray) -> np.ndarray:
    bank_norm = np.linalg.norm(bank, axis=1)
    vector_norm = np.linalg.norm(vector)
    denominator = bank_norm * max(vector_norm, 1e-12)
    return np.divide(bank.dot(vector), denominator, out=np.zeros(bank.shape[0]), where=denominator > 1e-12)


def _queries(dataset: str, fold: int, condition_to_index: dict[str, int]) -> tuple[list[str], list[dict[str, Any]]]:
    split = json.loads((SPLIT_ROOT / dataset / f"fold_{fold}.json").read_text())
    train = [str(c) for c in split["train_conds"] if str(c) != "ctrl" and str(c) in condition_to_index]
    train_canonical = {_canonical_condition(c) for c in train}
    rows: list[dict[str, Any]] = []
    for split_name in ("val", "test"):
        for condition in split[f"{split_name}_conds"]:
            condition = str(condition)
            if condition == "ctrl" or condition not in condition_to_index:
                continue
            canonical = _canonical_condition(condition)
            rows.append(
                {
                    "condition": condition,
                    "split": split_name,
                    "index": condition_to_index[condition],
                    # Exact-string leakage was checked by the original run;
                    # this catches equivalent reordered labels as well.
                    "equivalent_train_condition": canonical in train_canonical and condition not in train,
                }
            )
    return train, rows


def _top_indices(values: np.ndarray, k: int) -> np.ndarray:
    k = min(max(int(k), 1), len(values))
    return np.argsort(-values, kind="stable")[:k]


def _query_metrics(
    dataset: str,
    fold: int,
    method: str,
    train_conditions: list[str],
    query: dict[str, Any],
    weights: np.ndarray,
    bank: np.ndarray,
    target: np.ndarray,
    precomputed_direction_target: np.ndarray | None = None,
    precomputed_direction_prediction: np.ndarray | None = None,
    precomputed_prediction: np.ndarray | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    w = np.asarray(weights, dtype=np.float64)
    prediction = precomputed_prediction if precomputed_prediction is not None else w.dot(bank)
    bank_size = bank.shape[0]
    top_k = max(1, int(np.ceil(0.10 * bank_size)))
    abs_w = np.abs(w)
    direction_target = precomputed_direction_target if precomputed_direction_target is not None else _cosines(bank, target)
    direction_prediction = precomputed_direction_prediction if precomputed_direction_prediction is not None else _cosines(bank, prediction)
    # Multiplying a donor by a scalar only changes its direction by sign(w),
    # so avoid materializing one bank-sized contribution matrix per query.
    weight_sign_for_direction = np.sign(w)
    contribution_target = weight_sign_for_direction * direction_target
    contribution_prediction = weight_sign_for_direction * direction_prediction

    top_weight = _top_indices(abs_w, top_k)
    top_direction = _top_indices(direction_target, top_k)
    top_abs_direction = _top_indices(np.abs(direction_target), top_k)
    top_prediction_direction = _top_indices(direction_prediction, top_k)
    top_weight_set = set(top_weight.tolist())
    top_direction_set = set(top_direction.tolist())
    top_abs_direction_set = set(top_abs_direction.tolist())
    active = abs_w > max(abs_w.max() * 1e-4, 1e-8)
    signed_mass = max(abs_w.sum(), 1e-12)
    corr_w_target, spearman_w_target = _corr(w, direction_target)
    corr_abs_w_abs_target, spearman_abs_w_abs_target = _corr(abs_w, np.abs(direction_target))
    corr_w_prediction, spearman_w_prediction = _corr(w, direction_prediction)
    direction_sign = np.sign(direction_target)
    weight_sign = np.sign(w)
    sign_valid = active & (np.abs(direction_target) > 1e-8)
    positive_direction = direction_target > 0
    negative_direction = direction_target < 0

    row = {
        "dataset": dataset,
        "fold": fold,
        "split": query["split"],
        "condition": query["condition"],
        "method": method,
        "bank_size": bank_size,
        "top_k_10pct": top_k,
        "equivalent_train_condition": query["equivalent_train_condition"],
        "active_coefficients": int(active.sum()),
        "coefficient_l1": float(abs_w.sum()),
        "coefficient_sum": float(w.sum()),
        "positive_mass": float(w[w > 0].sum()),
        "negative_mass_abs": float(-w[w < 0].sum()),
        "weight_direction_pearson": corr_w_target,
        "weight_direction_spearman": spearman_w_target,
        "abs_weight_abs_direction_pearson": corr_abs_w_abs_target,
        "abs_weight_abs_direction_spearman": spearman_abs_w_abs_target,
        "weight_prediction_direction_pearson": corr_w_prediction,
        "weight_prediction_direction_spearman": spearman_w_prediction,
        "sign_agreement_weighted": float(np.sum(abs_w[sign_valid] * (weight_sign[sign_valid] == direction_sign[sign_valid])) / max(abs_w[sign_valid].sum(), 1e-12)),
        "sign_agreement_active": float(np.mean(weight_sign[sign_valid] == direction_sign[sign_valid])) if sign_valid.any() else np.nan,
        "negative_weight_given_positive_target_direction": float(np.sum(abs_w[positive_direction & (w < 0)]) / signed_mass),
        "positive_weight_given_negative_target_direction": float(np.sum(abs_w[negative_direction & (w > 0)]) / signed_mass),
        "top10pct_weight_abs_mass": float(abs_w[top_weight].sum() / signed_mass),
        "top10pct_weight_mean_target_cosine": float(np.mean(direction_target[top_weight])),
        "top10pct_weight_abs_weighted_target_cosine": float(np.sum(abs_w[top_weight] * direction_target[top_weight]) / max(abs_w[top_weight].sum(), 1e-12)),
        "top10pct_weight_mean_prediction_cosine": float(np.mean(direction_prediction[top_weight])),
        "top10pct_weight_mean_contribution_target_cosine": float(np.mean(contribution_target[top_weight])),
        "top10pct_weight_mean_contribution_prediction_cosine": float(np.mean(contribution_prediction[top_weight])),
        "top10pct_weight_mass_in_top10pct_positive_direction": float(abs_w[list(top_weight_set & top_direction_set)].sum() / signed_mass),
        "top10pct_weight_mass_in_top10pct_abs_direction": float(abs_w[list(top_weight_set & top_abs_direction_set)].sum() / signed_mass),
        "top10pct_weight_direction_overlap_fraction": float(len(top_weight_set & top_direction_set) / top_k),
        "top10pct_weight_abs_direction_overlap_fraction": float(len(top_weight_set & top_abs_direction_set) / top_k),
        "top10pct_weight_mass_in_top10pct_prediction_direction": float(abs_w[list(top_weight_set & set(top_prediction_direction.tolist()))].sum() / signed_mass),
    }

    bins = np.digitize(direction_target, [-0.2, 0.0, 0.2, 0.5], right=False)
    labels = ("strong_negative", "negative_or_weak", "weak_positive", "positive", "strong_positive")
    bin_rows = []
    for bin_number, label in enumerate(labels):
        selected = bins == bin_number
        if not selected.any():
            continue
        bin_rows.append(
            {
                "dataset": dataset,
                "fold": fold,
                "split": query["split"],
                "condition": query["condition"],
                "method": method,
                "direction_bin": label,
                "donor_count": int(selected.sum()),
                "mean_direction_target": float(direction_target[selected].mean()),
                "mean_weight": float(w[selected].mean()),
                "mean_abs_weight": float(abs_w[selected].mean()),
                "coefficient_mass": float(abs_w[selected].sum() / signed_mass),
                "positive_weight_fraction": float(np.mean(w[selected] > 0)),
                "negative_weight_fraction": float(np.mean(w[selected] < 0)),
                "mean_contribution_target_cosine": float(contribution_target[selected].mean()),
                "mean_contribution_prediction_cosine": float(contribution_prediction[selected].mean()),
            }
        )
    return row, bin_rows


def _run(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    output_root = args.output_root
    coefficient_root = args.coefficient_root
    output_root.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"requested {device}, but CUDA is unavailable")
    rows: list[dict[str, Any]] = []
    bins: list[dict[str, Any]] = []
    for dataset in args.datasets:
        data = _load_data(dataset, output_root)
        for fold in args.folds:
            train_conditions, queries = _queries(dataset, fold, data.condition_to_index)
            bank_indices = [data.condition_to_index[c] for c in train_conditions]
            bank = np.asarray(data.deltas[bank_indices], dtype=np.float64)
            targets = np.asarray(data.deltas[[query["index"] for query in queries]], dtype=np.float64)
            bank_tensor = torch.as_tensor(bank, dtype=torch.float32, device=device)
            target_tensor = torch.as_tensor(targets, dtype=torch.float32, device=device)
            bank_norm_tensor = torch.linalg.vector_norm(bank_tensor, dim=1)
            target_norm_tensor = torch.linalg.vector_norm(target_tensor, dim=1)
            target_dot_tensor = target_tensor @ bank_tensor.T
            target_denominator = target_norm_tensor[:, None].clamp_min(1e-12) * bank_norm_tensor[None, :].clamp_min(1e-12)
            direction_target_matrix = (target_dot_tensor / target_denominator).detach().cpu().numpy().astype(np.float64)
            for method in args.methods:
                coefficient_path = coefficient_root / "folds" / dataset / f"fold_{fold}" / f"coefficients_{method}.npz"
                if not coefficient_path.is_file():
                    raise FileNotFoundError(coefficient_path)
                weights = np.load(coefficient_path)["weights"]
                if weights.shape != (len(queries), len(train_conditions)):
                    raise ValueError(f"{coefficient_path}: weights {weights.shape}, expected {(len(queries), len(train_conditions))}")
                weights_tensor = torch.as_tensor(weights, dtype=torch.float32, device=device)
                prediction_tensor = weights_tensor @ bank_tensor
                prediction_norm_tensor = torch.linalg.vector_norm(prediction_tensor, dim=1)
                prediction_dot_tensor = prediction_tensor @ bank_tensor.T
                prediction_denominator = prediction_norm_tensor[:, None].clamp_min(1e-12) * bank_norm_tensor[None, :].clamp_min(1e-12)
                direction_prediction_matrix = (prediction_dot_tensor / prediction_denominator).detach().cpu().numpy().astype(np.float64)
                predictions = prediction_tensor.detach().cpu().numpy().astype(np.float64)
                for query_number, query in enumerate(queries):
                    target = np.asarray(data.deltas[query["index"]], dtype=np.float64)
                    row, bin_rows = _query_metrics(
                        dataset,
                        fold,
                        method,
                        train_conditions,
                        query,
                        weights[query_number],
                        bank,
                        target,
                        direction_target_matrix[query_number],
                        direction_prediction_matrix[query_number],
                        predictions[query_number],
                    )
                    rows.append(row)
                    bins.extend(bin_rows)
                del weights_tensor, prediction_tensor
            del bank_tensor, target_tensor
            if device.type == "cuda":
                torch.cuda.empty_cache()
    metrics = pd.DataFrame(rows)
    direction_bins = pd.DataFrame(bins)
    metrics.to_csv(output_root / "query_direction_metrics.csv", index=False)
    direction_bins.to_csv(output_root / "direction_bin_summary.csv", index=False)
    summary_cols = [
        "weight_direction_pearson", "weight_direction_spearman", "abs_weight_abs_direction_pearson",
        "abs_weight_abs_direction_spearman", "weight_prediction_direction_pearson",
        "weight_prediction_direction_spearman", "sign_agreement_weighted", "negative_weight_given_positive_target_direction",
        "positive_weight_given_negative_target_direction", "top10pct_weight_abs_mass", "top10pct_weight_abs_weighted_target_cosine",
        "top10pct_weight_mean_contribution_prediction_cosine", "top10pct_weight_mass_in_top10pct_positive_direction",
        "top10pct_weight_mass_in_top10pct_abs_direction", "top10pct_weight_direction_overlap_fraction",
        "top10pct_weight_abs_direction_overlap_fraction", "top10pct_weight_mass_in_top10pct_prediction_direction",
    ]
    summary = metrics.groupby(["dataset", "split", "method", "equivalent_train_condition"], as_index=False)[summary_cols].mean()
    summary.to_csv(output_root / "summary.csv", index=False)
    return metrics, summary


def _write_report(output_root: Path, metrics: pd.DataFrame, summary: pd.DataFrame) -> None:
    lines = [
        "# Delta coefficient–direction analysis",
        "",
        "For each held-out target, this compares fitted donor coefficients with donor–target and donor–prediction cosine directions. The primary top-k statistic uses `k = ceil(0.10 * bank_size)` separately for every fold/dataset.",
        "",
        "This is a target-using oracle analysis; it is not a deployable model. Signed-ridge coefficients are allowed to be negative, so a negative coefficient can intentionally reverse a donor response direction.",
        "",
        "## Summary",
        "",
        "| Dataset | Split | Method | Canonical-equivalent query rows | w/cos(target) Spearman | Weighted sign agreement | Negative mass on positive-direction donors | Top-10% mass in top-10% positive-direction donors | Top-10% overlap |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary.sort_values(["dataset", "split", "method", "equivalent_train_condition"]).itertuples():
        lines.append(
            f"| {row.dataset} | {row.split} | {row.method} | {str(row.equivalent_train_condition)} | {row.weight_direction_spearman:.3f} | {row.sign_agreement_weighted:.3f} | {row.negative_weight_given_positive_target_direction:.3f} | {row.top10pct_weight_mass_in_top10pct_positive_direction:.3f} | {row.top10pct_weight_direction_overlap_fraction:.3f} |"
        )
    lines += [
        "",
        "## Interpretation",
        "",
        "A positive coefficient aligned with a positive donor–target cosine is the simple similarity case. Negative coefficients on positive-direction donors, or positive coefficients on negative-direction donors, indicate cancellation: the raw donor is directionally similar to the target but is subtracted, or directionally opposite but is added, because the bank is correlated and the fit is correcting a response program rather than selecting a nearest neighbor.",
        "",
        "Norman rows with `equivalent_train_condition=True` have a reordered `gene+ctrl`/`ctrl+gene` label also present in training. They are reported rather than silently removed; interpret the canonical-clean subset separately.",
    ]
    (output_root / "REPORT.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--coefficient-root", type=Path, default=DEFAULT_COEFFICIENT_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    metrics, summary = _run(args)
    _write_report(args.output_root, metrics, summary)
    print(f"wrote {len(metrics)} query rows and {len(summary)} summary rows to {args.output_root}")


if __name__ == "__main__":
    main()
