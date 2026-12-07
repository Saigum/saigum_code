from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


MODELS = [
    "baseline",
    "retrieval",
    "retrieval_composed_delta",
    "retrieval_full",
    "retrieval_no_prior",
    "retrieval_only",
    "retrieval_only_metric_pretrain_finetune",
    "retrieval_only_metric_pretrain_freeze",
    "retrieval_only_metric_pretrain_finetune_long",
    "retrieval_only_metric_pretrain_freeze_long",
    "retrieval_uniform_fusion",
    "gears",
    "txpert",
]
MODEL_COLORS = {
    "baseline": "#4C78A8",
    "retrieval": "#F58518",
    "retrieval_composed_delta": "#72B7B2",
    "retrieval_full": "#4C78A8",
    "retrieval_no_prior": "#54A24B",
    "retrieval_only": "#E45756",
    "retrieval_only_metric_pretrain_finetune": "#C44E52",
    "retrieval_only_metric_pretrain_freeze": "#8172B2",
    "retrieval_only_metric_pretrain_finetune_long": "#8C564B",
    "retrieval_only_metric_pretrain_freeze_long": "#9467BD",
    "retrieval_uniform_fusion": "#B279A2",
    "gears": "#9D755D",
    "txpert": "#FF9DA6",
}
HIGHER_BETTER_METRICS = [
    "test/pseudo_bulked_pcc",
    "test/pseudo_bulked_delta_pcc",
    "test/pseudo_bulked_pcc_de",
    "test/pseudo_bulked_delta_pcc_de",
    "txpert/test_fast_retrieval",
]
LOWER_BETTER_METRICS = [
    "test/wass2_dist",
    "test/mse",
    "test/de_mse",
]
DATASETS = ["adamson", "dixit", "norman"]


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if fieldnames:
            writer.writeheader()
            writer.writerows(rows)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as handle:
        json.dump(payload, handle, indent=2)


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with open(path, "r", newline="") as handle:
        return list(csv.DictReader(handle))


def to_float_or_str(value: str) -> Any:
    if value == "" or value is None:
        return None
    try:
        value_f = float(value)
        if math.isnan(value_f):
            return None
        return value_f
    except (TypeError, ValueError):
        return value


def normalize_rows(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    return [{key: to_float_or_str(value) for key, value in row.items()} for row in rows]


def aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["dataset"]), str(row["model"]))].append(row)

    summary_rows: list[dict[str, Any]] = []
    for (dataset, model), group_rows in sorted(grouped.items()):
        summary: dict[str, Any] = {
            "dataset": dataset,
            "model": model,
            "num_completed_folds": len(group_rows),
        }
        metric_keys = [key for key in group_rows[0] if key not in {"dataset", "model", "fold", "source_path", "metrics_path"}]
        for key in metric_keys:
            values = []
            for row in group_rows:
                value = row.get(key)
                if isinstance(value, (int, float)) and not math.isnan(float(value)):
                    values.append(float(value))
            if not values:
                continue
            mean_value = sum(values) / len(values)
            var_value = sum((value - mean_value) ** 2 for value in values) / len(values)
            summary[f"{key}_mean"] = mean_value
            summary[f"{key}_std"] = math.sqrt(var_value)
        summary_rows.append(summary)
    return summary_rows


def plot_metric_panel(
    ax: Any,
    *,
    dataset: str,
    summary_by_model: dict[str, dict[str, Any]],
    metrics: list[str],
    title: str,
) -> None:
    present_models = [model for model in MODELS if model in summary_by_model]
    available_metrics = [metric for metric in metrics if any(f"{metric}_mean" in summary_by_model.get(model, {}) for model in present_models)]
    if not available_metrics:
        ax.set_axis_off()
        ax.set_title(f"{dataset}: {title}\n(no metrics available)")
        return

    x = np.arange(len(available_metrics))
    width = min(0.8 / max(len(present_models), 1), 0.12)
    offsets = [(idx - (len(present_models) - 1) / 2.0) * width for idx in range(len(present_models))]

    for idx, model in enumerate(present_models):
        model_summary = summary_by_model.get(model, {})
        means = [model_summary.get(f"{metric}_mean", np.nan) for metric in available_metrics]
        stds = [model_summary.get(f"{metric}_std", 0.0) for metric in available_metrics]
        bars = ax.bar(
            x + offsets[idx],
            means,
            width=width,
            yerr=stds,
            capsize=3,
            label=model,
            color=MODEL_COLORS.get(model, "#777777"),
            alpha=0.9,
        )
        for bar, mean in zip(bars, means):
            if not np.isnan(mean):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height(),
                    f"{mean:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=6,
                    rotation=90,
                )

    ax.set_xticks(x)
    ax.set_xticklabels(
        [metric.replace("test/", "").replace("pseudo_bulked_", "").replace("txpert/", "").replace("_", "\n") for metric in available_metrics],
        fontsize=8,
    )
    ax.set_title(f"{dataset}: {title}")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8, ncols=3)


def make_plots(summary_rows: list[dict[str, Any]], plot_dir: Path) -> None:
    plot_dir.mkdir(parents=True, exist_ok=True)
    by_dataset: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in summary_rows:
        by_dataset[str(row["dataset"])][str(row["model"])] = row

    for dataset, summary_by_model in sorted(by_dataset.items()):
        fig, axes = plt.subplots(2, 1, figsize=(16, 11))
        plot_metric_panel(
            axes[0],
            dataset=dataset,
            summary_by_model=summary_by_model,
            metrics=HIGHER_BETTER_METRICS,
            title="Fold-averaged higher-is-better metrics",
        )
        plot_metric_panel(
            axes[1],
            dataset=dataset,
            summary_by_model=summary_by_model,
            metrics=LOWER_BETTER_METRICS,
            title="Fold-averaged lower-is-better metrics",
        )
        fig.tight_layout()
        fig.savefig(plot_dir / f"{dataset}_retrieval_family_with_txpert_and_ablations.png", dpi=200, bbox_inches="tight")
        plt.close(fig)


def verify_splits(
    *,
    canonical_root: Path,
    ablation_root: Path,
    datasets: list[str],
    n_folds: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for dataset in datasets:
        for fold_idx in range(n_folds):
            canonical_path = canonical_root / dataset / f"fold_{fold_idx}.json"
            ablation_path = ablation_root / dataset / f"fold_{fold_idx}.json"
            canonical_hash = hashlib.sha256(canonical_path.read_bytes()).hexdigest()
            ablation_hash = hashlib.sha256(ablation_path.read_bytes()).hexdigest()
            rows.append(
                {
                    "dataset": dataset,
                    "fold": fold_idx,
                    "canonical_path": str(canonical_path),
                    "ablation_path": str(ablation_path),
                    "canonical_hash": canonical_hash,
                    "ablation_hash": ablation_hash,
                    "same_bytes": canonical_hash == ablation_hash,
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge current retrieval-family+TxPert report with retrieval-prior ablations.")
    parser.add_argument(
        "--base-report-root",
        default=str(REPO_ROOT / "benchmark_runs" / "retrieval_family_results_three_datasets_with_txpert"),
    )
    parser.add_argument(
        "--ablation-report-root",
        default=str(REPO_ROOT / "benchmark_runs" / "fivefold_retrieval_prior_ablations" / "retrieval_prior_ablations_gnode075" / "reports"),
    )
    parser.add_argument(
        "--canonical-split-root",
        default=str(REPO_ROOT / "benchmark_runs" / "retrieval_otgenepert_task_benchmark" / "splits"),
    )
    parser.add_argument(
        "--ablation-split-root",
        default=str(REPO_ROOT / "benchmark_runs" / "fivefold_retrieval_prior_ablations" / "retrieval_prior_ablations_gnode075" / "splits"),
    )
    parser.add_argument(
        "--report-root",
        default=str(REPO_ROOT / "benchmark_runs" / "retrieval_family_results_three_datasets_with_txpert_and_ablations"),
    )
    parser.add_argument("--n-folds", type=int, default=5)
    args = parser.parse_args()

    base_report_root = Path(args.base_report_root).resolve()
    ablation_report_root = Path(args.ablation_report_root).resolve()
    canonical_split_root = Path(args.canonical_split_root).resolve()
    ablation_split_root = Path(args.ablation_split_root).resolve()
    report_root = Path(args.report_root).resolve()
    report_root.mkdir(parents=True, exist_ok=True)

    base_rows = normalize_rows(read_csv_rows(base_report_root / "fold_metrics.csv"))
    ablation_rows = normalize_rows(read_csv_rows(ablation_report_root / "fold_metrics.csv"))
    fold_rows = base_rows + ablation_rows
    summary_rows = aggregate(fold_rows)
    split_verification = verify_splits(
        canonical_root=canonical_split_root,
        ablation_root=ablation_split_root,
        datasets=DATASETS,
        n_folds=args.n_folds,
    )

    write_csv(report_root / "fold_metrics.csv", fold_rows)
    write_json(report_root / "fold_metrics.json", fold_rows)
    write_csv(report_root / "summary_metrics.csv", summary_rows)
    write_json(report_root / "summary_metrics.json", summary_rows)
    write_json(report_root / "collection_failures.json", [])
    write_json(report_root / "split_verification.json", split_verification)
    make_plots(summary_rows, report_root / "plots")


if __name__ == "__main__":
    main()
