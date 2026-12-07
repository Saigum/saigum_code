from __future__ import annotations

import argparse
import csv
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

from benchmark_runs.otgenepert_benchmark_common import DATASET_SPECS


MODELS = ["baseline", "retrieval"]
HIGHER_BETTER_METRICS = [
    "test/pseudo_bulked_pcc",
    "test/pseudo_bulked_delta_pcc",
    "test/pseudo_bulked_pcc_de",
    "test/pseudo_bulked_delta_pcc_de",
]
LOWER_BETTER_METRICS = [
    "test/wass2_dist",
    "test/mse",
    "test/de_mse",
]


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


def load_fold_rows(output_root: Path, datasets: list[str], models: list[str], n_folds: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    fold_rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for dataset in datasets:
        for model in models:
            for fold_idx in range(n_folds):
                metrics_path = output_root / "runs" / dataset / model / f"fold_{fold_idx}" / "ot_gene_pert_metrics.json"
                if not metrics_path.exists():
                    failures.append(
                        {
                            "dataset": dataset,
                            "model": model,
                            "fold": fold_idx,
                            "reason": "missing_metrics",
                            "metrics_path": str(metrics_path),
                        }
                    )
                    continue
                with open(metrics_path, "r") as handle:
                    metrics = json.load(handle)
                row = {
                    "dataset": dataset,
                    "model": model,
                    "fold": fold_idx,
                    "metrics_path": str(metrics_path),
                }
                row.update(metrics)
                fold_rows.append(row)
    return fold_rows, failures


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
        metric_keys = [key for key in group_rows[0] if key not in {"dataset", "model", "fold", "metrics_path"}]
        for key in metric_keys:
            values = [float(row[key]) for row in group_rows if isinstance(row[key], (int, float))]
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
    lower_is_better: bool,
) -> None:
    available_metrics = [metric for metric in metrics if any(f"{metric}_mean" in summary_by_model.get(model, {}) for model in MODELS)]
    if not available_metrics:
        ax.set_axis_off()
        ax.set_title(f"{title}\n(no metrics available)")
        return

    x = np.arange(len(available_metrics))
    width = 0.35
    colors = {"baseline": "#4C78A8", "retrieval": "#F58518"}

    for idx, model in enumerate(MODELS):
        model_summary = summary_by_model.get(model, {})
        means = [model_summary.get(f"{metric}_mean", np.nan) for metric in available_metrics]
        stds = [model_summary.get(f"{metric}_std", 0.0) for metric in available_metrics]
        offset = (-width / 2) if model == "baseline" else (width / 2)
        bars = ax.bar(x + offset, means, width=width, yerr=stds, capsize=4, label=model, color=colors[model], alpha=0.9)
        for bar, mean in zip(bars, means):
            if not np.isnan(mean):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{mean:.3f}", ha="center", va="bottom", fontsize=8, rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels([metric.replace("test/", "").replace("pseudo_bulked_", "").replace("_", "\n") for metric in available_metrics], fontsize=8)
    ax.set_title(f"{dataset}: {title}\n({'lower' if lower_is_better else 'higher'} is better)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()


def make_plots(summary_rows: list[dict[str, Any]], plot_dir: Path) -> None:
    plot_dir.mkdir(parents=True, exist_ok=True)
    by_dataset: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in summary_rows:
        by_dataset[str(row["dataset"])][str(row["model"])] = row

    for dataset, summary_by_model in sorted(by_dataset.items()):
        fig, axes = plt.subplots(2, 1, figsize=(12, 10))
        plot_metric_panel(
            axes[0],
            dataset=dataset,
            summary_by_model=summary_by_model,
            metrics=HIGHER_BETTER_METRICS,
            title="Fold-averaged higher-is-better metrics",
            lower_is_better=False,
        )
        plot_metric_panel(
            axes[1],
            dataset=dataset,
            summary_by_model=summary_by_model,
            metrics=LOWER_BETTER_METRICS,
            title="Fold-averaged lower-is-better metrics",
            lower_is_better=True,
        )
        fig.tight_layout()
        fig.savefig(plot_dir / f"{dataset}_baseline_vs_retrieval_fold_averaged.png", dpi=200, bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect fivefold OTGenePert/retrieval results into CSV/JSON and plot fold-averaged comparisons.")
    parser.add_argument(
        "--output-root",
        required=True,
        help="Benchmark root containing runs/<dataset>/<model>/fold_k/ot_gene_pert_metrics.json",
    )
    parser.add_argument(
        "--report-root",
        default=None,
        help="Where to write aggregated CSV/JSON and plots. Defaults to <output-root>/reports.",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["adamson", "norman", "dixit"],
        choices=sorted(DATASET_SPECS.keys()),
    )
    parser.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    parser.add_argument("--n-folds", type=int, default=5)
    args = parser.parse_args()

    output_root = Path(args.output_root).resolve()
    report_root = Path(args.report_root).resolve() if args.report_root else (output_root / "reports")
    report_root.mkdir(parents=True, exist_ok=True)

    datasets = list(dict.fromkeys(args.datasets))
    models = list(dict.fromkeys(args.models))
    fold_rows, failures = load_fold_rows(output_root, datasets, models, args.n_folds)
    summary_rows = aggregate(fold_rows) if fold_rows else []

    write_csv(report_root / "fold_metrics.csv", fold_rows)
    write_json(report_root / "fold_metrics.json", fold_rows)
    write_csv(report_root / "summary_metrics.csv", summary_rows)
    write_json(report_root / "summary_metrics.json", summary_rows)
    write_json(report_root / "collection_failures.json", failures)
    make_plots(summary_rows, report_root / "plots")


if __name__ == "__main__":
    main()
