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


MODELS = ["baseline", "retrieval", "retrieval_composed_delta", "gears", "txpert"]
MODEL_COLORS = {
    "baseline": "#4C78A8",
    "retrieval": "#F58518",
    "retrieval_composed_delta": "#72B7B2",
    "gears": "#54A24B",
    "txpert": "#E45756",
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


def read_csv_rows(path: Path) -> list[dict[str, Any]]:
    with open(path, "r", newline="") as handle:
        return list(csv.DictReader(handle))


def to_float_or_str(value: str) -> Any:
    if value == "" or value is None:
        return None
    try:
        as_float = float(value)
        if math.isnan(as_float):
            return None
        return as_float
    except (TypeError, ValueError):
        return value


def normalize_rows(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for row in rows:
        norm = {key: to_float_or_str(value) for key, value in row.items()}
        normalized.append(norm)
    return normalized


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
        metric_keys = [key for key in group_rows[0] if key not in {"dataset", "model", "fold", "source_path"}]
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
    available_metrics = [
        metric for metric in metrics if any(f"{metric}_mean" in summary_by_model.get(model, {}) for model in MODELS)
    ]
    if not available_metrics:
        ax.set_axis_off()
        ax.set_title(f"{dataset}: {title}\n(no metrics available)")
        return

    x = np.arange(len(available_metrics))
    width = 0.15
    offsets = {
        "baseline": -2 * width,
        "retrieval": -width,
        "retrieval_composed_delta": 0.0,
        "gears": width,
        "txpert": 2 * width,
    }

    for model in MODELS:
        model_summary = summary_by_model.get(model, {})
        means = [model_summary.get(f"{metric}_mean", np.nan) for metric in available_metrics]
        stds = [model_summary.get(f"{metric}_std", 0.0) for metric in available_metrics]
        bars = ax.bar(
            x + offsets[model],
            means,
            width=width,
            yerr=stds,
            capsize=4,
            label=model,
            color=MODEL_COLORS[model],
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
                    fontsize=7,
                    rotation=90,
                )

    ax.set_xticks(x)
    ax.set_xticklabels(
        [metric.replace("test/", "").replace("pseudo_bulked_", "").replace("txpert/", "").replace("_", "\n") for metric in available_metrics],
        fontsize=8,
    )
    ax.set_title(f"{dataset}: {title}")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()


def make_plots(summary_rows: list[dict[str, Any]], plot_dir: Path) -> None:
    plot_dir.mkdir(parents=True, exist_ok=True)
    by_dataset: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in summary_rows:
        by_dataset[str(row["dataset"])][str(row["model"])] = row

    for dataset, summary_by_model in sorted(by_dataset.items()):
        fig, axes = plt.subplots(2, 1, figsize=(14, 10))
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
        fig.savefig(plot_dir / f"{dataset}_baseline_vs_retrieval_vs_composed_vs_gears_vs_txpert.png", dpi=200, bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge retrieval-family results with TxPert into a separate report folder.")
    parser.add_argument(
        "--base-report-root",
        default=str(REPO_ROOT / "benchmark_runs" / "retrieval_family_results_three_datasets"),
        help="Existing report root containing fold_metrics.csv for baseline/retrieval/retrieval_composed_delta/gears.",
    )
    parser.add_argument(
        "--txpert-report-root",
        default="/scratch/saigum/TxPert/retrieval_gears_otgenepert_txpert",
        help="TxPert comparison report root containing txpert_fold_metrics.csv.",
    )
    parser.add_argument(
        "--report-root",
        default=str(REPO_ROOT / "benchmark_runs" / "retrieval_family_results_three_datasets_with_txpert"),
        help="Output folder for merged metrics and plots.",
    )
    args = parser.parse_args()

    base_report_root = Path(args.base_report_root).resolve()
    txpert_report_root = Path(args.txpert_report_root).resolve()
    report_root = Path(args.report_root).resolve()
    report_root.mkdir(parents=True, exist_ok=True)

    base_rows = normalize_rows(read_csv_rows(base_report_root / "fold_metrics.csv"))
    base_rows = [row for row in base_rows if row.get("model") in {"baseline", "retrieval", "retrieval_composed_delta", "gears"}]
    txpert_rows = normalize_rows(read_csv_rows(txpert_report_root / "txpert_fold_metrics.csv"))
    txpert_rows = [row for row in txpert_rows if row.get("model") == "txpert"]

    fold_rows = base_rows + txpert_rows
    summary_rows = aggregate(fold_rows)

    write_csv(report_root / "fold_metrics.csv", fold_rows)
    write_json(report_root / "fold_metrics.json", fold_rows)
    write_csv(report_root / "summary_metrics.csv", summary_rows)
    write_json(report_root / "summary_metrics.json", summary_rows)
    write_json(report_root / "collection_failures.json", [])
    make_plots(summary_rows, report_root / "plots")


if __name__ == "__main__":
    main()
