#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


DEFAULT_RUN_NAME = "adamson_norman_dixit_rerun_20260630"
DEFAULT_DATASETS = ("adamson", "dixit", "norman")
MODELS = ("baseline", "retrieval", "gears", "txpert")
MODEL_COLORS = {
    "baseline": "#4C78A8",
    "retrieval": "#F58518",
    "gears": "#54A24B",
    "txpert": "#E45756",
}
CLASSIC_HIGHER_BETTER = [
    "test/pseudo_bulked_pcc",
    "test/pseudo_bulked_delta_pcc",
    "test/pseudo_bulked_pcc_de",
    "test/pseudo_bulked_delta_pcc_de",
]
CLASSIC_LOWER_BETTER = [
    "test/wass2_dist",
    "test/mse",
    "test/de_mse",
]
TXPERT_METRICS = [
    "txpert/test_fast_retrieval",
    "txpert/test_pearson_delta",
    "txpert/val_pearson_delta",
]


def read_csv_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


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


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(payload, handle, indent=2)


def parse_float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(out):
        return None
    return out


def last_nonempty_numeric(rows: list[dict[str, Any]], key: str) -> float | None:
    for row in reversed(rows):
        value = parse_float(row.get(key))
        if value is not None:
            return value
    return None


def load_existing_fold_rows(path: Path) -> list[dict[str, Any]]:
    rows = read_csv_rows(path)
    for row in rows:
        if "fold" in row:
            row["fold"] = int(row["fold"])
    return rows


def load_txpert_rows(
    run_root: Path,
    datasets: list[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    status_path = run_root / "node_local_orchestrator_gat" / "task_status.csv"
    status_rows = read_csv_rows(status_path)
    failures: list[dict[str, Any]] = []
    fold_rows: list[dict[str, Any]] = []

    for status_row in status_rows:
        dataset = str(status_row["dataset"])
        if dataset not in datasets:
            continue
        fold = int(status_row["fold"])
        run_output_dir = Path(status_row["run_output_dir"])
        metrics_path = run_output_dir / "lightning_logs" / "version_1" / "metrics.csv"
        if not metrics_path.exists():
            failures.append(
                {
                    "dataset": dataset,
                    "model": "txpert",
                    "fold": fold,
                    "reason": "missing_metrics_csv",
                    "path": str(metrics_path),
                    "task_status": status_row.get("status", ""),
                }
            )
            continue
        metric_rows = read_csv_rows(metrics_path)
        row = {
            "dataset": dataset,
            "model": "txpert",
            "fold": fold,
            "source_path": str(metrics_path),
            "txpert/task_status": status_row.get("status", ""),
            "txpert/test_fast_retrieval": last_nonempty_numeric(metric_rows, "test_fast_retrieval"),
            "txpert/test_pearson_delta": last_nonempty_numeric(metric_rows, "test_pearson_delta"),
            "txpert/val_pearson_delta": last_nonempty_numeric(metric_rows, "val_pearson_delta"),
        }
        # Treat TxPert's delta-pearson as comparable to the benchmark delta-PCC
        # so it appears in the shared model comparison panels.
        row["test/pseudo_bulked_delta_pcc"] = row["txpert/test_pearson_delta"]
        fold_rows.append(row)

    fold_rows.sort(key=lambda row: (str(row["dataset"]), str(row["model"]), int(row["fold"])))
    return fold_rows, failures


def aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["dataset"]), str(row["model"]))].append(row)

    summary_rows: list[dict[str, Any]] = []
    non_metric_keys = {"dataset", "model", "fold", "source_path"}
    for (dataset, model), group_rows in sorted(grouped.items()):
        summary: dict[str, Any] = {
            "dataset": dataset,
            "model": model,
            "num_completed_folds": len(group_rows),
        }
        metric_keys: list[str] = []
        for row in group_rows:
            for key in row:
                if key not in non_metric_keys and key not in metric_keys:
                    metric_keys.append(key)
        for key in metric_keys:
            numeric_values = []
            text_values = []
            for row in group_rows:
                value = row.get(key)
                numeric_value = parse_float(value)
                if numeric_value is not None:
                    numeric_values.append(numeric_value)
                elif value not in (None, ""):
                    text_values.append(str(value))
            if numeric_values:
                mean_value = sum(numeric_values) / len(numeric_values)
                var_value = sum((value - mean_value) ** 2 for value in numeric_values) / len(numeric_values)
                summary[f"{key}_mean"] = mean_value
                summary[f"{key}_std"] = math.sqrt(var_value)
            elif text_values:
                summary[key] = ",".join(sorted(set(text_values)))
        summary_rows.append(summary)
    return summary_rows


def plot_metric_panel(
    ax: Any,
    *,
    summary_by_model: dict[str, dict[str, Any]],
    metrics: list[str],
    title: str,
) -> None:
    available_metrics = [
        metric
        for metric in metrics
        if any(f"{metric}_mean" in summary_by_model.get(model, {}) for model in MODELS)
    ]
    if not available_metrics:
        ax.set_axis_off()
        ax.set_title(f"{title}\n(no metrics available)")
        return

    x = np.arange(len(available_metrics))
    width = 0.18
    offsets = {
        "baseline": -1.5 * width,
        "retrieval": -0.5 * width,
        "gears": 0.5 * width,
        "txpert": 1.5 * width,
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
            capsize=3,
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
        [metric.replace("test/", "").replace("txpert/", "").replace("pseudo_bulked_", "").replace("_", "\n") for metric in available_metrics],
        fontsize=8,
    )
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()


def make_plots(summary_rows: list[dict[str, Any]], plot_dir: Path) -> None:
    plot_dir.mkdir(parents=True, exist_ok=True)
    by_dataset: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in summary_rows:
        by_dataset[str(row["dataset"])][str(row["model"])] = row

    for dataset, summary_by_model in sorted(by_dataset.items()):
        fig, axes = plt.subplots(3, 1, figsize=(13, 14))
        plot_metric_panel(
            axes[0],
            summary_by_model=summary_by_model,
            metrics=CLASSIC_HIGHER_BETTER,
            title=f"{dataset}: Higher-is-better metrics",
        )
        plot_metric_panel(
            axes[1],
            summary_by_model=summary_by_model,
            metrics=CLASSIC_LOWER_BETTER,
            title=f"{dataset}: Lower-is-better metrics",
        )
        plot_metric_panel(
            axes[2],
            summary_by_model=summary_by_model,
            metrics=TXPERT_METRICS,
            title=f"{dataset}: TxPert-available metrics",
        )
        fig.tight_layout()
        fig.savefig(plot_dir / f"{dataset}_baseline_vs_retrieval_vs_gears_vs_txpert.png", dpi=200, bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Append TxPert fixed-split metrics to an existing retrieval_gears_otgenepert collection."
    )
    parser.add_argument(
        "--existing-report-root",
        type=Path,
        default=Path("retrieval_gears_otgenepert"),
        help="Folder containing existing fold_metrics.csv and summary_metrics.csv.",
    )
    parser.add_argument(
        "--run-root",
        type=Path,
        default=Path("runs") / "fivefold_fixed_splits" / DEFAULT_RUN_NAME,
        help="TxPert fixed-split run root.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("retrieval_gears_otgenepert_txpert"),
        help="Where to write the merged collection.",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=list(DEFAULT_DATASETS),
        help="Datasets to include.",
    )
    args = parser.parse_args()

    datasets = list(dict.fromkeys(args.datasets))
    existing_fold_rows = load_existing_fold_rows(args.existing_report_root / "fold_metrics.csv")
    existing_fold_rows = [row for row in existing_fold_rows if str(row.get("dataset")) in datasets]

    txpert_rows, failures = load_txpert_rows(args.run_root, datasets)
    merged_fold_rows = existing_fold_rows + txpert_rows
    merged_summary_rows = aggregate(merged_fold_rows)

    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)

    write_csv(output_root / "fold_metrics.csv", merged_fold_rows)
    write_json(output_root / "fold_metrics.json", merged_fold_rows)
    write_csv(output_root / "summary_metrics.csv", merged_summary_rows)
    write_json(output_root / "summary_metrics.json", merged_summary_rows)
    write_json(output_root / "collection_failures.json", failures)
    write_csv(output_root / "txpert_fold_metrics.csv", txpert_rows)
    write_csv(
        output_root / "txpert_summary_metrics.csv",
        [row for row in merged_summary_rows if str(row.get("model")) == "txpert"],
    )
    make_plots(merged_summary_rows, output_root / "plots")


if __name__ == "__main__":
    main()
