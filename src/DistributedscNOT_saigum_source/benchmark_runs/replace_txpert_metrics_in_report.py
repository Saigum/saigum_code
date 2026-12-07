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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Replace sparse TxPert rows in an existing merged report with recalculated TxPert metrics.")
    parser.add_argument("--report-root", required=True)
    parser.add_argument(
        "--txpert-report-root",
        default="benchmark_runs/txpert_otgenepert_metrics_eval_20260711",
    )
    return parser.parse_args()


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="") as handle:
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


def to_float_or_str(value: Any) -> Any:
    if value == "" or value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return value
    if math.isnan(out):
        return None
    return out


def normalize_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{k: to_float_or_str(v) for k, v in row.items()} for row in rows]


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
        excluded = {"dataset", "model", "fold", "source_path", "metrics_path", "prediction_dir", "source_root", "model_label"}
        metric_keys: list[str] = []
        for row in group_rows:
            for key in row:
                if key not in excluded and key not in metric_keys:
                    metric_keys.append(key)
        for key in metric_keys:
            numeric_values = []
            text_values = []
            for row in group_rows:
                value = row.get(key)
                if isinstance(value, (int, float)) and not math.isnan(float(value)):
                    numeric_values.append(float(value))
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
    dataset: str,
    summary_by_model: dict[str, dict[str, Any]],
    metrics: list[str],
    title: str,
) -> None:
    models = [model for model in sorted(summary_by_model) if model in MODEL_COLORS]
    available_metrics = [metric for metric in metrics if any(f"{metric}_mean" in summary_by_model.get(model, {}) for model in models)]
    if not available_metrics:
        ax.set_axis_off()
        ax.set_title(f"{dataset}: {title}\n(no metrics available)")
        return

    x = np.arange(len(available_metrics))
    width = min(0.8 / max(len(models), 1), 0.12)
    offsets = [(idx - (len(models) - 1) / 2.0) * width for idx in range(len(models))]

    for idx, model in enumerate(models):
        model_summary = summary_by_model[model]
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


def resolve_plot_path(plot_dir: Path, dataset: str) -> Path:
    existing = sorted(plot_dir.glob(f"{dataset}_*.png"))
    if len(existing) == 1:
        return existing[0]
    if len(existing) > 1:
        # Prefer current naming if multiple exist, but be deterministic.
        return existing[0]
    return plot_dir / f"{dataset}_updated.png"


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
        fig.savefig(resolve_plot_path(plot_dir, dataset), dpi=200, bbox_inches="tight")
        plt.close(fig)


def main() -> int:
    args = parse_args()
    report_root = Path(args.report_root).resolve()
    txpert_report_root = Path(args.txpert_report_root).resolve()

    report_fold_rows = normalize_rows(read_csv_rows(report_root / "fold_metrics.csv"))
    txpert_rows = normalize_rows(read_csv_rows(txpert_report_root / "fold_metrics.csv"))
    txpert_rows = [row for row in txpert_rows if row.get("model") == "txpert"]
    txpert_keys = {(str(row["dataset"]), int(float(row["fold"]))) for row in txpert_rows}

    non_txpert_rows = [row for row in report_fold_rows if row.get("model") != "txpert"]
    # Drop any stale txpert rows entirely, then add the recalculated set.
    updated_rows = non_txpert_rows + txpert_rows
    updated_rows.sort(key=lambda row: (str(row["dataset"]), str(row["model"]), int(float(row["fold"]))))

    summary_rows = aggregate(updated_rows)

    write_csv(report_root / "fold_metrics.csv", updated_rows)
    write_json(report_root / "fold_metrics.json", updated_rows)
    write_csv(report_root / "summary_metrics.csv", summary_rows)
    write_json(report_root / "summary_metrics.json", summary_rows)
    make_plots(summary_rows, report_root / "plots")

    replacement_summary = {
        "report_root": str(report_root),
        "txpert_report_root": str(txpert_report_root),
        "num_replaced_txpert_rows": len(txpert_keys),
        "datasets": sorted({dataset for dataset, _ in txpert_keys}),
        "folds": sorted({fold for _, fold in txpert_keys}),
    }
    write_json(report_root / "txpert_replacement_audit.json", replacement_summary)
    print(json.dumps(replacement_summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
