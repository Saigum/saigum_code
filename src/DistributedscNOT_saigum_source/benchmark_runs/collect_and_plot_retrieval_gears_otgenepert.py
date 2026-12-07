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


MODELS = ["baseline", "retrieval", "retrieval_composed_delta", "gears"]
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
MODEL_COLORS = {
    "baseline": "#4C78A8",
    "retrieval": "#F58518",
    "retrieval_composed_delta": "#72B7B2",
    "gears": "#54A24B",
}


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


def load_ot_rows(
    output_root: Path,
    datasets: list[str],
    models: list[str],
    n_folds: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for dataset in datasets:
        for model in [m for m in models if m in {"baseline", "retrieval", "retrieval_composed_delta"}]:
            for fold_idx in range(n_folds):
                metrics_path = output_root / "runs" / dataset / model / f"fold_{fold_idx}" / "ot_gene_pert_metrics.json"
                if not metrics_path.exists():
                    failures.append(
                        {
                            "dataset": dataset,
                            "model": model,
                            "fold": fold_idx,
                            "reason": "missing_ot_metrics",
                            "path": str(metrics_path),
                        }
                    )
                    continue
                with open(metrics_path, "r") as handle:
                    metrics = json.load(handle)
                row = {
                    "dataset": dataset,
                    "model": model,
                    "fold": fold_idx,
                    "source_path": str(metrics_path),
                }
                row.update(metrics)
                rows.append(row)
    return rows, failures


def load_gears_rows(
    gears_root: Path,
    datasets: list[str],
    n_folds: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for dataset in datasets:
        for fold_idx in range(n_folds):
            summary_path = gears_root / "runs" / dataset / "gears" / f"fold_{fold_idx}" / "summary.json"
            if not summary_path.exists():
                failures.append(
                    {
                        "dataset": dataset,
                        "model": "gears",
                        "fold": fold_idx,
                        "reason": "missing_gears_summary",
                        "path": str(summary_path),
                    }
                )
                continue
            with open(summary_path, "r") as handle:
                summary = json.load(handle)
            overall = summary.get("overall_metrics", {})
            dist = summary.get("distribution_metrics_mean", {})
            deeper = summary.get("deeper_metrics_mean", {})
            row = {
                "dataset": dataset,
                "model": "gears",
                "fold": fold_idx,
                "source_path": str(summary_path),
                "test/mse": overall.get("mse"),
                "test/de_mse": overall.get("mse_de"),
                "test/pseudo_bulked_pcc": overall.get("pearson"),
                "test/pseudo_bulked_pcc_de": overall.get("pearson_de"),
                "test/pseudo_bulked_delta_pcc": deeper.get("pearson_delta"),
                "test/pseudo_bulked_delta_pcc_de": deeper.get("pearson_delta_de"),
                "test/wass2_dist": dist.get("w2"),
                "test/emd_dist": dist.get("emd"),
                "test/gears_w2_de": dist.get("w2_de"),
                "test/gears_emd_de": dist.get("emd_de"),
                "gears/elapsed_seconds": summary.get("elapsed_seconds"),
            }
            rows.append(row)
    return rows, failures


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
    lower_is_better: bool,
) -> None:
    available_metrics = [metric for metric in metrics if any(f"{metric}_mean" in summary_by_model.get(model, {}) for model in MODELS)]
    if not available_metrics:
        ax.set_axis_off()
        ax.set_title(f"{title}\n(no metrics available)")
        return

    x = np.arange(len(available_metrics))
    width = 0.24
    offsets = {
        "baseline": -1.5 * width,
        "retrieval": -0.5 * width,
        "retrieval_composed_delta": 0.5 * width,
        "gears": 1.5 * width,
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
        fig.savefig(plot_dir / f"{dataset}_baseline_vs_retrieval_vs_gears_fold_averaged.png", dpi=200, bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect and plot baseline/retrieval/GEARS results on shared dataset folds.")
    parser.add_argument(
        "--ot-root",
        default=str(REPO_ROOT / "benchmark_runs" / "fivefold_reruns" / "adamson_norman_dixit_rerun_20260630"),
        help="Root containing runs/<dataset>/<baseline|retrieval>/fold_k/ot_gene_pert_metrics.json",
    )
    parser.add_argument(
        "--retrieval-composed-delta-root",
        default=str(REPO_ROOT / "benchmark_runs" / "fivefold_reruns" / "retrieval_composed_delta_adamson_norman_dixit_5fold_v1"),
        help="Root containing runs/<dataset>/retrieval_composed_delta/fold_k/ot_gene_pert_metrics.json",
    )
    parser.add_argument(
        "--gears-root",
        required=True,
        help="Root containing runs/<dataset>/gears/fold_k/summary.json",
    )
    parser.add_argument(
        "--report-root",
        default=str(REPO_ROOT / "retrieval_gears_otgenepert"),
        help="Where to write merged CSV/JSON and plots.",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["adamson", "norman", "dixit"],
        choices=sorted(DATASET_SPECS.keys()),
    )
    parser.add_argument("--n-folds", type=int, default=5)
    args = parser.parse_args()

    ot_root = Path(args.ot_root).resolve()
    retrieval_composed_delta_root = Path(args.retrieval_composed_delta_root).resolve()
    gears_root = Path(args.gears_root).resolve()
    report_root = Path(args.report_root).resolve()
    report_root.mkdir(parents=True, exist_ok=True)

    datasets = list(dict.fromkeys(args.datasets))
    ot_rows, ot_failures = load_ot_rows(ot_root, datasets, ["baseline", "retrieval"], args.n_folds)
    retrieval_composed_delta_rows, retrieval_composed_delta_failures = load_ot_rows(
        retrieval_composed_delta_root,
        datasets,
        ["retrieval_composed_delta"],
        args.n_folds,
    )
    gears_rows, gears_failures = load_gears_rows(gears_root, datasets, args.n_folds)

    fold_rows = ot_rows + retrieval_composed_delta_rows + gears_rows
    summary_rows = aggregate(fold_rows) if fold_rows else []
    failures = ot_failures + retrieval_composed_delta_failures + gears_failures

    write_csv(report_root / "fold_metrics.csv", fold_rows)
    write_json(report_root / "fold_metrics.json", fold_rows)
    write_csv(report_root / "summary_metrics.csv", summary_rows)
    write_json(report_root / "summary_metrics.json", summary_rows)
    write_json(report_root / "collection_failures.json", failures)
    make_plots(summary_rows, report_root / "plots")


if __name__ == "__main__":
    main()
