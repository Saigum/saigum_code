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


DEFAULT_DATASETS = ["adamson", "dixit", "norman"]
MODEL_SPECS = {
    "baseline": {
        "label": "OTGenePert",
        "color": "#4C78A8",
        "default_root": REPO_ROOT / "benchmark_runs" / "retrieval_otgenepert_task_benchmark",
    },
    "retrieval": {
        "label": "Retrieval prior",
        "color": "#F58518",
        "default_root": REPO_ROOT / "benchmark_runs" / "retrieval_otgenepert_task_benchmark",
    },
    "retrieval_composed_delta": {
        "label": "Retrieval composed delta",
        "color": "#72B7B2",
        "default_root": REPO_ROOT / "benchmark_runs" / "fivefold_reruns" / "retrieval_composed_delta_adamson_norman_dixit_5fold_v1",
    },
    "retrieval_no_prior": {
        "label": "No prior",
        "color": "#54A24B",
        "default_root": None,
    },
    "retrieval_only": {
        "label": "Retrieval only",
        "color": "#E45756",
        "default_root": None,
    },
    "retrieval_only_metric_pretrain_finetune": {
        "label": "Retrieval only + metric pretrain",
        "color": "#C44E52",
        "default_root": None,
    },
    "retrieval_only_metric_pretrain_freeze": {
        "label": "Retrieval only + metric freeze",
        "color": "#8172B2",
        "default_root": None,
    },
    "retrieval_only_metric_pretrain_finetune_long": {
        "label": "Retrieval only + metric pretrain long",
        "color": "#C44E52",
        "default_root": None,
    },
    "retrieval_only_metric_pretrain_freeze_long": {
        "label": "Retrieval only + metric freeze long",
        "color": "#8172B2",
        "default_root": None,
    },
    "retrieval_uniform_fusion": {
        "label": "Uniform fusion",
        "color": "#B279A2",
        "default_root": None,
    },
}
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


def parse_model_root_overrides(entries: list[str]) -> dict[str, Path]:
    overrides: dict[str, Path] = {}
    for entry in entries:
        if "=" not in entry:
            raise ValueError(f"Expected MODEL=ROOT format, got: {entry}")
        model, root = entry.split("=", 1)
        model = model.strip()
        if model not in MODEL_SPECS:
            raise ValueError(f"Unknown model override '{model}'. Choices: {sorted(MODEL_SPECS)}")
        overrides[model] = Path(root).resolve()
    return overrides


def resolve_root(model: str, overrides: dict[str, Path]) -> Path | None:
    if model in overrides:
        return overrides[model]
    default_root = MODEL_SPECS[model]["default_root"]
    if isinstance(default_root, Path):
        return default_root.resolve()
    return autodiscover_root(model)


def autodiscover_root(model: str) -> Path | None:
    candidate_base = REPO_ROOT / "benchmark_runs" / "fivefold_retrieval_prior_ablations"
    if not candidate_base.exists():
        return None
    candidates: list[Path] = []
    for run_root in sorted(candidate_base.iterdir()):
        if not run_root.is_dir():
            continue
        model_dir = run_root / "runs"
        if not model_dir.exists():
            continue
        has_model = any((model_dir / dataset / model).exists() for dataset in DEFAULT_DATASETS)
        if has_model:
            candidates.append(run_root)
    if not candidates:
        return None
    candidates.sort(key=lambda path: path.stat().st_mtime, reverse=True)
    return candidates[0].resolve()


def metrics_path_for(root: Path, dataset: str, model: str, fold_idx: int) -> Path:
    return root / "runs" / dataset / model / f"fold_{fold_idx}" / "ot_gene_pert_metrics.json"


def load_fold_rows(
    *,
    datasets: list[str],
    models: list[str],
    n_folds: int,
    root_overrides: dict[str, Path],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    fold_rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for dataset in datasets:
        for model in models:
            root = resolve_root(model, root_overrides)
            if root is None:
                failures.append(
                    {
                        "dataset": dataset,
                        "model": model,
                        "fold": None,
                        "reason": "missing_root",
                    }
                )
                continue
            for fold_idx in range(n_folds):
                metrics_path = metrics_path_for(root, dataset, model, fold_idx)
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
                    "model_label": MODEL_SPECS[model]["label"],
                    "fold": fold_idx,
                    "metrics_path": str(metrics_path),
                    "source_root": str(root),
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
            "model_label": MODEL_SPECS[model]["label"],
            "num_completed_folds": len(group_rows),
        }
        metric_keys = [
            key
            for key in group_rows[0]
            if key not in {"dataset", "model", "model_label", "fold", "metrics_path", "source_root"}
        ]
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
    models: list[str],
    metrics: list[str],
    title: str,
) -> None:
    available_metrics = [metric for metric in metrics if any(f"{metric}_mean" in summary_by_model.get(model, {}) for model in models)]
    if not available_metrics:
        ax.set_axis_off()
        ax.set_title(f"{dataset}: {title}\n(no metrics available)")
        return

    x = np.arange(len(available_metrics))
    width = 0.8 / max(len(models), 1)
    offsets = [(idx - (len(models) - 1) / 2.0) * width for idx in range(len(models))]

    for idx, model in enumerate(models):
        model_summary = summary_by_model.get(model, {})
        means = [model_summary.get(f"{metric}_mean", np.nan) for metric in available_metrics]
        stds = [model_summary.get(f"{metric}_std", 0.0) for metric in available_metrics]
        bars = ax.bar(
            x + offsets[idx],
            means,
            width=width,
            yerr=stds,
            capsize=4,
            label=MODEL_SPECS[model]["label"],
            color=MODEL_SPECS[model]["color"],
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
    ax.set_xticklabels([metric.replace("test/", "").replace("pseudo_bulked_", "").replace("_", "\n") for metric in available_metrics], fontsize=8)
    ax.set_title(f"{dataset}: {title}")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()


def make_plots(summary_rows: list[dict[str, Any]], models: list[str], plot_dir: Path) -> None:
    plot_dir.mkdir(parents=True, exist_ok=True)
    by_dataset: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in summary_rows:
        by_dataset[str(row["dataset"])][str(row["model"])] = row

    for dataset, summary_by_model in sorted(by_dataset.items()):
        present_models = [model for model in models if model in summary_by_model]
        if not present_models:
            continue
        fig, axes = plt.subplots(2, 1, figsize=(14, 10))
        plot_metric_panel(
            axes[0],
            dataset=dataset,
            summary_by_model=summary_by_model,
            models=present_models,
            metrics=HIGHER_BETTER_METRICS,
            title="Fold-averaged higher-is-better metrics",
        )
        plot_metric_panel(
            axes[1],
            dataset=dataset,
            summary_by_model=summary_by_model,
            models=present_models,
            metrics=LOWER_BETTER_METRICS,
            title="Fold-averaged lower-is-better metrics",
        )
        fig.tight_layout()
        fig.savefig(plot_dir / f"{dataset}_retrieval_family_fold_averaged.png", dpi=200, bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect and plot fivefold results across baseline/retrieval/retrieval ablations.")
    parser.add_argument(
        "--report-root",
        required=True,
        help="Directory where aggregated CSV/JSON and plots will be written.",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=DEFAULT_DATASETS,
        choices=sorted(DEFAULT_DATASETS),
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["baseline", "retrieval", "retrieval_composed_delta"],
        choices=sorted(MODEL_SPECS.keys()),
    )
    parser.add_argument(
        "--model-root",
        action="append",
        default=[],
        help="Override source root for a model, in MODEL=/path/to/run_root format. Repeatable.",
    )
    parser.add_argument("--n-folds", type=int, default=5)
    args = parser.parse_args()

    report_root = Path(args.report_root).resolve()
    report_root.mkdir(parents=True, exist_ok=True)
    datasets = list(dict.fromkeys(args.datasets))
    models = list(dict.fromkeys(args.models))
    root_overrides = parse_model_root_overrides(args.model_root)

    fold_rows, failures = load_fold_rows(
        datasets=datasets,
        models=models,
        n_folds=args.n_folds,
        root_overrides=root_overrides,
    )
    summary_rows = aggregate(fold_rows) if fold_rows else []

    write_csv(report_root / "fold_metrics.csv", fold_rows)
    write_json(report_root / "fold_metrics.json", fold_rows)
    write_csv(report_root / "summary_metrics.csv", summary_rows)
    write_json(report_root / "summary_metrics.json", summary_rows)
    write_json(report_root / "collection_failures.json", failures)
    write_json(
        report_root / "model_roots.json",
        {model: str(resolve_root(model, root_overrides)) if resolve_root(model, root_overrides) is not None else None for model in models},
    )
    make_plots(summary_rows, models, report_root / "plots")


if __name__ == "__main__":
    main()
