#!/usr/bin/env python3
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Iterable

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


ROOT = Path(__file__).resolve().parent
BENCHMARK_DIR = ROOT / "single_gene"
PLOTS_DIR = BENCHMARK_DIR / "plots"


def load_json(path: Path) -> dict:
    with path.open() as f:
        return json.load(f)


def clean_value(value):
    if value is None:
        return np.nan
    if isinstance(value, float) and math.isnan(value):
        return np.nan
    return value


def flatten_summary(summary: dict) -> dict:
    row = {
        "dataset": summary["dataset"],
        "elapsed_seconds": clean_value(summary.get("elapsed_seconds")),
        "seed": summary.get("seed"),
        "split": summary.get("split"),
        "test_fraction": clean_value(summary.get("test_fraction")),
    }
    for section in ("overall_metrics", "distribution_metrics_mean", "deeper_metrics_mean", "non_dropout_metrics_mean"):
        metrics = summary.get(section, {}) or {}
        prefix = section.replace("_metrics_mean", "").replace("_metrics", "")
        for key, value in metrics.items():
            row[f"{prefix}.{key}"] = clean_value(value)
    return row


def load_completed_datasets() -> tuple[pd.DataFrame, pd.DataFrame]:
    status = pd.read_csv(BENCHMARK_DIR / "benchmark_status.csv")
    rows = []
    for summary_path in sorted(BENCHMARK_DIR.glob("*/summary.json")):
        summary = load_json(summary_path)
        rows.append(flatten_summary(summary))
    metrics_df = pd.DataFrame(rows).sort_values("dataset").reset_index(drop=True)
    return status, metrics_df


def load_per_perturbation() -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for csv_path in sorted(BENCHMARK_DIR.glob("*/per_pert_metrics.csv")):
        dataset = csv_path.parent.name
        frame = pd.read_csv(csv_path)
        if frame.empty:
            continue
        frame.insert(0, "dataset", dataset)
        frames.append(frame)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def save_table(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False)


def make_overview_plot(metrics_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    plots = [
        ("overall.pearson", "Overall Pearson", True),
        ("overall.mse", "Overall MSE", False),
        ("overall.pearson_de", "DE Pearson", True),
        ("overall.mse_de", "DE MSE", False),
    ]
    order = metrics_df.sort_values("overall.pearson", ascending=False)["dataset"].tolist()
    for ax, (column, title, higher_is_better) in zip(axes.flat, plots):
        data = metrics_df[["dataset", column]].dropna()
        if data.empty:
            ax.set_axis_off()
            continue
        ordered_datasets = [dataset for dataset in order if dataset in set(data["dataset"])]
        data = data.set_index("dataset").loc[ordered_datasets].reset_index()
        sns.barplot(data=data, x="dataset", y=column, ax=ax, color="#4C956C")
        ax.set_title(title)
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=20)
        if not higher_is_better:
            ax.set_yscale("log")
        for patch, value in zip(ax.patches, data[column]):
            ax.annotate(f"{value:.3f}", (patch.get_x() + patch.get_width() / 2, patch.get_height()),
                        ha="center", va="bottom", fontsize=9, xytext=(0, 3), textcoords="offset points")
    fig.suptitle("Single-Gene Benchmark Dataset Overview", fontsize=16)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "dataset_overview.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_distribution_plot(metrics_df: pd.DataFrame) -> None:
    candidate_columns = [
        "distribution.cell_ot_w1",
        "distribution.cell_ot_w2",
        "distribution.cell_ot_w1_de",
        "distribution.cell_ot_w2_de",
        "distribution.emd",
        "distribution.w2",
        "distribution.emd_de",
        "distribution.w2_de",
    ]
    labels = {
        "distribution.cell_ot_w1": "Cell OT W1",
        "distribution.cell_ot_w2": "Cell OT W2",
        "distribution.cell_ot_w1_de": "DE Cell OT W1",
        "distribution.cell_ot_w2_de": "DE Cell OT W2",
        "distribution.emd": "Legacy EMD",
        "distribution.w2": "Legacy W2",
        "distribution.emd_de": "Legacy DE EMD",
        "distribution.w2_de": "Legacy DE W2",
    }
    available = [c for c in candidate_columns if c in metrics_df.columns]
    preferred = [c for c in available if "cell_ot_" in c]
    plot_columns = preferred if preferred else available
    melted = metrics_df.melt(id_vars=["dataset"], value_vars=plot_columns,
                             var_name="metric", value_name="value").dropna()
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(data=melted, x="dataset", y="value", hue="metric", ax=ax,
                palette=["#1B998B", "#ED217C", "#FF9B71", "#2D3047"])
    ax.set_title("Distributional Distance by Dataset")
    ax.set_xlabel("")
    ax.set_ylabel("Lower is better")
    ax.tick_params(axis="x", rotation=20)
    handles, legend_labels = ax.get_legend_handles_labels()
    ax.legend(handles, [labels[x] for x in legend_labels], title="")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "distribution_metrics.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_direction_plot(metrics_df: pd.DataFrame) -> None:
    direction_cols = [
        "deeper.frac_correct_direction_all",
        "deeper.frac_correct_direction_20",
        "deeper.frac_correct_direction_50",
        "deeper.frac_correct_direction_100",
        "deeper.frac_correct_direction_200",
    ]
    available = [c for c in direction_cols if c in metrics_df.columns]
    melted = metrics_df.melt(id_vars=["dataset"], value_vars=available, var_name="metric", value_name="value").dropna()
    metric_order = {col: idx for idx, col in enumerate(direction_cols)}
    melted["metric_order"] = melted["metric"].map(metric_order)
    melted = melted.sort_values(["dataset", "metric_order"])
    fig, ax = plt.subplots(figsize=(12, 6))
    metric_labels = {
        "deeper.frac_correct_direction_all": "All",
        "deeper.frac_correct_direction_20": "Top20",
        "deeper.frac_correct_direction_50": "Top50",
        "deeper.frac_correct_direction_100": "Top100",
        "deeper.frac_correct_direction_200": "Top200",
    }
    sns.lineplot(data=melted, x="metric", y="value", hue="dataset", style="dataset",
                 markers=True, dashes=False, linewidth=2.2, ax=ax)
    ax.set_title("Direction Accuracy Across DE Gene Cutoffs")
    ax.set_xlabel("")
    ax.set_ylabel("Higher is better")
    ax.set_ylim(0, 1.05)
    ax.set_xticks(range(len(available)))
    ax.set_xticklabels([metric_labels[col] for col in available], rotation=20)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "direction_accuracy.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_per_perturbation_plot(per_pert_df: pd.DataFrame) -> None:
    if per_pert_df.empty:
        return
    plot_df = per_pert_df.dropna(subset=["pearson", "mse"]).copy()
    fig, ax = plt.subplots(figsize=(12, 8))
    sns.scatterplot(
        data=plot_df,
        x="pearson",
        y="mse",
        hue="dataset",
        size="mse_de" if "mse_de" in plot_df.columns else None,
        sizes=(80, 260),
        ax=ax,
        palette="Set2",
    )
    ax.set_title("Per-Perturbation Accuracy Tradeoff")
    ax.set_xlabel("Pearson")
    ax.set_ylabel("MSE")
    ax.set_yscale("log")

    worst = (
        plot_df.assign(rank_score=plot_df["pearson"].fillna(0) - plot_df["mse"].rank(pct=True))
        .sort_values("rank_score")
        .head(8)
    )
    for _, row in worst.iterrows():
        ax.annotate(
            f'{row["dataset"]}:{row["perturbation"]}',
            (row["pearson"], row["mse"]),
            fontsize=8,
            xytext=(5, 5),
            textcoords="offset points",
        )
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "per_perturbation_scatter.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_calibration_plot(metrics_df: pd.DataFrame) -> None:
    columns = ["deeper.mean_sigma", "deeper.frac_sigma_below_1", "deeper.frac_sigma_below_2"]
    data = metrics_df[["dataset", *[c for c in columns if c in metrics_df.columns]]].copy()
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    configs = [
        ("deeper.mean_sigma", "Mean Sigma"),
        ("deeper.frac_sigma_below_1", "Frac Sigma < 1"),
        ("deeper.frac_sigma_below_2", "Frac Sigma < 2"),
    ]
    for ax, (column, title) in zip(axes, configs):
        if column not in data.columns or data[column].dropna().empty:
            ax.set_axis_off()
            continue
        sns.barplot(data=data.dropna(subset=[column]), x="dataset", y=column, ax=ax, color="#3A86FF")
        ax.set_title(title)
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=20)
        if "frac_" in column:
            ax.set_ylim(0, 1.05)
    fig.suptitle("Uncertainty Calibration Summary", fontsize=16)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "calibration_metrics.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def summarize_failures(status_df: pd.DataFrame) -> list[str]:
    failed = status_df[status_df["status"] != "completed"].copy()
    if failed.empty:
        return []
    lines = []
    for _, row in failed.sort_values("dataset").iterrows():
        lines.append(
            f'- `{row["dataset"]}` failed with return code `{row["returncode"]}` after {row["elapsed_seconds"]:.0f}s '
            f'(log: `{row["log_path"]}`)'
        )
    return lines


def top_bottom_by_metric(per_pert_df: pd.DataFrame, dataset: str, metric: str, n: int = 3, ascending: bool = False) -> pd.DataFrame:
    data = per_pert_df[per_pert_df["dataset"] == dataset].dropna(subset=[metric]).copy()
    if data.empty:
        return pd.DataFrame()
    return data.sort_values(metric, ascending=ascending).head(n)[["perturbation", metric]]


def write_analysis(status_df: pd.DataFrame, metrics_df: pd.DataFrame, per_pert_df: pd.DataFrame) -> None:
    lines: list[str] = []
    lines.append("# Single-Gene Benchmark Analysis")
    lines.append("")
    lines.append("## Dataset-Level Findings")
    lines.append("")

    completed = status_df[status_df["status"] == "completed"]["dataset"].tolist()
    available = metrics_df["dataset"].tolist()
    lines.append(f"- Completed datasets in the latest `benchmark_status.csv`: {', '.join(completed) if completed else 'none'}")
    lines.append(f"- Datasets with saved `summary.json` files across runs: {', '.join(available) if available else 'none'}")

    rank_df = metrics_df[["dataset", "overall.pearson", "overall.mse", "overall.pearson_de", "overall.mse_de", "elapsed_seconds"]].copy()
    rank_df = rank_df.sort_values(["overall.pearson_de", "overall.pearson"], ascending=[False, False], na_position="last")
    if not rank_df.empty:
        best = rank_df.iloc[0]
        lines.append(
            f"- Best DE-aware result: `{best['dataset']}` with DE Pearson `{best['overall.pearson_de']:.3f}` "
            f"and DE MSE `{best['overall.mse_de']:.3f}`."
        )
    if "norman" in set(metrics_df["dataset"]) and "adamson" in set(metrics_df["dataset"]):
        adamson = metrics_df.set_index("dataset").loc["adamson"]
        norman = metrics_df.set_index("dataset").loc["norman"]
        lines.append(
            f"- `adamson` is much easier than `norman` for DE prediction: DE Pearson `{adamson['overall.pearson_de']:.3f}` "
            f"vs `{norman['overall.pearson_de']:.3f}`, and DE MSE `{adamson['overall.mse_de']:.3f}` vs `{norman['overall.mse_de']:.3f}`."
        )
        lines.append(
            f"- `norman` also shows weaker directional agreement at Top20 DE genes: "
            f"`{norman['deeper.frac_correct_direction_20']:.3f}` vs `{adamson['deeper.frac_correct_direction_20']:.3f}` on `adamson`."
        )
        lines.append(
            f"- `norman` has much larger fold-change gaps (`{norman['deeper.fold_change_gap_all']:.3f}` overall; "
            f"`{norman['deeper.fold_change_gap_upreg_3']:.3f}` for top upregulated genes), suggesting stronger misscaling on large responses."
        )
    if "dixit" in set(metrics_df["dataset"]):
        dixit = metrics_df.set_index("dataset").loc["dixit"]
        lines.append(
            f"- `dixit` has strong global reconstruction (`pearson={dixit['overall.pearson']:.3f}`, `mse={dixit['overall.mse']:.4f}`), "
            "but DE-specific metrics are missing in the saved summary, so it should not be compared head-to-head on DE quality."
        )

    lines.append("")
    lines.append("## Perturbation-Level Findings")
    lines.append("")
    for dataset in sorted(set(per_pert_df["dataset"])) if not per_pert_df.empty else []:
        top = top_bottom_by_metric(per_pert_df, dataset, "pearson_de", n=3, ascending=False)
        bottom = top_bottom_by_metric(per_pert_df, dataset, "pearson_de", n=3, ascending=True)
        if top.empty and bottom.empty:
            continue
        if not top.empty:
            top_str = ", ".join(f"`{r.perturbation}` ({r.pearson_de:.3f})" for r in top.itertuples())
            lines.append(f"- `{dataset}` strongest `pearson_de`: {top_str}.")
        if not bottom.empty:
            bottom_str = ", ".join(f"`{r.perturbation}` ({r.pearson_de:.3f})" for r in bottom.itertuples())
            lines.append(f"- `{dataset}` weakest `pearson_de`: {bottom_str}.")

    failure_lines = summarize_failures(status_df)
    if failure_lines:
        lines.append("")
        lines.append("## Incomplete Runs")
        lines.append("")
        lines.extend(failure_lines)
        lines.append("- Both Replogle runs ended with signal-style return code `-9`, which is consistent with an external kill such as OOM or scheduler termination.")

    lines.append("")
    lines.append("## Outputs")
    lines.append("")
    for name in [
        "dataset_overview.png",
        "distribution_metrics.png",
        "direction_accuracy.png",
        "calibration_metrics.png",
        "per_perturbation_scatter.png",
        "dataset_metrics.csv",
        "per_perturbation_metrics.csv",
    ]:
        lines.append(f"- `single_gene/plots/{name}`")

    (PLOTS_DIR / "analysis.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="talk")

    status_df, metrics_df = load_completed_datasets()
    per_pert_df = load_per_perturbation()

    save_table(metrics_df, PLOTS_DIR / "dataset_metrics.csv")
    if not per_pert_df.empty:
        save_table(per_pert_df, PLOTS_DIR / "per_perturbation_metrics.csv")

    make_overview_plot(metrics_df)
    make_distribution_plot(metrics_df)
    make_direction_plot(metrics_df)
    make_calibration_plot(metrics_df)
    make_per_perturbation_plot(per_pert_df)
    write_analysis(status_df, metrics_df, per_pert_df)


if __name__ == "__main__":
    main()
