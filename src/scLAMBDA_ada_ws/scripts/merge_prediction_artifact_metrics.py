#!/usr/bin/env python3
"""Merge metrics produced by prediction-artifact evaluators into final_resultset."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev


METRICS = [
    "test/mse", "test/de_mse", "test/avg_pvalue",
    "test/pseudo_bulked_pcc", "test/pseudo_bulked_pcc_de",
    "test/pseudo_bulked_delta_pcc", "test/pseudo_bulked_delta_pcc_de",
    "test/signflip_percentage", "test/singflip_percentage_de",
    "test/wass2_dist", "test/emd_dist", "test/sinkhorn_dist",
    "test/sliced_wasserstein_dist", "test/mmd",
    "test/deg_overlap", "test/deg_accuracy", "test/deg_precision",
    "test/deg_recall", "test/deg_f1", "test/deg_jaccard",
]


def read_json(path: Path):
    with path.open() as handle:
        return json.load(handle)


def write_json(path: Path, payload) -> None:
    with path.open("w") as handle:
        json.dump(payload, handle, indent=2, allow_nan=True)
        handle.write("\n")


def read_csv(path: Path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows):
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def number(value):
    try:
        x = float(value)
        return x if x == x and abs(x) != float("inf") else None
    except (TypeError, ValueError):
        return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics-root", type=Path, required=True)
    parser.add_argument("--final-resultset", type=Path, default=Path("/scratch/saigum/final_resultset"))
    args = parser.parse_args()

    rows = []
    for path in sorted((args.metrics_root / "runs").glob("*/**/fold_*/metrics.json")):
        metrics = read_json(path)
        row = {"dataset": metrics["dataset"], "model": metrics["model"], "fold": int(metrics["fold"]), "metrics_path": str(path)}
        row.update({metric: metrics.get(metric, "") for metric in METRICS})
        for key in (
            "test/pvalue_skipped",
            "test/deg_method",
            "test/distribution_metrics_approximate",
            "test/distribution_sample_size",
        ):
            if key in metrics:
                row[key] = metrics[key]
        row["prediction_path"] = metrics.get("prediction_path", "")
        rows.append(row)
    rows.sort(key=lambda row: (row["dataset"], row["model"], row["fold"]))
    if not rows:
        raise FileNotFoundError(f"No metrics.json files found below {args.metrics_root / 'runs'}")

    final_folds = read_csv(args.final_resultset / "fold_metrics.csv")
    index = {(r.get("dataset"), r.get("model"), str(r.get("fold"))): i for i, r in enumerate(final_folds)}
    for row in rows:
        key = (row["dataset"], row["model"], str(row["fold"]))
        if key in index:
            final_folds[index[key]].update(row)
        else:
            final_folds.append(row)
    write_csv(args.final_resultset / "fold_metrics.csv", final_folds)
    write_json(args.final_resultset / "fold_metrics.json", final_folds)

    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["dataset"], row["model"])].append(row)
    final_summaries = read_csv(args.final_resultset / "summary_metrics.csv")
    summary_index = {(r.get("dataset"), r.get("model")): i for i, r in enumerate(final_summaries)}
    for key, group in grouped.items():
        dataset, model = key
        summary = {"dataset": dataset, "model": model, "num_completed_folds": len(group)}
        for metric in METRICS:
            values = [number(row.get(metric)) for row in group]
            values = [x for x in values if x is not None]
            if values:
                summary[f"{metric}_mean"] = mean(values)
                summary[f"{metric}_std"] = pstdev(values) if len(values) > 1 else 0.0
        if key in summary_index:
            final_summaries[summary_index[key]].update(summary)
        else:
            final_summaries.append(summary)
    write_csv(args.final_resultset / "summary_metrics.csv", final_summaries)
    write_json(args.final_resultset / "summary_metrics.json", final_summaries)
    print(json.dumps({"merged_folds": len(rows), "models": sorted({r['model'] for r in rows})}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
