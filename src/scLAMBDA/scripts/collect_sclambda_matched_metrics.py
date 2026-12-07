#!/usr/bin/env python3
"""Collect matched-cell scLAMBDA metrics without touching final_resultset."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev


def read_json(path: Path):
    with path.open() as handle:
        return json.load(handle)


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(value, handle, indent=2, allow_nan=True)
        handle.write("\n")


def write_csv(path: Path, rows: list[dict]) -> None:
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def finite(value) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation-root", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--folds", nargs="+", type=int, default=list(range(5)))
    args = parser.parse_args()

    rows = []
    missing = []
    for dataset in args.datasets:
        for fold in args.folds:
            path = args.evaluation_root / "runs" / dataset / f"fold_{fold}" / "sclambda_test_metrics.json"
            if not path.exists():
                missing.append(f"{dataset} fold {fold}: {path}")
                continue
            metrics = read_json(path)
            row = {"dataset": dataset, "model": "sclambda", "fold": fold, "metrics_path": str(path)}
            row.update({key: value for key, value in metrics.items() if key.startswith("test/")})
            rows.append(row)
    if missing:
        write_json(args.evaluation_root / "collection_missing.json", missing)

    rows.sort(key=lambda row: (row["dataset"], row["fold"]))
    write_json(args.evaluation_root / "fold_metrics.json", rows)
    write_csv(args.evaluation_root / "fold_metrics.csv", rows)

    metric_names = sorted({key for row in rows for key in row if key.startswith("test/")})
    summaries = []
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["dataset"]].append(row)
    for dataset, group in sorted(grouped.items()):
        summary = {
            "dataset": dataset,
            "model": "sclambda",
            "num_completed_folds": len(group),
            "source_run_root": str(args.evaluation_root.resolve().parent),
            "distribution_sampling": "matched predicted/observed cell counts; max 256 cells per condition",
            "pvalue_reference_size": 2048,
        }
        for metric in metric_names:
            if metric in {"test/n_test_conditions", "test/n_test_cells", "test/n_control_cells", "test/prediction_control_cells", "test/deg_control_cells", "test/n_de_conditions", "test/deg_scored_conditions", "test/distribution_sample_size", "test/distribution_cells_per_condition_min", "test/distribution_cells_per_condition_mean", "test/distribution_cells_per_condition_max", "test/pvalue_reference_size"}:
                continue
            values = [value for row in group if (value := finite(row.get(metric))) is not None]
            if values:
                summary[f"{metric}_mean"] = mean(values)
                summary[f"{metric}_std"] = pstdev(values) if len(values) > 1 else 0.0
        summaries.append(summary)
    write_json(args.evaluation_root / "summary_metrics.json", summaries)
    write_csv(args.evaluation_root / "summary_metrics.csv", summaries)
    print(json.dumps({"folds_collected": len(rows), "expected_folds": len(args.datasets) * len(args.folds), "missing": missing}, indent=2))
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
