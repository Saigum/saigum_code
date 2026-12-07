#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Group prior Replogle ablation results with TxPert Replogle results."
    )
    parser.add_argument(
        "--ablation-dir",
        type=Path,
        default=Path(
            "/scratch/saigum/DistributedscNOT/benchmark_runs/fivefold_retrieval_prior_ablations/replogle_retrieval_family_v1/reports"
        ),
    )
    parser.add_argument(
        "--txpert-dir",
        type=Path,
        default=Path(
            "/scratch/saigum/DistributedscNOT/retrieval_gears_otgenepert/replogle_txpert_native"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("runs") / "grouped_replogle_results",
    )
    return parser.parse_args()


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open() as handle:
        return list(csv.DictReader(handle))


def read_json(path: Path) -> Any:
    with path.open() as handle:
        return json.load(handle)


def read_json_if_exists(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    return read_json(path)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(payload, handle, indent=2)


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


def as_float(value: Any) -> float | None:
    if value in ("", None):
        return None
    if isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(out) or math.isinf(out):
        return None
    return out


def normalize_ablation_rows(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        item: dict[str, Any] = dict(row)
        item["source_bundle"] = "retrieval_prior_ablations"
        item["metric_schema"] = "otgenepert_style"
        out.append(item)
    return out


def normalize_txpert_rows(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        item: dict[str, Any] = dict(row)
        item["original_model"] = item.get("model", "")
        item["model"] = "txpert_native"
        item["source_bundle"] = "txpert_native"
        item["metric_schema"] = "txpert_native"
        out.append(item)
    return out


def normalize_failures(items: list[dict[str, Any]], source_bundle: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for item in items:
        row = dict(item)
        row["source_bundle"] = source_bundle
        out.append(row)
    return out


def aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[
            (
                str(row.get("dataset", "")),
                str(row.get("model", "")),
                str(row.get("source_bundle", "")),
                str(row.get("metric_schema", "")),
            )
        ].append(row)

    summary_rows: list[dict[str, Any]] = []
    excluded = {
        "dataset",
        "model",
        "fold",
        "source_bundle",
        "metric_schema",
        "metrics_path",
        "checkpoint_dir",
        "status",
        "returncode",
        "original_model",
        "num_metric_rows",
        "best_checkpoint_epoch",
    }
    for (dataset, model, source_bundle, metric_schema), group_rows in sorted(grouped.items()):
        summary: dict[str, Any] = {
            "dataset": dataset,
            "model": model,
            "source_bundle": source_bundle,
            "metric_schema": metric_schema,
            "num_completed_folds": len(group_rows),
        }
        keys = set()
        for row in group_rows:
            keys.update(row.keys())
        for key in sorted(keys):
            if key in excluded:
                continue
            values = []
            for row in group_rows:
                value = as_float(row.get(key))
                if value is not None:
                    values.append(value)
            if not values:
                continue
            mean_value = sum(values) / len(values)
            var_value = sum((value - mean_value) ** 2 for value in values) / len(values)
            summary[f"{key}_mean"] = mean_value
            summary[f"{key}_std"] = math.sqrt(var_value)
        summary_rows.append(summary)
    return summary_rows


def main() -> int:
    args = parse_args()
    ablation_fold_rows = normalize_ablation_rows(read_csv_rows(args.ablation_dir / "fold_metrics.csv"))
    txpert_fold_rows = normalize_txpert_rows(read_csv_rows(args.txpert_dir / "fold_metrics.csv"))
    combined_fold_rows = ablation_fold_rows + txpert_fold_rows

    ablation_failures = normalize_failures(
        read_json_if_exists(args.ablation_dir / "collection_failures.json", []),
        "retrieval_prior_ablations",
    )
    txpert_failures = normalize_failures(
        read_json_if_exists(args.txpert_dir / "collection_failures.json", []),
        "txpert_native",
    )
    combined_failures = ablation_failures + txpert_failures

    summary_rows = aggregate(combined_fold_rows)

    write_csv(args.output_dir / "fold_metrics.csv", combined_fold_rows)
    write_json(args.output_dir / "fold_metrics.json", combined_fold_rows)
    write_csv(args.output_dir / "summary_metrics.csv", summary_rows)
    write_json(args.output_dir / "summary_metrics.json", summary_rows)
    write_json(args.output_dir / "collection_failures.json", combined_failures)

    print(f"Wrote grouped Replogle bundle to {args.output_dir.resolve()}")
    print(f"Fold rows: {len(combined_fold_rows)}")
    print(f"Failures: {len(combined_failures)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
