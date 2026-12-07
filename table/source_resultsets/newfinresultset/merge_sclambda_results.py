#!/usr/bin/env python3
"""Fuse the current scLAMBDA report into the canonical result tables."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from statistics import mean, pstdev


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "sclambda_results.json"
FOLD_CSV = ROOT / "fold_metrics.csv"
SUMMARY_CSV = ROOT / "summary_metrics.csv"
FOLD_JSON = ROOT / "fold_metrics.json"
SUMMARY_JSON = ROOT / "summary_metrics.json"
SCLAMBDA_CSV = ROOT / "sclambda_metrics.csv"
SCLAMBDA_JSON = ROOT / "sclambda_metrics.json"
MANIFEST = ROOT / "fusion_manifest.json"


def number(value: object) -> float | None:
    if value in (None, "", "nan", "NaN", "None"):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        return reader.fieldnames or [], list(reader)


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows({field: row.get(field, "") for field in fieldnames} for row in rows)


def current_run_root(report: dict) -> str:
    return str(report.get("primary_run_root") or "")


def make_rows(report: dict, fieldnames: list[str]) -> list[dict[str, object]]:
    bundle = Path(current_run_root(report)).name or "sclambda_current_results"
    rows: list[dict[str, object]] = []
    for dataset, dataset_report in report["datasets"].items():
        for fold_report in dataset_report.get("folds", []):
            metrics = fold_report.get("metrics")
            if not metrics:
                continue
            row: dict[str, object] = {field: "" for field in fieldnames}
            row.update(metrics)
            fold = metrics.get("fold", fold_report.get("fold"))
            checkpoint_path = str(metrics.get("checkpoint_path") or "")
            source_path = str(Path(checkpoint_path).parent.parent) if checkpoint_path else ""
            row.update(
                {
                    "dataset": dataset,
                    "model": "sclambda",
                    "fold": fold,
                    "source_path": source_path,
                    "source_root": current_run_root(report),
                    "source_bundle": bundle,
                    "source_result_root": str(SOURCE),
                    "metrics_path": metrics.get("metrics_path", "") or fold_report.get("metrics_path", ""),
                    "task_status": "completed",
                    "status": "completed",
                    "returncode": 0,
                    "metric_schema": "sclambda_test_metrics.json",
                    "evaluation_protocol": "fivefold held-out test metrics; current scLAMBDA report",
                }
            )
            rows.append(row)
    rows.sort(key=lambda row: (str(row["dataset"]), int(row["fold"])))
    return rows


def summary_for_dataset(dataset: str, fold_rows: list[dict[str, object]], template: dict[str, str], report: dict) -> dict[str, object]:
    row: dict[str, object] = {key: "" for key in template}
    row.update({"dataset": dataset, "model": "sclambda", "num_completed_folds": len(fold_rows)})
    for key in template:
        if not key.endswith("_mean"):
            continue
        base = key[: -len("_mean")]
        values = [number(item.get(base)) for item in fold_rows]
        values = [value for value in values if value is not None]
        if not values:
            continue
        row[key] = mean(values)
        std_key = f"{base}_std"
        if std_key in template:
            row[std_key] = pstdev(values)
    row.update(
        {
            "source_bundle": Path(current_run_root(report)).name,
            "source_root": current_run_root(report),
            "source_result_root": str(SOURCE),
            "metric_schema": "sclambda_current_training_inference_results",
            "status": "completed",
            "evaluation_protocol": "fivefold held-out test metrics; current scLAMBDA report",
        }
    )
    return row


def main() -> None:
    report = json.loads(SOURCE.read_text())
    fold_fields, all_fold_rows = read_csv(FOLD_CSV)
    summary_fields, all_summary_rows = read_csv(SUMMARY_CSV)
    new_rows = make_rows(report, fold_fields)
    if len(new_rows) != 15:
        raise RuntimeError(f"Expected 15 completed folds in the current report, found {len(new_rows)}")
    replaced_datasets = {str(row["dataset"]) for row in new_rows}
    retained_fold_rows = [
        row for row in all_fold_rows
        if row.get("model") != "sclambda" or row.get("dataset") not in replaced_datasets
    ]
    merged_fold_rows = retained_fold_rows + new_rows
    keys = [(row.get("dataset"), row.get("model"), row.get("fold")) for row in merged_fold_rows]
    if len(keys) != len(set(keys)):
        raise RuntimeError("Duplicate dataset/model/fold keys after scLAMBDA merge")
    write_csv(FOLD_CSV, fold_fields, merged_fold_rows)
    FOLD_JSON.write_text(json.dumps(merged_fold_rows, indent=2) + "\n")
    sclambda_rows = [row for row in merged_fold_rows if row.get("model") == "sclambda"]
    write_csv(SCLAMBDA_CSV, fold_fields, sclambda_rows)
    SCLAMBDA_JSON.write_text(json.dumps(sclambda_rows, indent=2) + "\n")

    by_dataset = {}
    for row in new_rows:
        by_dataset.setdefault(str(row["dataset"]), []).append(row)
    retained_summary_rows = [
        row for row in all_summary_rows
        if row.get("model") != "sclambda" or row.get("dataset") not in replaced_datasets
    ]
    old_sclambda = {row["dataset"]: row for row in all_summary_rows if row.get("model") == "sclambda"}
    new_summary_rows = [summary_for_dataset(dataset, rows, old_sclambda.get(dataset, {key: "" for key in summary_fields}), report) for dataset, rows in sorted(by_dataset.items())]
    merged_summary_rows = retained_summary_rows + new_summary_rows
    summary_keys = [(row.get("dataset"), row.get("model")) for row in merged_summary_rows]
    if len(summary_keys) != len(set(summary_keys)):
        raise RuntimeError("Duplicate dataset/model keys after scLAMBDA summary merge")
    write_csv(SUMMARY_CSV, summary_fields, merged_summary_rows)
    SUMMARY_JSON.write_text(json.dumps(merged_summary_rows, indent=2) + "\n")

    manifest = json.loads(MANIFEST.read_text())
    manifest.setdefault("sources", {})["sclambda"] = current_run_root(report)
    manifest["sources"]["sclambda_results_report"] = str(SOURCE)
    manifest.setdefault("row_counts", {})["sclambda_completed_folds"] = sum(
        1 for row in merged_fold_rows if row.get("model") == "sclambda"
    )
    manifest["row_counts"]["sclambda_failed_folds"] = sum(
        1 for dataset in report["datasets"].values() for fold in dataset.get("folds", []) if not fold.get("metrics")
    )
    manifest["sclambda_status"] = {
        "report": str(SOURCE),
        "run_root": current_run_root(report),
        "completed_folds": sum(1 for row in merged_fold_rows if row.get("model") == "sclambda"),
        "current_report_completed_folds": len(new_rows),
        "retained_prior_datasets": sorted({
            str(row["dataset"]) for row in all_fold_rows
            if row.get("model") == "sclambda" and row.get("dataset") not in replaced_datasets
        }),
        "datasets_with_metrics": sorted(by_dataset),
        "failed_folds": [
            {"dataset": dataset, "fold": fold["fold"], "error": fold.get("training", {}).get("error", "")}
            for dataset, dataset_report in report["datasets"].items()
            for fold in dataset_report.get("folds", [])
            if not fold.get("metrics")
        ],
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")

    print(json.dumps({"completed_folds": len(new_rows), "datasets": {key: len(value) for key, value in by_dataset.items()}}, indent=2))


if __name__ == "__main__":
    main()
