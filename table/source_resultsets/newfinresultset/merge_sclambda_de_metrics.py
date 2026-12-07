#!/usr/bin/env python3
"""Fuse recomputed scLAMBDA DE metrics into the canonical result tables."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from statistics import mean, pstdev


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "sclambda_de_metrics.json"
FOLD_CSV = ROOT / "fold_metrics.csv"
SUMMARY_CSV = ROOT / "summary_metrics.csv"
FOLD_JSON = ROOT / "fold_metrics.json"
SUMMARY_JSON = ROOT / "summary_metrics.json"
MANIFEST = ROOT / "fusion_manifest.json"

METRICS = (
    "test/de_mse",
    "test/pseudo_bulked_pcc_de",
    "test/pseudo_bulked_delta_pcc_de",
)


def numeric(value: object) -> float | None:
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


def write_csv(path: Path, fields: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows({field: row.get(field, "") for field in fields} for row in rows)


def key(dataset: object, fold: object) -> tuple[str, str]:
    return str(dataset), str(int(float(fold)))


def main() -> None:
    report = json.loads(SOURCE.read_text())
    records = report["records"]
    if len(records) != 15:
        raise RuntimeError(f"Expected 15 scLAMBDA DE records, found {len(records)}")
    record_keys = {key(row["dataset"], row["fold"]) for row in records}
    if len(record_keys) != len(records):
        raise RuntimeError("Duplicate dataset/fold records in sclambda_de_metrics.json")

    fold_fields, folds = read_csv(FOLD_CSV)
    summaries_fields, summaries = read_csv(SUMMARY_CSV)
    by_key = {(str(row.get("dataset")), str(row.get("model")), str(int(float(row.get("fold", 0))))): row for row in folds}
    applied = 0
    unmatched = []
    for record in records:
        row = by_key.get((record["dataset"], "sclambda", str(int(record["fold"]))))
        if row is None:
            unmatched.append((record["dataset"], record["fold"]))
            continue
        for metric in METRICS:
            row[metric] = record[metric]
        row["source_result_root"] = str(SOURCE)
        row["source_table"] = "sclambda_de_metrics"
        row["metric_schema"] = "sclambda_de_metrics_json"
        row["evaluation_protocol"] = "scLAMBDA recomputed DE metrics; fivefold held-out test metrics"
        applied += 1
    if unmatched:
        raise RuntimeError(f"Unmatched scLAMBDA DE records: {unmatched}")

    # Recompute only the three DE metric means/SDs for datasets represented by
    # the source. Dixit and Norman remain exactly as previously recorded.
    source_datasets = sorted({record["dataset"] for record in records})
    for summary in summaries:
        if summary.get("model") != "sclambda" or summary.get("dataset") not in source_datasets:
            continue
        matching = [row for row in folds if row.get("model") == "sclambda" and row.get("dataset") == summary["dataset"]]
        for metric in METRICS:
            values = [numeric(row.get(metric)) for row in matching]
            values = [value for value in values if value is not None]
            mean_column = f"{metric}_mean"
            std_column = f"{metric}_std"
            if mean_column in summaries_fields:
                summary[mean_column] = mean(values) if values else ""
            if std_column in summaries_fields:
                summary[std_column] = pstdev(values) if values else ""
        summary["source_result_root"] = str(SOURCE)
        summary["source_table"] = "sclambda_de_metrics"
        summary["metric_schema"] = "sclambda_de_metrics_json"
        summary["evaluation_protocol"] = "scLAMBDA recomputed DE metrics; fivefold held-out test metrics"

    write_csv(FOLD_CSV, fold_fields, folds)
    write_csv(SUMMARY_CSV, summaries_fields, summaries)
    FOLD_JSON.write_text(json.dumps(folds, indent=2) + "\n")
    SUMMARY_JSON.write_text(json.dumps(summaries, indent=2) + "\n")

    manifest = json.loads(MANIFEST.read_text())
    manifest.setdefault("sources", {})["sclambda_de_metrics"] = str(SOURCE)
    manifest["sclambda_de_metrics"] = {
        "source": str(SOURCE),
        "records_applied": applied,
        "datasets_with_de_metrics": source_datasets,
        "missing_datasets": sorted({"adamson", "dixit", "norman", "replogle_k562_essential", "replogle_rpe1_essential"} - set(source_datasets)),
        "metrics": list(METRICS),
        "norman_status": "missing",
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"applied": applied, "datasets": source_datasets, "missing_datasets": manifest["sclambda_de_metrics"]["missing_datasets"]}, indent=2))


if __name__ == "__main__":
    main()
