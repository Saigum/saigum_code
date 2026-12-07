#!/usr/bin/env python3
"""Consolidate all available regular TxPert metrics into final_resultset.

The three-dataset TxPert collection and the Replogle native collection use
different labels and metric schemas.  This script keeps those labels for
backwards compatibility, but merges every available source metric into the
matching final fold row and records the evaluation protocol explicitly.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev
from typing import Any


DEFAULT_FINAL = Path("/scratch/saigum/final_resultset")
DEFAULT_THREE_DATASET = Path(
    "/scratch/saigum/DistributedscNOT/benchmark_runs/"
    "txpert_otgenepert_metrics_eval_20260711/fold_metrics.csv"
)
DEFAULT_NATIVE = Path(
    "/scratch/saigum/TxPert/runs/fivefold_fixed_splits/"
    "replogle_txpert_fixed_splits_20260726/collected_metrics_txpert_native/"
    "fold_metrics.csv"
)
DEFAULT_POSTHOC = Path("/scratch/saigum/scLAMBDA/txpert_logged_metrics/runs")


def read_csv(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows({field: row.get(field, "") for field in fields} for row in rows)


def write_json(path: Path, payload: Any) -> None:
    with path.open("w") as handle:
        json.dump(payload, handle, indent=2, allow_nan=True)
        handle.write("\n")


def fold_number(value: Any) -> str:
    try:
        return str(int(float(value)))
    except (TypeError, ValueError):
        return str(value)


def key(row: dict[str, Any], model: str | None = None) -> tuple[str, str, str]:
    return (
        str(row.get("dataset", "")),
        model or str(row.get("model", "")),
        fold_number(row.get("fold", "")),
    )


def present(value: Any) -> bool:
    return value not in (None, "", "nan", "NaN", "None")


def merge_nonempty(target: dict[str, Any], source: dict[str, Any]) -> int:
    changed = 0
    for field, value in source.items():
        if present(value) and target.get(field, "") != value:
            target[field] = value
            changed += 1
    return changed


def numeric(value: Any) -> float | None:
    if not present(value):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def update_summaries(final: Path, affected: set[tuple[str, str]]) -> None:
    fold_rows = read_csv(final / "fold_metrics.csv")
    summaries = read_csv(final / "summary_metrics.csv")
    summary_index = {(r.get("dataset"), r.get("model")): i for i, r in enumerate(summaries)}

    for dataset, model in sorted(affected):
        group = [r for r in fold_rows if (r.get("dataset"), r.get("model")) == (dataset, model)]
        if not group:
            continue
        index = summary_index.get((dataset, model))
        if index is None:
            summary: dict[str, Any] = {"dataset": dataset, "model": model}
            summaries.append(summary)
            index = len(summaries) - 1
            summary_index[(dataset, model)] = index
        else:
            summary = summaries[index]

        summary["num_completed_folds"] = len(group)
        fields = set(field for row in group for field in row)
        excluded = {"dataset", "model", "fold", "source_path", "metrics_path"}
        for field in sorted(fields - excluded):
            values = [numeric(row.get(field)) for row in group]
            values = [value for value in values if value is not None]
            if values:
                summary[f"{field}_mean"] = mean(values)
                summary[f"{field}_std"] = pstdev(values) if len(values) > 1 else 0.0

        protocols = sorted({str(row["evaluation_protocol"]) for row in group if present(row.get("evaluation_protocol"))})
        if protocols:
            summary["evaluation_protocol"] = ",".join(protocols)

    write_csv(final / "summary_metrics.csv", summaries)
    write_json(final / "summary_metrics.json", summaries)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--final-resultset", type=Path, default=DEFAULT_FINAL)
    parser.add_argument("--three-dataset-source", type=Path, default=DEFAULT_THREE_DATASET)
    parser.add_argument("--native-source", type=Path, default=DEFAULT_NATIVE)
    parser.add_argument("--posthoc-root", type=Path, default=DEFAULT_POSTHOC)
    args = parser.parse_args()

    final = args.final_resultset
    final_rows = read_csv(final / "fold_metrics.csv")
    index = {key(row): row for row in final_rows}
    affected: set[tuple[str, str]] = set()
    audit: dict[str, Any] = {
        "three_dataset_source": str(args.three_dataset_source),
        "native_source": str(args.native_source),
        "posthoc_root": str(args.posthoc_root),
        "merged": {"three_dataset_folds": 0, "native_folds": 0, "posthoc_folds": 0},
        "unmatched": [],
        "metric_fields": {"three_dataset": [], "native": [], "posthoc": []},
    }

    # Adamson/Dixit/Norman: merge the complete OTGenePert-style TxPert table.
    for source in read_csv(args.three_dataset_source):
        target = index.get(key(source, "txpert"))
        if target is None:
            audit["unmatched"].append({"source": "three_dataset", "key": key(source, "txpert")})
            continue
        metric_fields = {
            field: value
            for field, value in source.items()
            if field not in {"dataset", "model", "fold", "prediction_dir", "metrics_path"}
            and present(value)
        }
        merge_nonempty(target, metric_fields)
        target["metrics_path"] = source.get("metrics_path", target.get("metrics_path", ""))
        target["prediction_dir"] = source.get("prediction_dir", "")
        target["evaluation_protocol"] = "otgenepert_style"
        target["txpert/original_model"] = "gat"
        target["txpert/source_metrics_path"] = source.get("metrics_path", "")
        target["txpert/source_prediction_dir"] = source.get("prediction_dir", "")
        audit["metric_fields"]["three_dataset"] = sorted(set(audit["metric_fields"]["three_dataset"]) | set(metric_fields))
        audit["merged"]["three_dataset_folds"] += 1
        affected.add((target["dataset"], target["model"]))

    # Replogle: merge the native TxPert training/inference log collection.
    for source in read_csv(args.native_source):
        target = index.get(key(source, "txpert_native"))
        if target is None:
            audit["unmatched"].append({"source": "native", "key": key(source, "txpert_native")})
            continue
        native_fields = {
            field: value
            for field, value in source.items()
            if field not in {"dataset", "model", "fold", "metrics_path"} and present(value)
        }
        merge_nonempty(target, native_fields)
        target["original_model"] = source.get("model", "gat")
        target["txpert/test_pearson_delta"] = source.get("test_pearson_delta", target.get("txpert/test_pearson_delta", ""))
        target["txpert/test_fast_retrieval"] = source.get("test_fast_retrieval", target.get("txpert/test_fast_retrieval", ""))
        target["txpert/val_pearson_delta"] = source.get("val_pearson_delta_best", target.get("txpert/val_pearson_delta", ""))
        target["txpert_native/source_metrics_path"] = source.get("metrics_path", "")
        target["evaluation_protocol"] = "txpert_native_training_log"
        audit["metric_fields"]["native"] = sorted(set(audit["metric_fields"]["native"]) | set(native_fields))
        audit["merged"]["native_folds"] += 1
        affected.add((target["dataset"], target["model"]))

    # Replogle: merge every field from the successful low-memory artifact JSON.
    for path in sorted(args.posthoc_root.glob("*/txpert_native/fold_*/metrics.json")):
        with path.open() as handle:
            source = json.load(handle)
        target = index.get(key(source, "txpert_native"))
        if target is None:
            audit["unmatched"].append({"source": "posthoc", "key": key(source, "txpert_native")})
            continue
        posthoc_fields = {
            field: value
            for field, value in source.items()
            if field not in {"dataset", "model", "fold"} and present(value)
        }
        merge_nonempty(target, posthoc_fields)
        target["metrics_path"] = str(path)
        target["txpert_native/posthoc_metrics_path"] = str(path)
        target["evaluation_protocol"] = "txpert_native_training_log+lowmem_posthoc"
        audit["metric_fields"]["posthoc"] = sorted(set(audit["metric_fields"]["posthoc"]) | set(posthoc_fields))
        audit["merged"]["posthoc_folds"] += 1
        affected.add((target["dataset"], target["model"]))

    write_csv(final / "fold_metrics.csv", final_rows)
    write_json(final / "fold_metrics.json", final_rows)
    update_summaries(final, affected)

    audit["affected_model_groups"] = sorted([list(value) for value in affected])
    write_json(final / "txpert_consolidation_audit.json", audit)

    schema_path = final / "metric_schema.json"
    schema = json.loads(schema_path.read_text()) if schema_path.exists() else {}
    schema["regular_txpert_consolidation"] = {
        "model_identity": "Both txpert and txpert_native rows are regular TxPert GAT (original model: gat). The labels are retained for source compatibility.",
        "evaluation_protocols": {
            "otgenepert_style": "Complete source table for Adamson, Dixit, and Norman.",
            "txpert_native_training_log": "Native TxPert fold metrics for Replogle K562 and RPE1.",
            "txpert_native_training_log+lowmem_posthoc": "Native metrics plus held-out artifact metrics for Replogle K562 and RPE1.",
        },
        "source_metric_tables": audit["metric_fields"],
        "audit_file": "txpert_consolidation_audit.json",
    }
    write_json(schema_path, schema)

    manifest_path = final / "fusion_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
    else:
        manifest = {}
    manifest["regular_txpert_consolidation"] = audit
    write_json(manifest_path, manifest)

    print(json.dumps(audit["merged"], indent=2))
    print(f"Updated {len(affected)} model groups in {final}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
