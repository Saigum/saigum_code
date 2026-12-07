#!/usr/bin/env python3
"""Fuse signed-retrieval v2 fold records and recomputed TxPert summaries."""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev

ROOT = Path(__file__).resolve().parent
SIGNED = ROOT / "signed_retrieval_v2_all_folds_metrics.json"
TXPERT = ROOT / "txpert_recomputed.json"
FOLD_CSV = ROOT / "fold_metrics.csv"
SUMMARY_CSV = ROOT / "summary_metrics.csv"
TXPERT_UPDATES = ROOT / "txpert_metric_updates.csv"
MANIFEST = ROOT / "fusion_manifest.json"

VARIANTS = {
    "retrieval_composed_delta_entmax_retrieval_pretrain_deweighted_v2": "C0",
    "retrieval_composed_delta_entmax_signed_residual_v2": "S1",
    "retrieval_composed_delta_entmax_signed_residual_oracle_v2": "S2",
}
DATASETS = {
    "adamson", "norman", "replogle_k562_essential", "replogle_rpe1_essential"
}


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        return list(reader.fieldnames or []), list(reader)


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows({field: row.get(field, "") for field in fields} for row in rows)


def add_fields(fields: list[str], additions: list[str]) -> list[str]:
    result = list(fields)
    seen = set(fields)
    for field in additions:
        if field not in seen:
            result.append(field)
            seen.add(field)
    return result


def key(row: dict) -> tuple[str, str, int]:
    return str(row["dataset"]), str(row["model"]), int(float(row["fold"]))


def main() -> None:
    signed = json.loads(SIGNED.read_text())
    txpert = json.loads(TXPERT.read_text())
    records = signed["records"]
    if not signed["complete"] or len(records) != signed["record_count"] != signed["expected_record_count"] != 60:
        raise ValueError("Signed retrieval source is not the expected complete 60-record set")
    if signed["missing_records"] or signed["unexpected_records"]:
        raise ValueError("Signed retrieval source reports missing or unexpected records")
    if set(signed["datasets"]) != DATASETS or set(signed["models"]) != set(VARIANTS):
        raise ValueError("Unexpected signed retrieval datasets or models")
    expected = {(dataset, model, fold) for dataset in DATASETS for model in VARIANTS for fold in range(5)}
    actual = {key(record) for record in records}
    if actual != expected or len(actual) != len(records):
        raise ValueError("Signed retrieval records contain a duplicate or missing fold")
    metric_keys = list(signed["metric_keys"])
    for record in records:
        if not set(record["metrics"]).issubset(metric_keys):
            raise ValueError(f"Metric field mismatch for {key(record)}")
        if any(not isinstance(value, (int, float)) or not math.isfinite(value)
               for value in record["metrics"].values()):
            raise ValueError(f"Non-finite or nonnumeric metric for {key(record)}")
    if set(txpert["datasets"]) != DATASETS:
        raise ValueError("Unexpected recomputed TxPert dataset set")
    if txpert.get("method") != "txpert":
        raise ValueError("Unexpected recomputed TxPert method")

    fold_fields, existing_folds = read_csv(FOLD_CSV)
    summary_fields, existing_summaries = read_csv(SUMMARY_CSV)
    fold_fields = add_fields(fold_fields, metric_keys)
    fold_fields = add_fields(fold_fields, ["variant_label"])
    txpert_metric_keys = sorted({metric for item in txpert["datasets"].values()
                                 for metric in item["metrics"]})
    summary_fields = add_fields(summary_fields, [f"{metric}_{suffix}"
                                                  for metric in metric_keys + txpert_metric_keys
                                                  for suffix in ("mean", "std")])
    summary_fields = add_fields(summary_fields, ["variant_label", "recomputed_metrics_source"])

    retained_folds = [row for row in existing_folds if row["model"] not in VARIANTS]
    new_folds = []
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for record in records:
        dataset, model, fold = key(record)
        row = {field: "" for field in fold_fields}
        row.update(record["metrics"])
        row.update({
            "dataset": dataset, "model": model, "fold": fold,
            "variant_label": VARIANTS[model],
            "model_label": f"Signed retrieval v2 {VARIANTS[model]}",
            "source_path": record["metrics_path"],
            "metrics_path": record["metrics_path"],
            "source_root": signed["run_root"],
            "source_bundle": SIGNED.name,
            "source_result_root": str(SIGNED),
            "source_table": "records",
            "metric_schema": "signed_retrieval_v2",
            "retrieval_mode": "entmax",
            "evaluation_protocol": "signed_retrieval_v2 five-fold evaluation",
            "status": "completed", "returncode": 0,
        })
        new_folds.append(row)
        groups[(dataset, model)].append(row)
    merged_folds = retained_folds + new_folds
    fold_keys = [key(row) for row in merged_folds]
    if len(fold_keys) != len(set(fold_keys)):
        raise ValueError("Duplicate fold keys after merge")

    retained_summaries = [row for row in existing_summaries if row["model"] not in VARIANTS]
    new_summaries = []
    for (dataset, model), rows in sorted(groups.items()):
        summary = {field: "" for field in summary_fields}
        summary.update({
            "dataset": dataset, "model": model,
            "num_completed_folds": len(rows),
            "variant_label": VARIANTS[model],
            "model_label": rows[0]["model_label"],
            "source_root": signed["run_root"],
            "source_bundle": SIGNED.name,
            "source_result_root": str(SIGNED),
            "source_table": "records",
            "metric_schema": "signed_retrieval_v2",
            "retrieval_mode": "entmax",
            "evaluation_protocol": "signed_retrieval_v2 five-fold evaluation",
            "status": "completed",
        })
        for metric in metric_keys:
            values = [float(row[metric]) for row in rows if row.get(metric, "") != ""]
            if not values:
                continue
            summary[f"{metric}_mean"] = mean(values)
            summary[f"{metric}_std"] = pstdev(values)
        new_summaries.append(summary)

    updated_txpert = []
    for dataset, item in txpert["datasets"].items():
        target_model = "txpert_native" if dataset.startswith("replogle") else "txpert"
        matches = [row for row in retained_summaries if row["dataset"] == dataset and row["model"] == target_model]
        if len(matches) != 1 or item["num_completed_folds"] != 5:
            raise ValueError(f"Expected one five-fold TxPert summary for {dataset}")
        row = matches[0]
        for metric, statistics in item["metrics"].items():
            for suffix in ("mean", "std"):
                value = statistics[suffix]
                if not isinstance(value, (int, float)) or not math.isfinite(value):
                    raise ValueError(f"Invalid TxPert {metric} {suffix} for {dataset}")
                row[f"{metric}_{suffix}"] = value
        row["recomputed_metrics_source"] = str(TXPERT)
        updated_txpert.append((dataset, target_model))

    merged_summaries = retained_summaries + new_summaries
    summary_keys = [(row["dataset"], row["model"]) for row in merged_summaries]
    if len(summary_keys) != len(set(summary_keys)):
        raise ValueError("Duplicate summary keys after merge")

    # The plot generators use this overlay. Supply all recomputed means and
    # standard deviations; retain the Dixit-only update absent from this JSON.
    update_fields, old_updates = read_csv(TXPERT_UPDATES)
    selected_metrics = ["test/pseudo_bulked_pcc_de", "test/pseudo_bulked_delta_pcc_de",
                        "test/de_mse", "test/singflip_percentage_de", "test/mse",
                        "test/pseudo_bulked_delta_pcc"]
    update_fields = add_fields(update_fields, [f"{metric}_{suffix}"
                                               for metric in selected_metrics
                                               for suffix in ("mean", "std")])
    updated_keys = set(updated_txpert)
    update_rows = [row for row in old_updates if (row["dataset"], row["model"]) not in updated_keys]
    for dataset, model in sorted(updated_txpert):
        source = txpert["datasets"][dataset]["metrics"]
        row = {field: "" for field in update_fields}
        row.update({"dataset": dataset, "model": model})
        for metric in selected_metrics:
            for suffix in ("mean", "std"):
                row[f"{metric}_{suffix}"] = source[metric][suffix]
        update_rows.append(row)

    write_csv(FOLD_CSV, fold_fields, merged_folds)
    write_csv(SUMMARY_CSV, summary_fields, merged_summaries)
    (ROOT / "fold_metrics.json").write_text(json.dumps(merged_folds, indent=2) + "\n")
    (ROOT / "summary_metrics.json").write_text(json.dumps(merged_summaries, indent=2) + "\n")
    write_csv(TXPERT_UPDATES, update_fields, update_rows)

    manifest = json.loads(MANIFEST.read_text())
    manifest.setdefault("sources", {})["signed_retrieval_v2"] = str(SIGNED)
    manifest["sources"]["txpert_recomputed"] = str(TXPERT)
    manifest.setdefault("row_counts", {})["fold_metrics"] = len(merged_folds)
    manifest["row_counts"]["summary_metrics"] = len(merged_summaries)
    manifest["row_counts"]["signed_retrieval_v2_folds"] = len(new_folds)
    manifest["signed_retrieval_v2"] = {
        "source": str(SIGNED), "variants": VARIANTS,
        "datasets": sorted(DATASETS), "completed_folds": len(new_folds),
        "complete": True,
    }
    manifest["txpert_recomputed"] = {
        "source": str(TXPERT), "summary_rows_updated": len(updated_txpert),
        "datasets": sorted(txpert["datasets"]),
        "note": "Recomputed means and SDs are summary-only; original TxPert fold metrics remain unchanged.",
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"new_signed_folds": len(new_folds), "new_signed_summaries": len(new_summaries),
                      "txpert_summaries_updated": len(updated_txpert),
                      "fold_rows": len(merged_folds), "summary_rows": len(merged_summaries)}, indent=2))


if __name__ == "__main__":
    main()
