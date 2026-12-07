#!/usr/bin/env python3
"""Aggregate scLAMBDA test metrics and merge them into final_resultset."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev


TEST_METRICS = [
    "test/mse",
    "test/de_mse",
    "test/avg_pvalue",
    "test/pseudo_bulked_pcc",
    "test/pseudo_bulked_pcc_de",
    "test/pseudo_bulked_delta_pcc",
    "test/pseudo_bulked_delta_pcc_de",
    "test/signflip_percentage",
    "test/singflip_percentage_de",
    "test/wass2_dist",
    "test/emd_dist",
    "test/sinkhorn_dist",
    "test/sliced_wasserstein_dist",
    "test/mmd",
    "test/deg_overlap",
    "test/deg_accuracy",
    "test/deg_precision",
    "test/deg_recall",
    "test/deg_f1",
    "test/deg_jaccard",
    "test/deg_true_count",
    "test/deg_predicted_count",
]


def read_json(path: Path):
    with path.open() as handle:
        return json.load(handle)


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(payload, handle, indent=2, allow_nan=True)
        handle.write("\n")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})


def finite_float(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number == number and abs(number) != float("inf") else None


def summarize(rows: list[dict]) -> list[dict]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["dataset"], row["model"])].append(row)
    summaries = []
    for (dataset, model), group in sorted(grouped.items()):
        summary = {
            "dataset": dataset,
            "model": model,
            "num_completed_folds": len(group),
            "source_bundle": "sclambda_fixed_splits_20260801",
        }
        for metric in TEST_METRICS:
            values = [finite_float(row.get(metric)) for row in group]
            values = [value for value in values if value is not None]
            if values:
                summary[f"{metric}_mean"] = mean(values)
                summary[f"{metric}_std"] = pstdev(values) if len(values) > 1 else 0.0
        summaries.append(summary)
    return summaries


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation-root", type=Path, required=True)
    parser.add_argument("--final-resultset", type=Path, default=Path("/scratch/saigum/final_resultset"))
    args = parser.parse_args()

    eval_rows = []
    for path in sorted((args.evaluation_root / "runs").glob("*/fold_*/sclambda_test_metrics.json")):
        metrics = read_json(path)
        row = {
            "dataset": metrics["dataset"],
            "model": "sclambda",
            "fold": int(metrics["fold"]),
            "metrics_path": str(path),
            "source_bundle": "sclambda_fixed_splits_20260801",
        }
        row.update({key: metrics.get(key, "") for key in TEST_METRICS})
        for key in (
            "test/n_test_conditions",
            "test/n_test_cells",
            "test/n_control_cells",
            "test/n_de_conditions",
            "test/deg_scored_conditions",
            "test/prediction_control_cells",
            "test/deg_control_cells",
            "test/pvalue_skipped",
            "test/deg_method",
            "test/distribution_metrics_approximate",
            "test/distribution_sample_size",
            "test/distribution_only",
        ):
            if key in metrics:
                row[key] = metrics[key]
        row["checkpoint_path"] = metrics.get("checkpoint_path", "")
        row["data_path"] = metrics.get("data_path", "")
        row["split_path"] = metrics.get("split_path", "")
        row["missing_embedding_count"] = metrics.get("missing_embedding_count", "")
        eval_rows.append(row)
    eval_rows.sort(key=lambda row: (row["dataset"], row["fold"]))
    eval_summaries = summarize(eval_rows)

    write_csv(args.evaluation_root / "fold_metrics.csv", eval_rows)
    write_json(args.evaluation_root / "fold_metrics.json", eval_rows)
    write_csv(args.evaluation_root / "summary_metrics.csv", eval_summaries)
    write_json(args.evaluation_root / "summary_metrics.json", eval_summaries)

    status_path = args.evaluation_root / "evaluation_status.json"
    status = read_json(status_path) if status_path.exists() else []
    failures = [row for row in status if row.get("status") not in {"completed", "already_completed"}]
    write_json(args.evaluation_root / "collection_failures.json", failures)

    final_fold_path = args.final_resultset / "fold_metrics.csv"
    final_summary_path = args.final_resultset / "summary_metrics.csv"
    final_folds = read_csv(final_fold_path)
    final_summaries = read_csv(final_summary_path)
    fold_index = {(row.get("dataset"), str(row.get("fold")), row.get("model")): index for index, row in enumerate(final_folds)}
    for eval_row in eval_rows:
        key = (eval_row["dataset"], str(eval_row["fold"]), "sclambda")
        if key in fold_index:
            target = final_folds[fold_index[key]]
            # Distribution-only reruns intentionally omit the other metrics;
            # preserve the already-collected values in final_resultset.
            target.update({key: value for key, value in eval_row.items() if value != ""})
        else:
            final_folds.append(eval_row)

    summary_index = {(row.get("dataset"), row.get("model")): index for index, row in enumerate(final_summaries)}
    for eval_summary in eval_summaries:
        key = (eval_summary["dataset"], "sclambda")
        if key in summary_index:
            final_summaries[summary_index[key]].update({key: value for key, value in eval_summary.items() if value != ""})
        else:
            final_summaries.append(eval_summary)

    write_csv(final_fold_path, final_folds)
    write_json(args.final_resultset / "fold_metrics.json", final_folds)
    write_csv(final_summary_path, final_summaries)
    write_json(args.final_resultset / "summary_metrics.json", final_summaries)
    write_csv(args.final_resultset / "sclambda_metrics.csv", [row for row in final_folds if row.get("model") == "sclambda"])
    write_json(args.final_resultset / "sclambda_metrics.json", [row for row in final_folds if row.get("model") == "sclambda"])

    schema_path = args.final_resultset / "metric_schema.json"
    if schema_path.exists():
        schema = read_json(schema_path)
        schema["sclambda_test_reported_metrics"] = TEST_METRICS
        schema["sclambda_not_reported"] = [
            metric for metric in schema.get("sclambda_not_reported", []) if metric not in TEST_METRICS
        ]
        low_memory = any(
            bool(read_json(path).get("test/pvalue_skipped"))
            for path in sorted((args.evaluation_root / "runs").glob("*/fold_*/sclambda_test_metrics.json"))
        )
        schema["sclambda_evaluation_note"] = (
            "Held-out test metrics were computed from each completed fold checkpoint using the same metric field names as the DistributedscNOT/TxPert evaluator."
            + (
                " Low-memory evaluations skip p-values and use absolute predicted mean effect for DEG ranking; distribution metrics are full-set unless test/distribution_metrics_approximate is true."
                if low_memory
                else ""
            )
        )
        write_json(schema_path, schema)

    readme_path = args.final_resultset / "README.md"
    if readme_path.exists():
        readme = readme_path.read_text()
        readme = readme.replace(
            "scLAMBDA reported final training loss and validation Pearson correlation delta. It did not run the downstream held-out evaluation that produces the OTGenePert/GEARS/TxPert `test/*` metrics, so those columns are blank for scLAMBDA rows.",
            "scLAMBDA rows now include held-out test metrics computed from the trained checkpoints with the same metric definitions used by the OTGenePert/TxPert result bundles. Training loss and validation Pearson correlation delta remain in the `sclambda/` fields.",
        )
        readme_path.write_text(readme)

    print(json.dumps({"evaluated_folds": len(eval_rows), "failures": len(failures)}, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
