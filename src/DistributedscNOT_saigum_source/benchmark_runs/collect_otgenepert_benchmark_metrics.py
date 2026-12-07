from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmark_runs.otgenepert_benchmark_common import DATASET_SPECS

MODEL_CHOICES = ["baseline", "retrieval", "retrieval_composed_delta"]


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as handle:
        fieldnames: list[str] = []
        for row in rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if fieldnames:
            writer.writeheader()
            writer.writerows(rows)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as handle:
        json.dump(payload, handle, indent=2)


def aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault((str(row["dataset"]), str(row["model"])), []).append(row)

    summary_rows: list[dict[str, Any]] = []
    for (dataset, model), group_rows in sorted(grouped.items()):
        summary: dict[str, Any] = {
            "dataset": dataset,
            "model": model,
            "num_completed_folds": len(group_rows),
        }
        metric_keys = [key for key in group_rows[0].keys() if key not in {"dataset", "model", "fold", "metrics_path"}]
        for key in metric_keys:
            values = [row[key] for row in group_rows if isinstance(row[key], (int, float))]
            if not values:
                continue
            mean_value = sum(values) / len(values)
            var_value = sum((value - mean_value) ** 2 for value in values) / len(values)
            summary[f"{key}_mean"] = mean_value
            summary[f"{key}_std"] = var_value ** 0.5
        summary_rows.append(summary)
    return summary_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect OTGenePert benchmark task metrics into flat logs.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=sorted(DATASET_SPECS.keys()),
        choices=sorted(DATASET_SPECS.keys()),
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["baseline", "retrieval"],
        choices=MODEL_CHOICES,
    )
    parser.add_argument(
        "--output-root",
        default=str(REPO_ROOT / "benchmark_runs" / "retrieval_otgenepert_task_benchmark"),
    )
    parser.add_argument(
        "--log-root",
        default="/home2/saigum/DistributedscNOT/job_launch/logs_retrieval_otgenepert_benchmark",
    )
    parser.add_argument("--n-folds", type=int, default=5)
    args = parser.parse_args()

    output_root = Path(args.output_root).resolve()
    log_root = Path(args.log_root)

    fold_rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    for dataset in list(dict.fromkeys(args.datasets)):
        for model in list(dict.fromkeys(args.models)):
            for fold_idx in range(args.n_folds):
                metrics_path = output_root / "runs" / dataset / model / f"fold_{fold_idx}" / "ot_gene_pert_metrics.json"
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
                    "fold": fold_idx,
                    "metrics_path": str(metrics_path),
                }
                row.update(metrics)
                fold_rows.append(row)

    summary_rows = aggregate(fold_rows) if fold_rows else []

    write_csv(log_root / "all_task_metrics.csv", fold_rows)
    write_json(log_root / "all_task_metrics.json", fold_rows)
    write_csv(log_root / "summary_metrics.csv", summary_rows)
    write_json(log_root / "summary_metrics.json", summary_rows)
    write_json(log_root / "collection_failures.json", failures)


if __name__ == "__main__":
    main()
