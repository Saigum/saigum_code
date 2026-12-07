#!/usr/bin/env python3
"""Collect differentiable-retrieval fold metrics into one JSON artifact."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN_ROOT = REPO_ROOT / "benchmark_runs" / "soft_retrieval_five_datasets" / "soft_retrieval_family_v1"


def read_json(path: Path) -> dict[str, Any]:
    with path.open() as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    run_root = args.run_root.resolve()
    output_path = (args.output or (run_root / "differentiable_retrieval_metrics.json")).resolve()
    metrics_root = run_root / "runs"

    folds: list[dict[str, Any]] = []
    for metrics_path in sorted(metrics_root.glob("*/**/fold_*/ot_gene_pert_metrics.json")):
        relative = metrics_path.relative_to(metrics_root)
        dataset, model, fold_dir, _ = relative.parts
        fold = int(fold_dir.removeprefix("fold_"))
        metrics = read_json(metrics_path)
        folds.append(
            {
                "dataset": dataset,
                "model": model,
                "fold": fold,
                "status": "completed",
                "metrics_path": str(metrics_path),
                "test_metrics": {key: value for key, value in metrics.items() if key.startswith("test/")},
                "training_metrics": {
                    key: value for key, value in metrics.items() if key.startswith("ot_gene_pert/")
                },
            }
        )

    status_path = run_root / "orchestrator" / "task_status.csv"
    statuses: list[dict[str, str]] = []
    if status_path.exists():
        import csv

        with status_path.open(newline="") as handle:
            statuses = list(csv.DictReader(handle))

    status_counts = Counter(row.get("status", "unknown") for row in statuses)
    completed_keys = {(row["dataset"], row["model"], int(row["fold"])) for row in folds}
    missing: list[dict[str, Any]] = []
    for row in statuses:
        key = (row.get("dataset", ""), row.get("model", ""), int(row.get("fold", -1)))
        if key not in completed_keys:
            missing.append(
                {
                    "dataset": key[0],
                    "model": key[1],
                    "fold": key[2],
                    "status": row.get("status", "unknown"),
                    "output_dir": row.get("output_dir", ""),
                }
            )

    summary: dict[str, dict[str, dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
    metric_values: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for row in folds:
        for metric, value in row["test_metrics"].items():
            if isinstance(value, (int, float)):
                metric_values[(row["dataset"], row["model"], metric)].append(float(value))
    for (dataset, model, metric), values in sorted(metric_values.items()):
        mean = sum(values) / len(values)
        variance = sum((value - mean) ** 2 for value in values) / len(values)
        summary[dataset][model][f"{metric}_mean"] = mean
        summary[dataset][model][f"{metric}_std"] = variance**0.5
        summary[dataset][model][f"{metric}_n_folds"] = float(len(values))

    payload = {
        "run_root": str(run_root),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "num_scheduled_jobs": len(statuses),
        "num_completed_jobs": len(folds),
        "num_missing_or_incomplete_jobs": len(missing),
        "status_counts": dict(status_counts),
        "fold_metrics": folds,
        "summary": {dataset: dict(models) for dataset, models in summary.items()},
        "missing_or_incomplete": missing,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    print(f"Wrote {len(folds)} completed job metrics and {len(missing)} incomplete jobs to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
