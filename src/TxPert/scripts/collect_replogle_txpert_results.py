#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any


DEFAULT_RUN_NAME = "replogle_txpert_fixed_splits_20260726"
DEFAULT_DATASETS = ("replogle_k562_essential", "replogle_rpe1_essential")
DEFAULT_FOLDS = (0, 1, 2, 3, 4)
DEFAULT_MODEL = "gat"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect TxPert Replogle fold results into flat CSV/JSON summaries."
    )
    parser.add_argument(
        "--run-root",
        type=Path,
        default=Path("runs") / "fivefold_fixed_splits" / DEFAULT_RUN_NAME,
    )
    parser.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS))
    parser.add_argument("--folds", nargs="+", type=int, default=list(DEFAULT_FOLDS))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Defaults to <run-root>/collected_metrics_txpert_native",
    )
    return parser.parse_args()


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


def load_task_status(path: Path) -> dict[tuple[str, int], dict[str, str]]:
    if not path.exists():
        return {}
    with path.open() as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    return {(str(r["dataset"]), int(r["fold"])): r for r in rows}


def read_metrics_csv(path: Path) -> list[dict[str, str]]:
    with path.open() as handle:
        return list(csv.DictReader(handle))


def last_float(rows: list[dict[str, str]], key: str) -> float | None:
    for row in reversed(rows):
        value = row.get(key, "")
        if value not in ("", None):
            return float(value)
    return None


def max_float(rows: list[dict[str, str]], key: str) -> float | None:
    values = []
    for row in rows:
        value = row.get(key, "")
        if value not in ("", None):
            values.append(float(value))
    if not values:
        return None
    return max(values)


def best_checkpoint_epoch(checkpoint_dir: Path) -> int | None:
    epoch_pattern = re.compile(r"epoch=(\d+)-step=\d+\.ckpt$")
    best_epoch = None
    for path in checkpoint_dir.glob("epoch=*-step=*.ckpt"):
        match = epoch_pattern.match(path.name)
        if not match:
            continue
        epoch = int(match.group(1))
        if best_epoch is None or epoch > best_epoch:
            best_epoch = epoch
    return best_epoch


def aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["dataset"]), str(row["model"]))].append(row)

    summary_rows: list[dict[str, Any]] = []
    for (dataset, model), group_rows in sorted(grouped.items()):
        summary: dict[str, Any] = {
            "dataset": dataset,
            "model": model,
            "num_completed_folds": len(group_rows),
        }
        metric_keys = [
            "test_pearson_delta",
            "test_fast_retrieval",
            "val_pearson_delta_last",
            "val_pearson_delta_best",
        ]
        for key in metric_keys:
            values = [
                float(row[key])
                for row in group_rows
                if row.get(key) is not None and not math.isnan(float(row[key]))
            ]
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
    run_root = args.run_root.resolve()
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else run_root / "collected_metrics_txpert_native"
    )
    orchestrator_dir = run_root / f"node_local_orchestrator_{args.model}"
    task_status = load_task_status(orchestrator_dir / "task_status.csv")

    completed_rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    for dataset in args.datasets:
        for fold in args.folds:
            key = (dataset, fold)
            status_row = task_status.get(key, {})
            run_dir = run_root / "runs" / dataset / args.model / f"fold_{fold}"
            metrics_path = run_dir / "lightning_logs" / "version_0" / "metrics.csv"
            task_log_path = orchestrator_dir / "task_logs" / f"{dataset}_{args.model}_fold_{fold}.log"

            if not metrics_path.exists():
                failures.append(
                    {
                        "dataset": dataset,
                        "model": args.model,
                        "fold": fold,
                        "status": status_row.get("status", "missing"),
                        "returncode": status_row.get("returncode", ""),
                        "reason": "missing_metrics_csv",
                        "metrics_path": str(metrics_path),
                        "task_log_path": str(task_log_path),
                    }
                )
                continue

            rows = read_metrics_csv(metrics_path)
            test_pearson_delta = last_float(rows, "test_pearson_delta")
            test_fast_retrieval = last_float(rows, "test_fast_retrieval")
            val_last = last_float(rows, "val_pearson_delta")
            val_best = max_float(rows, "val_pearson_delta")
            completed_rows.append(
                {
                    "dataset": dataset,
                    "model": args.model,
                    "fold": fold,
                    "status": status_row.get("status", "completed"),
                    "returncode": status_row.get("returncode", 0),
                    "metrics_path": str(metrics_path),
                    "checkpoint_dir": str(run_dir / "checkpoints"),
                    "best_checkpoint_epoch": best_checkpoint_epoch(run_dir / "checkpoints"),
                    "test_pearson_delta": test_pearson_delta,
                    "test_fast_retrieval": test_fast_retrieval,
                    "val_pearson_delta_last": val_last,
                    "val_pearson_delta_best": val_best,
                    "num_metric_rows": len(rows),
                }
            )

    summary_rows = aggregate(completed_rows)
    write_csv(output_dir / "fold_metrics.csv", completed_rows)
    write_json(output_dir / "fold_metrics.json", completed_rows)
    write_csv(output_dir / "summary_metrics.csv", summary_rows)
    write_json(output_dir / "summary_metrics.json", summary_rows)
    write_json(output_dir / "collection_failures.json", failures)

    print(f"Wrote collection bundle to {output_dir}")
    print(f"Completed folds: {len(completed_rows)}")
    print(f"Failures: {len(failures)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
