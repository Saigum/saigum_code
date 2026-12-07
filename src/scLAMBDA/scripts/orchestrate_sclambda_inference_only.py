#!/usr/bin/env python3
"""Retry only failed scLAMBDA inference tasks with trained checkpoints.

The scheduler discovers tasks from ``train_inference_status.json`` files.  It
selects only tasks whose training status is completed, whose checkpoint exists,
and whose inference status is failed.  It never schedules training.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any


DEFAULT_RUN_ROOT = Path("/scratch/saigum/scLAMBDA/runs/fivefold_fixed_splits/sclambda_fixed_splits_20260907")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--evaluation-root", type=Path, default=None)
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--folds", nargs="+", type=int, default=None)
    parser.add_argument("--gpu-ids", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--max-parallel", type=int, default=3)
    parser.add_argument("--python-bin", default=sys.executable)
    parser.add_argument("--evaluator", choices=("lowmem", "full"), default="lowmem")
    parser.add_argument("--prediction-batch-size", type=int, default=64)
    parser.add_argument("--prediction-control-cells", type=int, default=0)
    parser.add_argument("--deg-control-cells", type=int, default=1024)
    parser.add_argument("--distribution-sample-size", type=int, default=0)
    parser.add_argument("--cpus-per-allocation", type=int, default=32)
    parser.add_argument("--memory-gb", type=int, default=102)
    parser.add_argument("--poll-seconds", type=float, default=15.0)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(payload, handle, indent=2, allow_nan=True)
        handle.write("\n")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = ["dataset", "fold", "status", "gpu_id", "returncode", "run_dir", "log_path"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row.get(field, "") for field in fields} for row in rows)


def log_line(path: Path, message: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {message}\n")


def discover_tasks(args: argparse.Namespace, run_root: Path, evaluation_root: Path, state_dir: Path) -> list[dict[str, Any]]:
    wanted_datasets = set(args.datasets) if args.datasets else None
    wanted_folds = set(args.folds) if args.folds else None
    tasks: list[dict[str, Any]] = []
    for status_path in sorted((run_root / "runs").glob("*/fold_*/train_inference_status.json")):
        with status_path.open() as handle:
            status = json.load(handle)
        dataset = str(status.get("dataset", status_path.parent.parent.name))
        fold = int(status.get("fold", int(status_path.parent.name.removeprefix("fold_"))))
        if wanted_datasets is not None and dataset not in wanted_datasets:
            continue
        if wanted_folds is not None and fold not in wanted_folds:
            continue
        training_status = status.get("training", {}).get("status")
        inference_status = status.get("inference", {}).get("status")
        run_dir = status_path.parent
        checkpoint = run_dir / "model" / "ckpt.pth"
        if training_status not in {"completed", "already_completed"}:
            continue
        if inference_status != "failed" or not checkpoint.exists():
            continue
        tasks.append({
            "dataset": dataset,
            "fold": fold,
            "run_dir": str(run_dir),
            "checkpoint_path": str(checkpoint),
            "status_path": str(status_path),
            "status": "pending",
            "gpu_id": "",
            "returncode": "",
            "log_path": str(state_dir / "task_logs" / f"{dataset}_fold_{fold}.log"),
            "evaluation_root": str(evaluation_root),
        })
    tasks.sort(key=lambda row: (row["dataset"], row["fold"]))
    return tasks


def main() -> int:
    args = parse_args()
    if not args.gpu_ids:
        raise ValueError("At least one GPU ID is required")
    if args.max_parallel < 1 or args.max_parallel > len(args.gpu_ids):
        raise ValueError("max-parallel must be between 1 and the number of GPU IDs")
    run_root = args.run_root.resolve()
    evaluation_root = (args.evaluation_root or run_root / "evaluation").resolve()
    state_dir = run_root / "inference_only_orchestrator"
    tasks = discover_tasks(args, run_root, evaluation_root, state_dir)
    if not tasks:
        raise ValueError("No tasks have completed training, have a checkpoint, and have failed inference")

    resource_config = {
        "run_root": str(run_root),
        "evaluation_root": str(evaluation_root),
        "selected_tasks": [{"dataset": row["dataset"], "fold": row["fold"]} for row in tasks],
        "evaluator": args.evaluator,
        "gpu_ids": args.gpu_ids,
        "max_parallel": args.max_parallel,
        "cpus_per_allocation": args.cpus_per_allocation,
        "memory_gb": args.memory_gb,
        "training_scheduled": False,
    }
    write_json(state_dir / "inference_only_manifest.json", resource_config)
    orchestrator_log = state_dir / "orchestrator.log"
    state_path = state_dir / "state.json"
    status_path = state_dir / "task_status.csv"
    active: dict[tuple[str, int], tuple[subprocess.Popen[str], Any]] = {}
    interrupted = False

    def persist() -> None:
        grouped = {
            key: [row for row in tasks if row["status"] == key]
            for key in ("pending", "running", "completed", "failed")
        }
        write_json(state_path, grouped)
        write_csv(status_path, tasks)

    def handle_signal(signum: int, _frame: Any) -> None:
        nonlocal interrupted
        interrupted = True
        log_line(orchestrator_log, f"Received signal {signum}; terminating active inference tasks.")
        for process, handle in active.values():
            process.terminate()
            handle.close()

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)
    worker_script = Path(__file__).with_name("run_sclambda_inference_only.py")
    threads_per_task = max(1, args.cpus_per_allocation // args.max_parallel)

    while True:
        for key, (process, handle) in list(active.items()):
            returncode = process.poll()
            if returncode is None:
                continue
            handle.close()
            task = next(row for row in tasks if (row["dataset"], row["fold"]) == key)
            task["returncode"] = returncode
            task["status"] = "completed" if returncode == 0 else "failed"
            log_line(orchestrator_log, f"Finished {task['dataset']}:fold{task['fold']} rc={returncode}")
            del active[key]

        running_gpu_ids = {int(row["gpu_id"]) for row in tasks if row["status"] == "running"}
        free_gpus = [gpu for gpu in args.gpu_ids if gpu not in running_gpu_ids]
        pending = [row for row in tasks if row["status"] == "pending"]
        while not interrupted and pending and free_gpus and len(active) < args.max_parallel:
            task = pending.pop(0)
            gpu_id = free_gpus.pop(0)
            task["status"], task["gpu_id"] = "running", gpu_id
            log_path = Path(task["log_path"])
            log_path.parent.mkdir(parents=True, exist_ok=True)
            command = [
                args.python_bin,
                str(worker_script),
                "--run-root", str(run_root),
                "--dataset", task["dataset"],
                "--fold", str(task["fold"]),
                "--evaluation-root", str(evaluation_root),
                "--gpu-id", str(gpu_id),
                "--python-bin", args.python_bin,
                "--evaluator", args.evaluator,
                "--prediction-batch-size", str(args.prediction_batch_size),
                "--prediction-control-cells", str(args.prediction_control_cells),
                "--deg-control-cells", str(args.deg_control_cells),
                "--distribution-sample-size", str(args.distribution_sample_size),
            ]
            log_line(orchestrator_log, f"Launching inference-only task on GPU {gpu_id}: {' '.join(command)}")
            if args.dry_run:
                task["status"], task["returncode"] = "completed", 0
                continue
            handle = log_path.open("w")
            environment = os.environ.copy()
            environment.update({
                "CUDA_VISIBLE_DEVICES": str(gpu_id),
                "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                "PYTHONUNBUFFERED": "1",
                "OMP_NUM_THREADS": str(threads_per_task),
                "MKL_NUM_THREADS": str(threads_per_task),
                "OPENBLAS_NUM_THREADS": str(threads_per_task),
                "NUMEXPR_NUM_THREADS": str(threads_per_task),
            })
            process = subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT, env=environment, text=True)
            active[(task["dataset"], task["fold"])] = (process, handle)

        persist()
        if interrupted or (not active and not any(row["status"] == "pending" for row in tasks)):
            break
        if not args.dry_run:
            time.sleep(args.poll_seconds)

    persist()
    return 0 if all(row["status"] == "completed" for row in tasks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
