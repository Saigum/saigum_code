#!/usr/bin/env python3
"""Schedule scLAMBDA training with best-effort inference on fixed folds.

At most one task is assigned to each listed GPU.  A task's training and
inference run in the same GPU slot; inference failures are persisted in the
per-task status file and do not stop later training tasks.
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


DEFAULT_RUN_ROOT = Path("runs/fivefold_fixed_splits/sclambda_fixed_splits_20260907")
DATASETS = (
    "adamson",
    "norman",
    "replogle_k562_essential",
    "replogle_rpe1_essential",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-path", type=Path, default=DEFAULT_RUN_ROOT / "generated_task_manifest.json")
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS))
    parser.add_argument("--folds", nargs="+", type=int, default=list(range(5)))
    parser.add_argument("--gpu-ids", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--max-parallel", type=int, default=3)
    parser.add_argument("--python-bin", default=sys.executable)
    parser.add_argument("--inference-script", type=Path, default=Path(__file__).with_name("evaluate_sclambda_fixed_split_test.py"))
    parser.add_argument("--evaluation-root", type=Path, default=None)
    parser.add_argument("--inference-batch-size", type=int, default=256)
    parser.add_argument("--inference-timeout-minutes", type=float, default=0.0)
    parser.add_argument("--cpus-per-allocation", type=int, default=32)
    parser.add_argument("--memory-gb", type=int, default=102)
    parser.add_argument("--poll-seconds", type=float, default=15.0)
    parser.add_argument("--force-rerun-completed", action="store_true")
    parser.add_argument("--force-rerun-training", action="store_true")
    parser.add_argument("--skip-inference", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def load_manifest(path: Path) -> list[dict[str, Any]]:
    with path.open() as handle:
        payload = json.load(handle)
    if not isinstance(payload, list):
        raise ValueError(f"Expected a list manifest: {path}")
    return payload


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(payload, handle, indent=2, allow_nan=True)
        handle.write("\n")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = ["dataset", "fold", "status", "run_output_dir", "gpu_id", "returncode", "log_path"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row.get(field, "") for field in fields} for row in rows)


def stamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log_line(path: Path, message: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(f"[{stamp()}] {message}\n")


def main() -> int:
    args = parse_args()
    if args.max_parallel < 1 or args.max_parallel > len(args.gpu_ids):
        raise ValueError("max-parallel must be between 1 and the number of GPU ids")
    if args.cpus_per_allocation < args.max_parallel:
        raise ValueError("cpus-per-allocation must leave at least one CPU per parallel task")
    if args.memory_gb < 1:
        raise ValueError("memory-gb must be positive")

    manifest_path = args.manifest_path.resolve()
    run_root = manifest_path.parent
    evaluation_root = (args.evaluation_root or run_root / "evaluation").resolve()
    orchestrator_dir = run_root / "node_local_orchestrator"
    requested_datasets = set(args.datasets)
    requested_folds = set(args.folds)
    tasks: list[dict[str, Any]] = []
    for row in load_manifest(manifest_path):
        dataset, fold = str(row["dataset"]), int(row["fold"])
        if dataset not in requested_datasets or fold not in requested_folds:
            continue
        task = dict(row)
        output_dir = Path(task["run_output_dir"])
        metrics_path = evaluation_root / "runs" / dataset / f"fold_{fold}" / "sclambda_test_metrics.json"
        checkpoint_path = output_dir / "model" / "ckpt.pth"
        complete = checkpoint_path.exists() and (args.skip_inference or metrics_path.exists())
        task.update(
            status="already_completed" if complete and not args.force_rerun_completed else "pending",
            gpu_id="",
            returncode="",
            log_path=str(orchestrator_dir / "task_logs" / f"{dataset}_fold_{fold}.log"),
        )
        tasks.append(task)
    tasks.sort(key=lambda row: (str(row["dataset"]), int(row["fold"])))
    if not tasks:
        raise ValueError("No tasks matched the requested datasets/folds")

    resource_config = {
        "gpus": len(args.gpu_ids),
        "gpu_ids": args.gpu_ids,
        "max_parallel": args.max_parallel,
        "cpus_per_allocation": args.cpus_per_allocation,
        "memory_gb": args.memory_gb,
        "cpus_per_task_environment": max(1, args.cpus_per_allocation // args.max_parallel),
        "datasets": sorted(requested_datasets),
        "folds": sorted(requested_folds),
        "inference_failure_is_nonfatal_to_training": True,
    }
    write_json(orchestrator_dir / "resource_config.json", resource_config)
    orchestrator_log = orchestrator_dir / "orchestrator.log"
    state_path = orchestrator_dir / "state.json"
    status_path = orchestrator_dir / "task_status.csv"
    active: dict[tuple[str, int], tuple[subprocess.Popen[str], Any]] = {}
    interrupted = False

    def persist() -> None:
        statuses = ("pending", "running", "completed", "completed_inference_failed", "already_completed", "failed")
        grouped = {key: [row for row in tasks if row["status"] == key] for key in statuses}
        write_json(state_path, grouped)
        write_csv(status_path, tasks)

    def handle_signal(signum: int, _frame: Any) -> None:
        nonlocal interrupted
        interrupted = True
        log_line(orchestrator_log, f"Received signal {signum}; terminating active tasks.")
        for process, handle in active.values():
            process.terminate()
            handle.close()

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)
    task_script = Path(__file__).with_name("run_sclambda_train_eval_task.py")
    threads_per_task = max(1, args.cpus_per_allocation // args.max_parallel)

    while True:
        for key, (process, handle) in list(active.items()):
            returncode = process.poll()
            if returncode is None:
                continue
            handle.close()
            task = next(row for row in tasks if (str(row["dataset"]), int(row["fold"])) == key)
            task["returncode"] = returncode
            task_status_file = Path(task["run_output_dir"]) / "train_inference_status.json"
            inference_failed = False
            if task_status_file.exists():
                try:
                    with task_status_file.open() as status_handle:
                        task_status = json.load(status_handle)
                    inference_failed = task_status.get("inference", {}).get("status") == "failed"
                except (OSError, json.JSONDecodeError):
                    pass
            if returncode != 0:
                task["status"] = "failed"
            elif inference_failed:
                task["status"] = "completed_inference_failed"
            else:
                task["status"] = "completed"
            log_line(
                orchestrator_log,
                f"Finished {task['dataset']}:fold{task['fold']} rc={returncode} status={task['status']}",
            )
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
                str(task_script),
                "--dataset", str(task["dataset"]),
                "--fold", str(task["fold"]),
                "--data-path", str(task["data_path"]),
                "--split-path", str(task["split_path"]),
                "--gene-embeddings", str(task["gene_embeddings"]),
                "--output-dir", str(task["run_output_dir"]),
                "--sclambda-root", str(run_root),
                "--evaluation-root", str(evaluation_root),
                "--python-bin", args.python_bin,
                "--inference-script", str(args.inference_script),
                "--inference-batch-size", str(args.inference_batch_size),
                "--inference-timeout-minutes", str(args.inference_timeout_minutes),
            ]
            if args.skip_inference:
                command.append("--skip-inference")
            if args.force_rerun_training:
                command.append("--force-rerun-training")
            log_line(orchestrator_log, f"Launching on GPU {gpu_id}: {' '.join(command)}")
            if args.dry_run:
                task["status"], task["returncode"] = "completed", 0
                continue
            handle = log_path.open("w")
            environment = os.environ.copy()
            environment.update(
                {
                    "CUDA_VISIBLE_DEVICES": str(gpu_id),
                    "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                    "PYTHONUNBUFFERED": "1",
                    "OMP_NUM_THREADS": str(threads_per_task),
                    "MKL_NUM_THREADS": str(threads_per_task),
                    "OPENBLAS_NUM_THREADS": str(threads_per_task),
                    "NUMEXPR_NUM_THREADS": str(threads_per_task),
                }
            )
            process = subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT, env=environment, text=True)
            active[(str(task["dataset"]), int(task["fold"]))] = (process, handle)

        persist()
        if interrupted or (not active and not any(row["status"] == "pending" for row in tasks)):
            break
        if not args.dry_run:
            time.sleep(args.poll_seconds)

    persist()
    # Keep the overall job visibly unsuccessful when inference/training needs
    # attention, while still allowing every pending task to run to completion.
    return 0 if all(row["status"] in {"completed", "already_completed"} for row in tasks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
