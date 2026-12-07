#!/usr/bin/env python3
"""Run saved TxPert fold checkpoints in parallel across local GPUs."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import signal
import subprocess
import time
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path
from typing import Any


DEFAULT_RUN_ROOT = Path("runs") / "fivefold_fixed_splits" / "replogle_txpert_fixed_splits_20260726"
DEFAULT_CONFIG_ROOT = DEFAULT_RUN_ROOT / "generated_configs"
DEFAULT_TRAINING_ROOT = DEFAULT_RUN_ROOT / "runs"
DEFAULT_OUTPUT_ROOT = DEFAULT_RUN_ROOT / "inference_predictions"
DEFAULT_DATASETS = ("replogle_k562_essential", "replogle_rpe1_essential")
DEFAULT_FOLDS = (0, 1, 2, 3, 4)
DEFAULT_MODELS = ("gat",)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run TxPert inference for saved fixed-split checkpoints."
    )
    parser.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS))
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--folds", nargs="+", type=int, default=list(DEFAULT_FOLDS))
    parser.add_argument("--gpu-ids", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--max-parallel", type=int, default=2)
    parser.add_argument("--python-bin", default="/home2/saigum/envs/gts/bin/python")
    parser.add_argument("--txpert-root", type=Path, default=Path("/scratch/saigum/TxPert"))
    parser.add_argument("--config-root", type=Path, default=DEFAULT_CONFIG_ROOT)
    parser.add_argument("--training-root", type=Path, default=DEFAULT_TRAINING_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--poll-seconds", type=float, default=15.0)
    parser.add_argument(
        "--export-h5ad",
        action="store_true",
        help="Also write prediction, ground-truth, and control H5AD files.",
    )
    parser.add_argument(
        "--limit-predict-batches",
        type=str,
        default="1.0",
        help="Fraction or count of prediction batches to run; default is all batches.",
    )
    parser.add_argument("--force-rerun-completed", action="store_true")
    parser.add_argument("--fresh-start", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def now_stamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log_line(path: Path, message: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(f"[{now_stamp()}] {message}\n")


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(payload, handle, indent=2)


def write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    rows = list(rows)
    fields = [
        "dataset",
        "model",
        "fold",
        "status",
        "config_path",
        "checkpoint_path",
        "output_dir",
        "gpu_id",
        "returncode",
        "log_path",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def task_key(task: dict[str, Any]) -> tuple[str, str, int]:
    return str(task["dataset"]), str(task["model"]), int(task["fold"])


def task_name(task: dict[str, Any]) -> str:
    return f'{task["dataset"]}:{task["model"]}:fold{task["fold"]}'


def build_tasks(args: argparse.Namespace, orchestrator_dir: Path) -> list[dict[str, Any]]:
    tasks = []
    for dataset in args.datasets:
        for model in args.models:
            for fold in args.folds:
                config_path = args.config_root / dataset / model / f"fold_{fold}.yaml"
                checkpoint_path = (
                    args.training_root / dataset / model / f"fold_{fold}" / "checkpoints" / "last.ckpt"
                )
                output_dir = args.output_root / dataset / model / f"fold_{fold}"
                if not config_path.is_file():
                    raise FileNotFoundError(f"Missing inference config: {config_path}")
                if not checkpoint_path.is_file():
                    raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")

                task = {
                    "dataset": dataset,
                    "model": model,
                    "fold": fold,
                    "status": "pending",
                    "config_path": str(config_path.resolve()),
                    "checkpoint_path": str(checkpoint_path.resolve()),
                    "output_dir": str(output_dir.resolve()),
                    "gpu_id": "",
                    "returncode": "",
                    "log_path": str(
                        (orchestrator_dir / "task_logs" / f"{dataset}_{model}_fold_{fold}.log").resolve()
                    ),
                }
                if (
                    (output_dir / "test_results.pkl").is_file()
                    and not args.force_rerun_completed
                ):
                    task["status"] = "already_completed"
                tasks.append(task)
    if not tasks:
        raise ValueError("No inference tasks were requested.")
    return sorted(tasks, key=task_key)


def snapshot(tasks: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped = {"pending": [], "active": [], "completed": [], "failed": []}
    for task in tasks:
        status = task["status"]
        if status == "running":
            grouped["active"].append(task)
        elif status in {"completed", "already_completed"}:
            grouped["completed"].append(task)
        elif status == "failed":
            grouped["failed"].append(task)
        else:
            grouped["pending"].append(task)
    return grouped


def build_command(args: argparse.Namespace, task: dict[str, Any]) -> list[str]:
    config_path = Path(task["config_path"])
    return [
        args.python_bin,
        str(args.txpert_root / "main.py"),
        "--config-path",
        str(config_path.parent),
        "--config-name",
        config_path.stem,
        "mode=predict",
        "datamodule.mode=predict",
        f'+checkpoint_path={task["checkpoint_path"]}',
        f'+save_dir={task["output_dir"]}',
        f'+limit_predict_batches={args.limit_predict_batches}',
    ]


def main() -> int:
    args = parse_args()
    if args.max_parallel < 1 or args.max_parallel > len(args.gpu_ids):
        raise ValueError("--max-parallel must be between 1 and the number of --gpu-ids")
    if float(args.limit_predict_batches) <= 0:
        raise ValueError("--limit-predict-batches must be positive")

    orchestrator_dir = args.output_root / f"orchestrator_{'_'.join(sorted(set(args.models)))}"
    if args.fresh_start and orchestrator_dir.exists():
        shutil.rmtree(orchestrator_dir)
    tasks = build_tasks(args, orchestrator_dir)
    state_path = orchestrator_dir / "state.json"
    status_path = orchestrator_dir / "task_status.csv"
    orchestrator_log = orchestrator_dir / "orchestrator.log"

    active: dict[tuple[str, str, int], tuple[subprocess.Popen[str], Any]] = {}
    interrupted = False

    def persist() -> None:
        write_json(state_path, snapshot(tasks))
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

    while True:
        for key, (process, handle) in list(active.items()):
            returncode = process.poll()
            if returncode is None:
                continue
            handle.close()
            task = next(task for task in tasks if task_key(task) == key)
            task["returncode"] = returncode
            task["status"] = "completed" if returncode == 0 else "failed"
            log_line(orchestrator_log, f"Finished {task_name(task)} rc={returncode}")
            del active[key]

        pending = [task for task in tasks if task["status"] == "pending"]
        free_gpus = [
            gpu
            for gpu in args.gpu_ids
            if gpu not in {
                int(task["gpu_id"])
                for task in tasks
                if task["status"] == "running" and task["gpu_id"] != ""
            }
        ]
        while pending and free_gpus and len(active) < args.max_parallel and not interrupted:
            task = pending.pop(0)
            gpu_id = free_gpus.pop(0)
            task["status"] = "running"
            task["gpu_id"] = gpu_id
            command = build_command(args, task)
            log_path = Path(task["log_path"])
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_line(orchestrator_log, f"Launching on GPU {gpu_id}: {' '.join(command)}")
            if args.dry_run:
                task["status"] = "completed"
                task["returncode"] = 0
                continue
            handle = log_path.open("w")
            environment = os.environ.copy()
            environment["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            environment.setdefault("WANDB_MODE", "disabled")
            if not args.export_h5ad:
                environment["TXPERT_SKIP_H5AD_EXPORT"] = "1"
            process = subprocess.Popen(
                command,
                cwd=args.txpert_root,
                stdout=handle,
                stderr=subprocess.STDOUT,
                text=True,
                env=environment,
            )
            active[task_key(task)] = process, handle

        persist()
        if interrupted or (not active and not any(task["status"] == "pending" for task in tasks)):
            break
        time.sleep(args.poll_seconds)

    persist()
    return 0 if all(task["status"] in {"completed", "already_completed"} for task in tasks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
