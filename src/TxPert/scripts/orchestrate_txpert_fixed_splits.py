#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path
from typing import Any


DEFAULT_RUN_NAME = "adamson_norman_dixit_rerun_20260630"
DEFAULT_DATASETS = ("adamson", "norman", "dixit")
DEFAULT_MODEL = "gat"
DEFAULT_FOLDS = (0, 1, 2, 3, 4)
DEFAULT_GPU_IDS = (0, 1)
DEFAULT_POLL_SECONDS = 15.0
CHECKPOINT_RELATIVE_PATH = Path("checkpoints") / "last.ckpt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run TxPert fixed-split configs with a node-local orchestrator that keeps at most one job per GPU active."
    )
    parser.add_argument(
        "--manifest-path",
        type=Path,
        default=Path("runs") / "fivefold_fixed_splits" / DEFAULT_RUN_NAME / "generated_task_manifest.json",
    )
    parser.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS))
    parser.add_argument("--models", nargs="+", default=[DEFAULT_MODEL], choices=[DEFAULT_MODEL])
    parser.add_argument("--folds", nargs="+", type=int, default=list(DEFAULT_FOLDS))
    parser.add_argument("--gpu-ids", nargs="+", type=int, default=list(DEFAULT_GPU_IDS))
    parser.add_argument("--max-parallel", type=int, default=2)
    parser.add_argument("--python-bin", default="/home2/saigum/envs/gts/bin/python")
    parser.add_argument("--txpert-root", type=Path, default=Path("/scratch/saigum/TxPert"))
    parser.add_argument("--poll-seconds", type=float, default=DEFAULT_POLL_SECONDS)
    parser.add_argument("--allow-wandb", action="store_true")
    parser.add_argument("--force-rerun-completed", action="store_true")
    parser.add_argument(
        "--fresh-start",
        action="store_true",
        help="Delete existing orchestrator state/logs before launching tasks.",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def now_stamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log_line(log_path: Path, message: str) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a") as handle:
        handle.write(f"[{now_stamp()}] {message}\n")


def load_manifest(path: Path) -> list[dict[str, Any]]:
    with path.open() as handle:
        payload = json.load(handle)
    if not isinstance(payload, list):
        raise ValueError(f"Expected list manifest: {path}")
    return payload


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(payload, handle, indent=2)


def write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    rows = list(rows)
    fieldnames = [
        "dataset",
        "model",
        "fold",
        "status",
        "config_path",
        "run_output_dir",
        "metrics_path",
        "gpu_id",
        "returncode",
        "log_path",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in fieldnames})


def task_key(task: dict[str, Any]) -> tuple[str, str, int]:
    return (str(task["dataset"]), str(task["model"]), int(task["fold"]))


def format_task(task: dict[str, Any]) -> str:
    return f'{task["dataset"]}:{task["model"]}:fold{task["fold"]}'


def build_tasks(
    manifest_rows: list[dict[str, Any]],
    datasets: set[str],
    models: set[str],
    folds: set[int],
    orchestrator_dir: Path,
    force_rerun_completed: bool,
) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    for row in manifest_rows:
        dataset = str(row["dataset"])
        model = str(row["model"])
        fold = int(row["fold"])
        if dataset not in datasets or model not in models or fold not in folds:
            continue
        config_path = Path(row["generated_config_path"])
        run_output_dir = Path(row["run_output_dir"])
        checkpoint_path = run_output_dir / CHECKPOINT_RELATIVE_PATH
        task = {
            "dataset": dataset,
            "model": model,
            "fold": fold,
            "status": "pending",
            "config_path": str(config_path),
            "run_output_dir": str(run_output_dir),
            "metrics_path": str(checkpoint_path),
            "gpu_id": "",
            "returncode": "",
            "log_path": str(orchestrator_dir / "task_logs" / f"{dataset}_{model}_fold_{fold}.log"),
        }
        if checkpoint_path.exists() and not force_rerun_completed:
            task["status"] = "already_completed"
        tasks.append(task)
    tasks.sort(key=task_key)
    if not tasks:
        raise ValueError("No tasks matched the requested datasets/models/folds.")
    return tasks


def snapshot_state(tasks: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped = {"pending": [], "active": [], "completed": [], "failed": []}
    for task in tasks:
        status = task["status"]
        if status == "pending":
            grouped["pending"].append(task)
        elif status == "running":
            grouped["active"].append(task)
        elif status in {"completed", "already_completed"}:
            grouped["completed"].append(task)
        elif status == "failed":
            grouped["failed"].append(task)
    return grouped


def launch_command(args: argparse.Namespace, task: dict[str, Any], gpu_id: int) -> list[str]:
    config_path = Path(task["config_path"])
    return [
        args.python_bin,
        str(args.txpert_root / "main.py"),
        "--config-path",
        str(config_path.parent),
        "--config-name",
        config_path.stem,
    ]


def task_env(args: argparse.Namespace, gpu_id: int) -> dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    if not args.allow_wandb:
        env["WANDB_MODE"] = "disabled"
    return env


def main() -> int:
    args = parse_args()
    if args.max_parallel < 1:
        raise ValueError("--max-parallel must be at least 1")
    if args.max_parallel > len(args.gpu_ids):
        raise ValueError("--max-parallel cannot exceed number of gpu ids")

    manifest_path = args.manifest_path.resolve()
    orchestrator_dir = manifest_path.parent / f"node_local_orchestrator_{'_'.join(sorted(set(args.models)))}"
    orchestrator_log = orchestrator_dir / "orchestrator.log"
    state_path = orchestrator_dir / "state.json"
    task_status_path = orchestrator_dir / "task_status.csv"

    if args.fresh_start and orchestrator_dir.exists():
        shutil.rmtree(orchestrator_dir)

    tasks = build_tasks(
        load_manifest(manifest_path),
        set(args.datasets),
        set(args.models),
        set(args.folds),
        orchestrator_dir,
        args.force_rerun_completed,
    )

    active: dict[tuple[str, str, int], tuple[subprocess.Popen[str], Any]] = {}
    interrupted = False

    def persist() -> None:
        write_json(state_path, snapshot_state(tasks))
        write_csv(task_status_path, tasks)

    def handle_signal(signum: int, _frame: Any) -> None:
        nonlocal interrupted
        interrupted = True
        log_line(orchestrator_log, f"Received signal {signum}, terminating active tasks.")
        for proc, handle in active.values():
            try:
                proc.terminate()
            finally:
                handle.close()

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    while True:
        for key, (proc, handle) in list(active.items()):
            returncode = proc.poll()
            if returncode is None:
                continue
            handle.close()
            task = next(task for task in tasks if task_key(task) == key)
            task["returncode"] = returncode
            task["status"] = "completed" if returncode == 0 else "failed"
            log_line(orchestrator_log, f"Finished {format_task(task)} rc={returncode}")
            del active[key]

        pending = [task for task in tasks if task["status"] == "pending"]
        if not interrupted:
            used_gpus = {int(task["gpu_id"]) for task in tasks if task["status"] == "running" and str(task["gpu_id"]) != ""}
            free_gpus = [gpu for gpu in args.gpu_ids if gpu not in used_gpus]
            while pending and free_gpus and len(active) < args.max_parallel:
                task = pending.pop(0)
                gpu_id = free_gpus.pop(0)
                task["status"] = "running"
                task["gpu_id"] = gpu_id
                log_path = Path(task["log_path"])
                log_path.parent.mkdir(parents=True, exist_ok=True)
                cmd = launch_command(args, task, gpu_id)
                log_line(orchestrator_log, f"Launching on GPU {gpu_id}: {' '.join(cmd)}")
                if args.dry_run:
                    task["status"] = "completed"
                    task["returncode"] = 0
                    continue
                handle = log_path.open("w")
                proc = subprocess.Popen(
                    cmd,
                    cwd=args.txpert_root,
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    text=True,
                    env=task_env(args, gpu_id),
                )
                active[task_key(task)] = (proc, handle)

        persist()
        if interrupted or (not active and not any(task["status"] == "pending" for task in tasks)):
            break
        time.sleep(args.poll_seconds)

    persist()
    return 0 if all(task["status"] in {"completed", "already_completed"} for task in tasks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
