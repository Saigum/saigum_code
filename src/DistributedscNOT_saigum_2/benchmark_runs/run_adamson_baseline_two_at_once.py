from __future__ import annotations

import argparse
import csv
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmark_runs.otgenepert_benchmark_common import DATASET_SPECS, prepare_config, read_json, write_json


DEFAULT_PYTHON = Path("/home2/saigum/envs/gts/bin/python")
SOURCE_SPLIT_ROOT = REPO_ROOT / "benchmark_runs" / "retrieval_otgenepert_task_benchmark" / "splits" / "adamson"
BASE_RERUN_ROOT = REPO_ROOT / "benchmark_runs" / "fivefold_reruns"


@dataclass
class Task:
    fold: int
    config_path: Path
    run_output_dir: Path

    @property
    def key(self) -> str:
        return f"adamson:baseline:fold{self.fold}"

    @property
    def metrics_path(self) -> Path:
        return self.run_output_dir / "ot_gene_pert_metrics.json"


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def append_log(path: Path, message: str) -> None:
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(path, "a") as handle:
        handle.write(f"[{timestamp}] {message}\n")


def write_status_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if fieldnames:
            writer.writeheader()
            writer.writerows(rows)


def write_json_file(path: Path, payload: Any) -> None:
    with open(path, "w") as handle:
        json.dump(payload, handle, indent=2)


def status_row(task: Task, status: str, **extra: Any) -> dict[str, Any]:
    row = {
        "dataset": "adamson",
        "model": "baseline",
        "fold": task.fold,
        "status": status,
        "config_path": str(task.config_path),
        "run_output_dir": str(task.run_output_dir),
        "metrics_path": str(task.metrics_path),
    }
    row.update(extra)
    return row


def prepare_fresh_root(run_name: str) -> tuple[Path, list[Task]]:
    rerun_root = BASE_RERUN_ROOT / run_name
    spec = DATASET_SPECS["adamson"]
    template_path = REPO_ROOT / spec.baseline_config
    tasks: list[Task] = []
    for fold_idx in range(5):
        source_split = SOURCE_SPLIT_ROOT / f"fold_{fold_idx}.json"
        if not source_split.exists():
            raise FileNotFoundError(f"Missing split file: {source_split}")
        split_payload = read_json(source_split)
        split_path = rerun_root / "splits" / "adamson" / f"fold_{fold_idx}.json"
        write_json(split_path, split_payload)
        config_path = rerun_root / "generated_configs" / "adamson" / "baseline" / f"fold_{fold_idx}.yaml"
        run_output_dir = rerun_root / "runs" / "adamson" / "baseline" / f"fold_{fold_idx}"
        prepare_config(
            template_path=template_path,
            output_path=config_path,
            split_json_path=split_path,
            output_dir=run_output_dir,
            run_name=f"adamson_baseline_fold_{fold_idx}",
            filter_single_gene_only=spec.filter_single_gene_only,
        )
        tasks.append(Task(fold=fold_idx, config_path=config_path, run_output_dir=run_output_dir))
    return rerun_root, tasks


def task_env(gpu_id: int) -> dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["WANDB_MODE"] = "disabled"
    env["WANDB_DISABLED"] = "true"
    return env


def terminate_process_group(process: subprocess.Popen[str]) -> None:
    try:
        os.killpg(os.getpgid(process.pid), signal.SIGTERM)
    except ProcessLookupError:
        return
    time.sleep(3)
    if process.poll() is None:
        try:
            os.killpg(os.getpgid(process.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Adamson baseline five folds locally with exactly two concurrent jobs.")
    parser.add_argument("--run-name", required=True, help="Fresh rerun folder name under benchmark_runs/fivefold_reruns/")
    parser.add_argument("--python-exe", default=str(DEFAULT_PYTHON))
    parser.add_argument("--gpu-ids", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--max-concurrent", type=int, default=2)
    parser.add_argument("--per-task-timeout-hours", type=float, default=5.0)
    parser.add_argument("--poll-seconds", type=int, default=30)
    args = parser.parse_args()

    if len(args.gpu_ids) < 2:
        raise ValueError("Pass at least two GPU ids.")
    if args.max_concurrent != 2:
        raise ValueError("This orchestrator is fixed to two concurrent Adamson baseline tasks.")

    python_exe = Path(args.python_exe)
    rerun_root, tasks = prepare_fresh_root(args.run_name)
    state_dir = rerun_root / "node_local_orchestrator"
    log_dir = state_dir / "task_logs"
    ensure_dir(log_dir)
    orchestrator_log = state_dir / "orchestrator.log"
    state_json = state_dir / "state.json"
    status_csv = state_dir / "task_status.csv"

    pending = [task for task in tasks if not task.metrics_path.exists()]
    completed_rows = [status_row(task, "already_completed") for task in tasks if task.metrics_path.exists()]
    failed_rows: list[dict[str, Any]] = []
    active: list[dict[str, Any]] = []

    append_log(orchestrator_log, f"Starting Adamson baseline rerun with {len(pending)} pending folds; gpu_ids={args.gpu_ids[:2]}")

    def persist_state() -> None:
        payload = {
            "pending": [task.key for task in pending],
            "active": active,
            "completed": completed_rows,
            "failed": failed_rows,
        }
        write_json_file(state_json, payload)
        write_status_csv(
            status_csv,
            completed_rows + failed_rows + [
                status_row(
                    Task(
                        fold=int(item["fold"]),
                        config_path=Path(item["config_path"]),
                        run_output_dir=Path(item["run_output_dir"]),
                    ),
                    "running",
                    gpu_id=item["gpu_id"],
                    pid=item["pid"],
                    elapsed_minutes=round((time.time() - item["start_time"]) / 60.0, 2),
                    log_path=item["log_path"],
                )
                for item in active
            ] + [status_row(task, "pending") for task in pending],
        )

    active_processes: dict[str, subprocess.Popen[str]] = {}
    while pending or active:
        # poll current processes
        for item in list(active):
            proc = active_processes[item["task_key"]]
            runtime_hours = (time.time() - item["start_time"]) / 3600.0
            if runtime_hours > args.per_task_timeout_hours and proc.poll() is None:
                append_log(orchestrator_log, f"Timeout for {item['task_key']} after {runtime_hours:.2f}h on GPU {item['gpu_id']}")
                terminate_process_group(proc)
            returncode = proc.poll()
            if returncode is None:
                continue
            active.remove(item)
            task = Task(fold=int(item["fold"]), config_path=Path(item["config_path"]), run_output_dir=Path(item["run_output_dir"]))
            if returncode == 0 and task.metrics_path.exists():
                completed_rows.append(status_row(task, "completed", gpu_id=item["gpu_id"], returncode=returncode, log_path=item["log_path"]))
                append_log(orchestrator_log, f"Completed {task.key} on GPU {item['gpu_id']}")
            else:
                failed_rows.append(status_row(task, "failed", gpu_id=item["gpu_id"], returncode=returncode, log_path=item["log_path"]))
                append_log(orchestrator_log, f"Failed {task.key} on GPU {item['gpu_id']} with returncode={returncode}")
            del active_processes[item["task_key"]]

        # schedule up to two tasks
        free_gpus = [gpu for gpu in args.gpu_ids[:2] if gpu not in {item["gpu_id"] for item in active}]
        while pending and free_gpus and len(active) < 2:
            task = pending.pop(0)
            gpu_id = free_gpus.pop(0)
            log_path = log_dir / f"adamson_baseline_fold_{task.fold}.log"
            handle = open(log_path, "w")
            cmd = [str(python_exe), "-u", "main.py", "--config_path", str(task.config_path)]
            proc = subprocess.Popen(
                cmd,
                cwd=REPO_ROOT,
                stdout=handle,
                stderr=subprocess.STDOUT,
                text=True,
                env=task_env(gpu_id),
                preexec_fn=os.setsid,
            )
            active_item = {
                "task_key": task.key,
                "fold": task.fold,
                "config_path": str(task.config_path),
                "run_output_dir": str(task.run_output_dir),
                "gpu_id": gpu_id,
                "pid": proc.pid,
                "log_path": str(log_path),
                "start_time": time.time(),
            }
            active.append(active_item)
            active_processes[task.key] = proc
            append_log(orchestrator_log, f"Started {task.key} on GPU {gpu_id}")

        persist_state()
        if pending or active:
            time.sleep(args.poll_seconds)

    append_log(orchestrator_log, "All Adamson baseline folds have either completed or failed.")
    persist_state()
    if failed_rows:
        sys.exit(1)


if __name__ == "__main__":
    main()
