#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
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
        description=(
            "Run TxPert fixed-split configs with a node-local orchestrator that keeps at most "
            "one job per GPU active."
        )
    )
    parser.add_argument(
        "--manifest-path",
        type=Path,
        default=Path("runs")
        / "fivefold_fixed_splits"
        / DEFAULT_RUN_NAME
        / "generated_task_manifest.json",
        help="Path to the generated TxPert task manifest.",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=list(DEFAULT_DATASETS),
        choices=list(DEFAULT_DATASETS),
        help="Datasets to launch.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=[DEFAULT_MODEL],
        choices=[DEFAULT_MODEL],
        help="Model variants to launch. TxPert currently uses the GAT training config here.",
    )
    parser.add_argument(
        "--folds",
        nargs="+",
        type=int,
        default=list(DEFAULT_FOLDS),
        help="Folds to launch.",
    )
    parser.add_argument(
        "--gpu-ids",
        nargs="+",
        type=int,
        default=list(DEFAULT_GPU_IDS),
        help="GPU ids to schedule onto. Default launches two jobs in parallel on GPUs 0 and 1.",
    )
    parser.add_argument(
        "--max-parallel",
        type=int,
        default=2,
        help="Maximum number of simultaneous launches. Default is 2.",
    )
    parser.add_argument(
        "--python-bin",
        default="/home2/saigum/envs/gts/bin/python",
        help="Python interpreter used to launch the TxPert training script.",
    )
    parser.add_argument(
        "--txpert-inner-root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "TxPert",
        help="Root of the actual TxPert training checkout containing main.py.",
    )
    parser.add_argument(
        "--poll-seconds",
        type=float,
        default=DEFAULT_POLL_SECONDS,
        help="Polling interval while waiting for child processes.",
    )
    parser.add_argument(
        "--allow-wandb",
        action="store_true",
        help="Do not disable Weights & Biases for launched runs.",
    )
    parser.add_argument(
        "--force-rerun-completed",
        action="store_true",
        help="Relaunch tasks even if their metrics file already exists.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print scheduling decisions without launching child processes.",
    )
    parser.add_argument(
        "--skip-evaluation",
        action="store_true",
        help="Do not predict/score the held-out test conditions after training.",
    )
    parser.add_argument(
        "--force-rerun-evaluation",
        action="store_true",
        help="Re-run test prediction and scoring even if metrics already exist.",
    )
    parser.add_argument(
        "--evaluation-root",
        type=Path,
        default=None,
        help="Held-out metric output root; defaults to MANIFEST_DIR/evaluation.",
    )
    return parser.parse_args()


def now_stamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log_line(log_path: Path, message: str) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a") as handle:
        handle.write(f"[{now_stamp()}] {message}\n")


def load_manifest(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Manifest not found: {path}")
    with path.open() as handle:
        payload = json.load(handle)
    if not isinstance(payload, list):
        raise ValueError(f"Expected a list in manifest: {path}")
    return payload


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(payload, handle, indent=2)


def write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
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
    tasks.sort(key=lambda task: task_key(task))
    if not tasks:
        raise ValueError("No tasks matched the requested datasets/models/folds.")
    return tasks


def snapshot_state(tasks: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped = {"pending": [], "active": [], "completed": [], "failed": []}
    for task in tasks:
        status = task["status"]
        if status in {"pending"}:
            grouped["pending"].append(task)
        elif status in {"running"}:
            grouped["active"].append(task)
        elif status in {"completed", "already_completed"}:
            grouped["completed"].append(task)
        elif status in {"failed"}:
            grouped["failed"].append(task)
    return grouped


def main() -> int:
    args = parse_args()
    if args.max_parallel < 1:
        raise ValueError("--max-parallel must be at least 1")
    if len(args.gpu_ids) < 1:
        raise ValueError("--gpu-ids must contain at least one GPU id")
    if args.max_parallel > len(args.gpu_ids):
        raise ValueError("--max-parallel cannot exceed the number of gpu ids")

    txpert_root = Path(__file__).resolve().parents[1]
    manifest_path = args.manifest_path.resolve()
    orchestrator_suffix = "_".join(sorted(set(args.models)))
    orchestrator_dir = manifest_path.parent / f"node_local_orchestrator_{orchestrator_suffix}"
    orchestrator_log = orchestrator_dir / "orchestrator.log"
    state_path = orchestrator_dir / "state.json"
    task_status_path = orchestrator_dir / "task_status.csv"

    manifest_rows = load_manifest(manifest_path)
    tasks = build_tasks(
        manifest_rows=manifest_rows,
        datasets=set(args.datasets),
        models=set(args.models),
        folds=set(args.folds),
        orchestrator_dir=orchestrator_dir,
        force_rerun_completed=args.force_rerun_completed,
    )

    pending_count = sum(task["status"] == "pending" for task in tasks)
    log_line(
        orchestrator_log,
        f"Starting node-local orchestrator with {pending_count} pending tasks; "
        f"gpu_ids={args.gpu_ids}, max_parallel={args.max_parallel}",
    )
    write_json(state_path, snapshot_state(tasks))
    write_csv(task_status_path, tasks)

    active: dict[int, dict[str, Any]] = {}
    shutdown_requested = {"value": False}

    def handle_signal(signum: int, _frame: Any) -> None:
        shutdown_requested["value"] = True
        log_line(orchestrator_log, f"Received signal {signum}; waiting for active jobs to exit.")

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    available_gpus = list(args.gpu_ids)
    txpert_inner_root = args.txpert_inner_root.resolve()
    main_py = txpert_inner_root / "main.py"
    if not main_py.exists():
        raise FileNotFoundError(f"TxPert main.py not found: {main_py}")

    def launch_task(task: dict[str, Any], gpu_id: int) -> None:
        task["gpu_id"] = gpu_id
        task["status"] = "running"
        task["returncode"] = ""
        run_output_dir = Path(task["run_output_dir"])
        run_output_dir.mkdir(parents=True, exist_ok=True)
        log_path = Path(task["log_path"])
        log_path.parent.mkdir(parents=True, exist_ok=True)
        config_path = Path(task["config_path"])
        cmd = [
            args.python_bin,
            str(main_py),
            "--config-path",
            str(config_path.parent),
            "--config-name",
            config_path.stem,
            # Keep Hydra's run directory with the fold outputs, not the checkout.
            f"hydra.run.dir='{run_output_dir / 'hydra_run'}'",
        ]
        log_line(orchestrator_log, f"Started {format_task(task)} on GPU {gpu_id}")
        if args.dry_run:
            log_line(orchestrator_log, f"Dry run command: CUDA_VISIBLE_DEVICES={gpu_id} {' '.join(cmd)}")
            task["status"] = "completed"
            task["returncode"] = 0
            return
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        if not args.allow_wandb:
            env["WANDB_MODE"] = "disabled"
            env["WANDB_DISABLED"] = "true"
        handle = log_path.open("a")
        handle.write(f"[{now_stamp()}] Launching on GPU {gpu_id}: {' '.join(cmd)}\n")
        handle.flush()
        proc = subprocess.Popen(
            cmd,
            cwd=txpert_inner_root,
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
        )
        active[gpu_id] = {"task": task, "proc": proc, "handle": handle}

    def finalize_task(gpu_id: int, returncode: int) -> None:
        active_item = active.pop(gpu_id)
        task = active_item["task"]
        handle = active_item["handle"]
        handle.write(f"[{now_stamp()}] Process exited with return code {returncode}\n")
        handle.close()
        task["returncode"] = returncode
        if returncode == 0:
            task["status"] = "completed"
            log_line(orchestrator_log, f"Completed {format_task(task)} on GPU {gpu_id}")
        else:
            task["status"] = "failed"
            log_line(orchestrator_log, f"Failed {format_task(task)} on GPU {gpu_id} with returncode={returncode}")

    while True:
        if not shutdown_requested["value"]:
            for gpu_id in available_gpus:
                if gpu_id in active:
                    continue
                if len(active) >= args.max_parallel:
                    break
                next_task = next((task for task in tasks if task["status"] == "pending"), None)
                if next_task is None:
                    break
                launch_task(next_task, gpu_id)
                write_json(state_path, snapshot_state(tasks))
                write_csv(task_status_path, tasks)

        completed_gpu_ids: list[int] = []
        for gpu_id, active_item in list(active.items()):
            returncode = active_item["proc"].poll()
            if returncode is not None:
                completed_gpu_ids.append(gpu_id)
                finalize_task(gpu_id, returncode)

        if completed_gpu_ids:
            write_json(state_path, snapshot_state(tasks))
            write_csv(task_status_path, tasks)

        no_pending = not any(task["status"] == "pending" for task in tasks)
        if no_pending and not active:
            break
        if args.dry_run:
            continue
        if shutdown_requested["value"] and not active:
            break
        time.sleep(args.poll_seconds)

    if shutdown_requested["value"] and active:
        for gpu_id, active_item in list(active.items()):
            active_item["proc"].terminate()
            returncode = active_item["proc"].wait()
            finalize_task(gpu_id, returncode)
        write_json(state_path, snapshot_state(tasks))
        write_csv(task_status_path, tasks)

    done_message = "All tasks have either completed, already existed, or failed."
    if shutdown_requested["value"]:
        done_message = "Shutdown complete; all active tasks have exited."
    log_line(orchestrator_log, done_message)
    write_json(state_path, snapshot_state(tasks))
    write_csv(task_status_path, tasks)
    training_ok = all(task["status"] in {"completed", "already_completed"} for task in tasks)
    if shutdown_requested["value"] or args.dry_run or args.skip_evaluation:
        return 0 if training_ok and not shutdown_requested["value"] else 1

    manifest_by_key = {task_key(row): row for row in manifest_rows}
    evaluation_root = (args.evaluation_root or manifest_path.parent / "evaluation").resolve()
    evaluate_script = Path(__file__).with_name("evaluate_txpert_fixed_split_fold.py")
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu_ids[0])
    if not args.allow_wandb:
        env["WANDB_MODE"] = "disabled"
        env["WANDB_DISABLED"] = "true"
    evaluation_ok = True
    fold_rows: list[dict[str, Any]] = []
    for task in tasks:
        if task["status"] not in {"completed", "already_completed"}:
            continue
        row = manifest_by_key[task_key(task)]
        output_dir = evaluation_root / "runs" / task["dataset"] / task["model"] / f"fold_{task['fold']}"
        metrics_path = output_dir / "txpert_test_metrics.json"
        if not metrics_path.exists() or args.force_rerun_evaluation:
            cmd = [
                args.python_bin,
                str(evaluate_script),
                "--config-path", str(row["generated_config_path"]),
                "--run-output-dir", str(row["run_output_dir"]),
                "--split-json", str(row["source_split_json_path"]),
                "--h5ad", str(row["source_h5ad_path"]),
                "--output-dir", str(output_dir),
                "--python-bin", args.python_bin,
                "--txpert-inner-root", str(txpert_inner_root),
                "--fold", str(task["fold"]),
            ]
            log_path = Path(task["log_path"]).with_name(Path(task["log_path"]).stem + "_evaluation.log")
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_line(orchestrator_log, f"Evaluating {format_task(task)} on GPU {args.gpu_ids[0]}: {' '.join(cmd)}")
            with log_path.open("w") as handle:
                returncode = subprocess.run(cmd, env=env, stdout=handle, stderr=subprocess.STDOUT).returncode
            log_line(orchestrator_log, f"Evaluated {format_task(task)} rc={returncode}")
            if returncode != 0 or not metrics_path.exists():
                evaluation_ok = False
                continue
        with metrics_path.open() as handle:
            metrics = json.load(handle)
        fold_rows.append(
            {
                "dataset": task["dataset"],
                "model": "txpert",
                "fold": task["fold"],
                "metrics_path": str(metrics_path),
                **{key: value for key, value in metrics.items() if key.startswith("test/") and not isinstance(value, list)},
            }
        )

    write_json(evaluation_root / "fold_metrics.json", fold_rows)
    summaries = []
    for dataset in sorted({row["dataset"] for row in fold_rows}):
        group = [row for row in fold_rows if row["dataset"] == dataset]
        summary: dict[str, Any] = {"dataset": dataset, "model": "txpert", "num_completed_folds": len(group)}
        for key in [key for key in group[0] if key.startswith("test/")]:
            values = [float(row[key]) for row in group if row.get(key) is not None]
            if values:
                summary[f"{key}_mean"] = sum(values) / len(values)
                summary[f"{key}_std"] = (sum((v - summary[f"{key}_mean"]) ** 2 for v in values) / len(values)) ** 0.5
        summaries.append(summary)
    write_json(evaluation_root / "summary_metrics.json", summaries)
    log_line(orchestrator_log, f"Wrote {len(fold_rows)} fold metric rows to {evaluation_root}")
    return 0 if training_ok and evaluation_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
