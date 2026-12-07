#!/usr/bin/env python3
"""Orchestrate retrieval-model train -> inference -> metrics tasks on one node."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


DATASETS = (
    "adamson",
    "dixit",
    "norman",
    "replogle_k562_essential",
    "replogle_rpe1_essential",
)
MODELS = ("txpert_retrieval", "sclambda_retrieval")
TWO_GPU_DATASETS = {"adamson", "dixit"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--folds", nargs="+", type=int, default=list(range(5)))
    parser.add_argument("--gpu-ids", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--max-parallel", type=int, default=2)
    parser.add_argument("--python-bin", default="/home2/saigum/envs/gts/bin/python")
    parser.add_argument("--distributed-root", type=Path, default=Path("/scratch/saigum/DistributedscNOT"))
    parser.add_argument("--txpert-root", type=Path, default=Path("/scratch/saigum/TxPert"))
    parser.add_argument("--sclambda-root", type=Path, default=Path("/scratch/saigum/scLAMBDA"))
    parser.add_argument("--split-root", type=Path, default=Path("/scratch/saigum/scLAMBDA/runs/fivefold_fixed_splits/sclambda_fixed_splits_20260801/splits"))
    parser.add_argument("--data-root", type=Path, default=Path("/scratch/saigum/DistributedscNOT/datasets"))
    parser.add_argument("--gene-embeddings", type=Path, default=Path("/scratch/saigum/DistributedscNOT/hig2vec_human_1000dim.pth"))
    parser.add_argument("--txpert-run-root", type=Path, default=Path("/scratch/saigum/TxPert/runs/retrieval_train_inference_metrics_20260804"))
    parser.add_argument("--sclambda-run-root", type=Path, default=Path("/scratch/saigum/scLAMBDA/runs/retrieval_train_inference_metrics_20260804"))
    parser.add_argument("--txpert-cache-root", type=Path, default=Path("/scratch/saigum/TxPert/cache/retrieval_train_inference_metrics_20260804"))
    parser.add_argument("--evaluation-root", type=Path, default=Path("/scratch/saigum/metrics/retrieval_train_inference_metrics_20260804"))
    parser.add_argument("--metrics-root", type=Path, default=Path("/scratch/saigum/metrics/retrieval_train_inference_metrics_20260804"))
    parser.add_argument("--retrieval-top-k", type=int, default=5)
    parser.add_argument("--retrieval-temperature", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--row-chunk-size", type=int, default=256)
    parser.add_argument("--deg-control-cells", type=int, default=1024)
    parser.add_argument("--poll-seconds", type=float, default=15.0)
    parser.add_argument("--skip-prepare", action="store_true", help="Use existing manifests/configs.")
    parser.add_argument("--force-rerun", action="store_true", help="Run tasks even when stage markers already show completion.")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def stamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")


def run_prepare(args: argparse.Namespace) -> None:
    if args.skip_prepare or args.dry_run:
        return
    sclambda_setup = [
        args.python_bin,
        str(args.sclambda_root / "scripts" / "setup_sclambda_fixed_splits.py"),
        "--datasets", *args.datasets,
        "--folds", *(str(fold) for fold in args.folds),
        "--data-root", str(args.data_root),
        "--split-root", str(args.split_root),
        "--gene-embeddings", str(args.gene_embeddings),
        "--run-root", str(args.sclambda_run_root),
    ]
    txpert_setup = [
        args.python_bin,
        str(args.txpert_root / "scripts" / "setup_txpert_fixed_splits.py"),
        "--datasets", *args.datasets,
        "--folds", *(str(fold) for fold in args.folds),
        "--split-root", str(args.split_root),
        "--run-root", str(args.txpert_run_root),
        "--cache-root", str(args.txpert_cache_root),
        "--retrieval",
        "--retrieval-top-k", str(args.retrieval_top_k),
        "--retrieval-temperature", str(args.retrieval_temperature),
    ]
    env = os.environ.copy()
    env["WANDB_MODE"] = "disabled"
    for command, cwd in ((sclambda_setup, args.sclambda_root), (txpert_setup, args.txpert_root)):
        print(f"[{stamp()}] preparing: {' '.join(command)}", flush=True)
        subprocess.run(command, cwd=cwd, env=env, check=True)


def task_marker(args: argparse.Namespace, model: str, dataset: str, fold: int) -> Path:
    return args.metrics_root / model / dataset / f"fold_{fold}" / "stage_status.json"


def build_tasks(args: argparse.Namespace, orchestrator_dir: Path) -> list[dict]:
    tasks = []
    for dataset in args.datasets:
        for model in args.models:
            for fold in args.folds:
                if fold < 0 or fold > 4:
                    raise ValueError("folds must be between 0 and 4")
                marker = task_marker(args, model, dataset, fold)
                status = "pending"
                if marker.exists() and not args.force_rerun:
                    try:
                        payload = json.loads(marker.read_text())
                        stages = [value.get("status") for key, value in payload.items() if isinstance(value, dict) and key not in {"_path"}]
                        if stages and all(stage == "completed" for stage in stages):
                            status = "already_completed"
                    except (OSError, json.JSONDecodeError, AttributeError):
                        pass
                tasks.append({
                    "dataset": dataset,
                    "model": model,
                    "fold": fold,
                    "status": status,
                    "gpu_id": "",
                    "returncode": "",
                    "marker": str(marker),
                    "log_path": str(orchestrator_dir / "task_logs" / f"{model}_{dataset}_fold_{fold}.log"),
                })
    if not tasks:
        raise ValueError("No tasks requested")
    return tasks


def task_key(task: dict) -> tuple[str, str, int]:
    return str(task["dataset"]), str(task["model"]), int(task["fold"])


def snapshot(tasks: list[dict]) -> dict[str, list[dict]]:
    return {status: [task for task in tasks if task["status"] == status] for status in ("pending", "running", "completed", "already_completed", "failed")}


def main() -> int:
    args = parse_args()
    if args.max_parallel < 1 or args.max_parallel > len(args.gpu_ids):
        raise ValueError("max-parallel must be between 1 and the number of GPU ids")
    if args.retrieval_top_k < 1 or args.retrieval_temperature <= 0:
        raise ValueError("retrieval-top-k must be positive and temperature must be positive")

    for path in (args.txpert_run_root, args.sclambda_run_root, args.txpert_cache_root, args.evaluation_root, args.metrics_root):
        path.mkdir(parents=True, exist_ok=True)
    run_prepare(args)

    orchestrator_dir = args.metrics_root / "orchestrator"
    state_path = orchestrator_dir / "state.json"
    tasks = build_tasks(args, orchestrator_dir)
    active: dict[tuple[str, str, int], tuple[subprocess.Popen, object]] = {}
    interrupted = False

    def persist() -> None:
        write_json(state_path, {"updated_at": stamp(), **snapshot(tasks)})

    def handle_signal(signum: int, _frame) -> None:
        nonlocal interrupted
        interrupted = True
        print(f"[{stamp()}] received signal {signum}; terminating active tasks", flush=True)
        for process, handle in active.values():
            process.terminate()
            handle.close()

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    runner = Path(__file__).with_name("run_retrieval_train_inference_metrics.py")
    while True:
        for key, (process, handle) in list(active.items()):
            returncode = process.poll()
            if returncode is None:
                continue
            handle.close()
            task = next(row for row in tasks if task_key(row) == key)
            task["returncode"] = returncode
            task["status"] = "completed" if returncode == 0 else "failed"
            print(f"[{stamp()}] finished {key} rc={returncode}", flush=True)
            del active[key]

        running_by_dataset = {}
        for row in tasks:
            if row["status"] == "running":
                running_by_dataset[row["dataset"]] = running_by_dataset.get(row["dataset"], 0) + 1
        used_gpus = {int(row["gpu_id"]) for row in tasks if row["status"] == "running" and row["gpu_id"] != ""}
        free_gpus = [gpu for gpu in args.gpu_ids if gpu not in used_gpus]
        pending = [row for row in tasks if row["status"] == "pending"]

        while not interrupted and free_gpus and len(active) < args.max_parallel:
            selected = None
            for index, candidate in enumerate(pending):
                limit = 2 if candidate["dataset"] in TWO_GPU_DATASETS else 1
                if running_by_dataset.get(candidate["dataset"], 0) < limit:
                    selected = pending.pop(index)
                    break
            if selected is None:
                break

            gpu_id = free_gpus.pop(0)
            selected["status"] = "running"
            selected["gpu_id"] = gpu_id
            running_by_dataset[selected["dataset"]] = running_by_dataset.get(selected["dataset"], 0) + 1
            command = [
                args.python_bin,
                str(runner),
                "--dataset", selected["dataset"],
                "--fold", str(selected["fold"]),
                "--model", selected["model"],
                "--python-bin", args.python_bin,
                "--distributed-root", str(args.distributed_root),
                "--txpert-root", str(args.txpert_root),
                "--sclambda-root", str(args.sclambda_root),
                "--txpert-run-root", str(args.txpert_run_root),
                "--sclambda-run-root", str(args.sclambda_run_root),
                "--txpert-cache-root", str(args.txpert_cache_root),
                "--gene-embeddings", str(args.gene_embeddings),
                "--evaluation-root", str(args.evaluation_root),
                "--metrics-root", str(args.metrics_root),
                "--retrieval-top-k", str(args.retrieval_top_k),
                "--retrieval-temperature", str(args.retrieval_temperature),
                "--epochs", str(args.epochs),
                "--batch-size", str(args.batch_size),
                "--row-chunk-size", str(args.row_chunk_size),
                "--deg-control-cells", str(args.deg_control_cells),
            ]
            if args.force_rerun:
                command.append("--force-rerun")
            log_path = Path(selected["log_path"])
            log_path.parent.mkdir(parents=True, exist_ok=True)
            print(f"[{stamp()}] launching {task_key(selected)} on GPU {gpu_id}", flush=True)
            if args.dry_run:
                selected["status"] = "completed"
                selected["returncode"] = 0
                # Keep dry-run output conservative: one simulated task is
                # completed per scheduler iteration, so it cannot suggest
                # that a one-GPU dataset was oversubscribed.
                break
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            env["PYTHONUNBUFFERED"] = "1"
            env["WANDB_MODE"] = "disabled"
            handle = log_path.open("w")
            process = subprocess.Popen(command, cwd=args.distributed_root, stdout=handle, stderr=subprocess.STDOUT, env=env, text=True)
            active[task_key(selected)] = (process, handle)

        persist()
        if interrupted or (not active and not any(row["status"] == "pending" for row in tasks)):
            break
        time.sleep(args.poll_seconds)

    persist()
    return 0 if all(row["status"] in {"completed", "already_completed"} for row in tasks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
