#!/usr/bin/env python3
"""Run scLAMBDA fixed-split tasks with one active process per GPU.

After training, every task with a checkpoint is evaluated on its held-out test
conditions (unless --skip-evaluation) and the per-fold metrics are collected
under --evaluation-root.  Training never sees the evaluator outputs.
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


DEFAULT_RUN_ROOT = Path("runs/fivefold_fixed_splits/sclambda_fixed_splits_20260801")
DATASETS = (
    "adamson",
    "norman",
    "dixit",
    "replogle_k562_essential",
    "replogle_rpe1_essential",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-path", type=Path, default=DEFAULT_RUN_ROOT / "generated_task_manifest.json")
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS))
    parser.add_argument("--folds", nargs="+", type=int, default=list(range(5)))
    parser.add_argument("--gpu-ids", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--max-parallel", type=int, default=2)
    parser.add_argument("--python-bin", default=sys.executable)
    parser.add_argument("--poll-seconds", type=float, default=15.0)
    parser.add_argument("--force-rerun-completed", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-evaluation", action="store_true")
    parser.add_argument("--force-rerun-evaluation", action="store_true")
    parser.add_argument(
        "--evaluation-root",
        type=Path,
        default=None,
        help="Held-out metric output root; defaults to MANIFEST_DIR/evaluation.",
    )
    parser.add_argument(
        "--evaluation-script",
        type=Path,
        default=Path(__file__).with_name("evaluate_sclambda_fixed_split_test_lowmem.py"),
    )
    parser.add_argument(
        "--distributedscnot-root",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "DistributedscNOT",
    )
    # Defaults reproduce the matched-cell protocol used for the other scLAMBDA
    # fixed-split result sets (evaluation_matched_dist_20260923).
    parser.add_argument("--prediction-batch-size", type=int, default=64)
    parser.add_argument("--prediction-control-cells", type=int, default=0)
    parser.add_argument("--deg-control-cells", type=int, default=1024)
    parser.add_argument("--distribution-sample-size", type=int, default=256)
    parser.add_argument("--pvalue-reference-size", type=int, default=2048)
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
        json.dump(payload, handle, indent=2)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["dataset", "fold", "status", "run_output_dir", "gpu_id", "returncode", "log_path"]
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
    manifest_path = args.manifest_path.resolve()
    tasks: list[dict[str, Any]] = []
    wanted_datasets = set(args.datasets)
    wanted_folds = set(args.folds)
    orchestrator_dir = manifest_path.parent / "node_local_orchestrator"
    for row in load_manifest(manifest_path):
        dataset, fold = str(row["dataset"]), int(row["fold"])
        if dataset not in wanted_datasets or fold not in wanted_folds:
            continue
        output_dir = Path(row["run_output_dir"])
        task = dict(row)
        task.update(
            status="pending",
            gpu_id="",
            returncode="",
            log_path=str(orchestrator_dir / "task_logs" / f"{dataset}_fold_{fold}.log"),
        )
        if (output_dir / "model" / "ckpt.pth").exists() and not args.force_rerun_completed:
            task["status"] = "already_completed"
        tasks.append(task)
    tasks.sort(key=lambda row: (str(row["dataset"]), int(row["fold"])))
    if not tasks:
        raise ValueError("No tasks matched the requested datasets/folds")

    orchestrator_log = orchestrator_dir / "orchestrator.log"
    state_path = orchestrator_dir / "state.json"
    status_path = orchestrator_dir / "task_status.csv"
    active: dict[tuple[str, int], tuple[subprocess.Popen[str], Any]] = {}
    interrupted = False

    def persist() -> None:
        grouped = {key: [row for row in tasks if row["status"] == key] for key in ("pending", "running", "completed", "already_completed", "failed")}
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
    run_script = Path(__file__).with_name("run_sclambda_fixed_split.py")

    while True:
        for key, (process, handle) in list(active.items()):
            returncode = process.poll()
            if returncode is None:
                continue
            handle.close()
            task = next(row for row in tasks if (str(row["dataset"]), int(row["fold"])) == key)
            task["returncode"] = returncode
            task["status"] = "completed" if returncode == 0 else "failed"
            log_line(orchestrator_log, f"Finished {task['dataset']}:fold{task['fold']} rc={returncode}")
            del active[key]

        free_gpus = [gpu for gpu in args.gpu_ids if gpu not in {int(row["gpu_id"]) for row in tasks if row["status"] == "running"}]
        pending = [row for row in tasks if row["status"] == "pending"]
        while not interrupted and pending and free_gpus and len(active) < args.max_parallel:
            task = pending.pop(0)
            gpu_id = free_gpus.pop(0)
            task["status"], task["gpu_id"] = "running", gpu_id
            log_path = Path(task["log_path"])
            log_path.parent.mkdir(parents=True, exist_ok=True)
            command = [
                args.python_bin,
                str(run_script),
                "--dataset", str(task["dataset"]),
                "--fold", str(task["fold"]),
                "--data-path", str(task["data_path"]),
                "--split-path", str(task["split_path"]),
                "--gene-embeddings", str(task["gene_embeddings"]),
                "--output-dir", str(task["run_output_dir"]),
            ]
            log_line(orchestrator_log, f"Launching on GPU {gpu_id}: {' '.join(command)}")
            if args.dry_run:
                task["status"], task["returncode"] = "completed", 0
                continue
            handle = log_path.open("w")
            environment = os.environ.copy()
            environment["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            environment["PYTHONUNBUFFERED"] = "1"
            process = subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT, env=environment, text=True)
            active[(str(task["dataset"]), int(task["fold"]))] = (process, handle)

        persist()
        if interrupted or (not active and not any(row["status"] == "pending" for row in tasks)):
            break
        time.sleep(args.poll_seconds)

    persist()
    training_ok = all(row["status"] in {"completed", "already_completed"} for row in tasks)
    if interrupted or args.dry_run or args.skip_evaluation:
        return 0 if training_ok and not interrupted else 1

    evaluation_root = (args.evaluation_root or orchestrator_dir.parent / "evaluation").resolve()
    evaluation_ok = True
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = str(args.gpu_ids[0])
    environment["PYTHONUNBUFFERED"] = "1"
    for task in tasks:
        if task["status"] not in {"completed", "already_completed"}:
            continue
        dataset, fold = str(task["dataset"]), int(task["fold"])
        metrics_path = evaluation_root / "runs" / dataset / f"fold_{fold}" / "sclambda_test_metrics.json"
        if metrics_path.exists() and not args.force_rerun_evaluation:
            log_line(orchestrator_log, f"Evaluation already present for {dataset}:fold{fold}: {metrics_path}")
            continue
        # The evaluator locates runs/DATASET/fold_N below --sclambda-root.
        sclambda_root = Path(task["run_output_dir"]).parents[2]
        command = [
            args.python_bin,
            str(args.evaluation_script),
            "--sclambda-root", str(sclambda_root),
            "--dataset", dataset,
            "--fold", str(fold),
            "--output-root", str(evaluation_root),
            "--distributedscnot-root", str(args.distributedscnot_root.resolve()),
        ]
        if args.evaluation_script.name.endswith("_lowmem.py"):
            command += [
                "--prediction-batch-size", str(args.prediction_batch_size),
                "--prediction-control-cells", str(args.prediction_control_cells),
                "--deg-control-cells", str(args.deg_control_cells),
                "--distribution-sample-size", str(args.distribution_sample_size),
                "--pvalue-reference-size", str(args.pvalue_reference_size),
            ]
        else:
            command += ["--batch-size", str(args.prediction_batch_size)]
        eval_log = orchestrator_dir / "task_logs" / f"{dataset}_fold_{fold}_evaluation.log"
        eval_log.parent.mkdir(parents=True, exist_ok=True)
        log_line(orchestrator_log, f"Evaluating on GPU {args.gpu_ids[0]}: {' '.join(command)}")
        with eval_log.open("w") as handle:
            returncode = subprocess.run(
                command, stdout=handle, stderr=subprocess.STDOUT, env=environment, text=True
            ).returncode
        log_line(orchestrator_log, f"Evaluated {dataset}:fold{fold} rc={returncode}")
        if returncode != 0 or not metrics_path.exists():
            evaluation_ok = False

    collect_command = [
        args.python_bin,
        str(Path(__file__).with_name("collect_sclambda_matched_metrics.py")),
        "--evaluation-root", str(evaluation_root),
        "--datasets", *sorted({str(row["dataset"]) for row in tasks}),
        "--folds", *[str(fold) for fold in sorted({int(row["fold"]) for row in tasks})],
    ]
    log_line(orchestrator_log, f"Collecting metrics: {' '.join(collect_command)}")
    if subprocess.run(collect_command, env=environment).returncode != 0:
        evaluation_ok = False
    return 0 if training_ok and evaluation_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
