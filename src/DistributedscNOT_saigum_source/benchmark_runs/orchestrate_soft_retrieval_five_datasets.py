#!/usr/bin/env python3
"""Run dense-soft or entmax retrieval across five fixed-split datasets.

The existing retrieval-family templates and shared five-fold split files are
reused. Generated configs select the registered retrieval variant and redirect
outputs to a run-specific directory.

Scheduling uses one Slurm node allocation with two GPUs:
  * Adamson, Norman, and Dixit may run two tasks concurrently.
  * At most one Replogle task may run at a time.
  * A Replogle task can run beside one non-Replogle task.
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
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmark_runs.otgenepert_benchmark_common import (
    DATASET_SPECS,
    DEFAULT_PYTHON,
    dump_yaml,
    load_yaml,
)
from benchmark_runs.run_fivefold_retrieval_prior_ablations import (
    DEFAULT_DATASETS,
    MODEL_CONFIGS,
    apply_model_overrides,
)


SERIAL_DATASETS = {"replogle_k562_essential", "replogle_rpe1_essential"}
RETRIEVAL_MODELS = tuple(name for name in MODEL_CONFIGS if name != "baseline")
DEFAULT_SOFT_RETRIEVAL_MODELS = tuple(
    name for name in RETRIEVAL_MODELS if "entmax" not in name
)
SPLIT_ROOT = REPO_ROOT / "benchmark_runs" / "retrieval_otgenepert_task_benchmark" / "splits"


@dataclass(frozen=True)
class Task:
    dataset: str
    model: str
    fold: int
    config_path: Path
    output_dir: Path

    @property
    def key(self) -> str:
        return f"{self.dataset}:{self.model}:fold{self.fold}"

    @property
    def metrics_path(self) -> Path:
        return self.output_dir / "ot_gene_pert_metrics.json"


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")


def write_status_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if fields:
            writer.writeheader()
            writer.writerows(rows)


def status_row(task: Task, status: str, **extra: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "task": task.key,
        "dataset": task.dataset,
        "model": task.model,
        "fold": task.fold,
        "status": status,
        "config_path": str(task.config_path),
        "output_dir": str(task.output_dir),
        "metrics_path": str(task.metrics_path),
    }
    row.update(extra)
    return row


def resolve_repo_path(value: str | None) -> Path | None:
    if not value:
        return None
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def preflight(datasets: list[str], models: list[str], h5ad_path: Path | None = None) -> list[str]:
    errors: list[str] = []
    checked_roots: set[Path] = set()
    for dataset in datasets:
        template = MODEL_CONFIGS[models[0]][dataset]
        if not template.exists():
            errors.append(f"{dataset}: missing config template {template}")
            continue
        config = load_yaml(template)
        apply_model_overrides(config, models[0])
        model = config.get("model", {})
        data = config.get("data", {})
        ot_root = resolve_repo_path(str(model.get("ot_gene_pert_root", "")))
        if ot_root is None:
            errors.append(f"{dataset}: ot_gene_pert_root is empty")
        elif ot_root not in checked_roots:
            checked_roots.add(ot_root)
            for required in ("model.py", "data.py", "utils.py", "dataset/gene_embs.pickle"):
                if not (ot_root / required).exists():
                    errors.append(f"{dataset}: missing {ot_root / required}")

        # Check the source the generated configs will actually use, not the
        # template default that prepare_tasks overrides for Norman.
        if h5ad_path is not None and dataset == "norman":
            h5ad = h5ad_path.resolve()
        else:
            h5ad = resolve_repo_path(str(data.get("h5ad_path", "")))
        if h5ad is None or not h5ad.exists():
            errors.append(f"{dataset}: missing h5ad_path {h5ad}")

        if model.get("ot_gene_pert_use_hig2vec", False):
            hig2vec = resolve_repo_path(model.get("ot_gene_pert_hig2vec_path"))
            if hig2vec is None or not hig2vec.exists():
                errors.append(f"{dataset}: missing HiG2Vec file {hig2vec}")
        if ot_root is not None and model.get("ot_gene_pert_use_string", False):
            if not (ot_root / "dataset/string_db.parquet").exists():
                errors.append(f"{dataset}: missing {ot_root / 'dataset/string_db.parquet'}")
        # GO is optional in the current benchmark setup. prepare_tasks mirrors
        # the existing runner and disables it for datasets without an
        # annotation file rather than aborting the complete five-dataset run.
    return errors


def prepare_tasks(
    *, run_root: Path, split_root: Path, datasets: list[str], models: list[str], folds: list[int], h5ad_path: Path | None = None
) -> list[Task]:
    tasks: list[Task] = []
    for dataset in datasets:
        spec = DATASET_SPECS[dataset]
        for fold in folds:
            split_path = split_root / dataset / f"fold_{fold}.json"
            if not split_path.exists():
                raise FileNotFoundError(
                    f"Missing common split {split_path}. Run "
                    "benchmark_runs/generate_otgenepert_benchmark_splits.py first."
                )
            for model in models:
                template = MODEL_CONFIGS[model][dataset]
                if not template.exists():
                    raise FileNotFoundError(f"Missing retrieval template {template}")
                output_dir = run_root / "runs" / dataset / model / f"fold_{fold}"
                config_path = run_root / "generated_configs" / dataset / model / f"fold_{fold}.yaml"
                config = load_yaml(template)
                config.setdefault("model", {})
                config.setdefault("data", {})
                config.setdefault("training", {})
                config["model"]["ot_gene_pert_retrieval_mode"] = "soft"
                config["model"]["ot_gene_pert_filter_single_gene_only"] = spec.filter_single_gene_only
                if config["model"].get("ot_gene_pert_use_go", False):
                    dataset_name = str(config["model"].get("ot_gene_pert_dataset_name", dataset))
                    ot_root = resolve_repo_path(str(config["model"].get("ot_gene_pert_root", "")))
                    go_file = ot_root / "dataset" / f"go_{dataset_name}.csv" if ot_root else None
                    if go_file is None or not go_file.exists():
                        config["model"]["ot_gene_pert_use_go"] = False
                config["data"]["split_json_path"] = str(split_path.resolve())
                if h5ad_path is not None and dataset == "norman":
                    config["data"]["h5ad_path"] = str(h5ad_path.resolve())
                    # GEARS-only GO root; the OTGenePert path never reads it.
                    config["data"]["go_root_path"] = None
                config["training"]["output_dir"] = str(output_dir.resolve())
                apply_model_overrides(config, model)
                run_kind = "entmax" if "entmax" in model else "soft"
                config["training"]["wandb_run_name"] = f"{run_kind}_{dataset}_{model}_fold_{fold}"
                dump_yaml(config_path, config)
                tasks.append(Task(dataset, model, fold, config_path, output_dir))
    return tasks


def task_env(gpu_id: int, task: Task) -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": str(gpu_id),
            "WANDB_MODE": "disabled",
            "WANDB_DISABLED": "true",
            "PYTHONUNBUFFERED": "1",
            "OMP_NUM_THREADS": env.get("OMP_NUM_THREADS", "8"),
            "MKL_NUM_THREADS": env.get("MKL_NUM_THREADS", "8"),
            "OPENBLAS_NUM_THREADS": env.get("OPENBLAS_NUM_THREADS", "8"),
            "NUMBA_CACHE_DIR": str(task.output_dir / "numba_cache"),
            "MPLCONFIGDIR": str(task.output_dir / "matplotlib"),
        }
    )
    return env


def terminate_process(process: subprocess.Popen[str]) -> None:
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--python-exe", default=str(DEFAULT_PYTHON))
    parser.add_argument("--datasets", nargs="+", choices=DEFAULT_DATASETS, default=list(DEFAULT_DATASETS))
    parser.add_argument(
        "--models",
        nargs="+",
        choices=RETRIEVAL_MODELS,
        default=list(DEFAULT_SOFT_RETRIEVAL_MODELS),
    )
    parser.add_argument("--folds", nargs="+", type=int, default=list(range(5)))
    parser.add_argument("--gpu-ids", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--max-concurrent", type=int, default=2)
    parser.add_argument("--split-root", type=Path, default=SPLIT_ROOT)
    parser.add_argument(
        "--h5ad-path",
        type=Path,
        default=None,
        help="Optional Norman H5AD override, e.g. a materialized single-gene-only source.",
    )
    parser.add_argument("--output-root", type=Path, default=REPO_ROOT / "benchmark_runs" / "soft_retrieval_five_datasets")
    parser.add_argument("--per-task-timeout-hours", type=float, default=12.0)
    parser.add_argument("--poll-seconds", type=float, default=30.0)
    parser.add_argument("--force-rerun", action="store_true")
    parser.add_argument("--skip-preflight", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    datasets = list(dict.fromkeys(args.datasets))
    models = list(dict.fromkeys(args.models))
    folds = list(dict.fromkeys(args.folds))
    if not args.gpu_ids or args.max_concurrent < 1 or args.max_concurrent > len(args.gpu_ids):
        raise ValueError("max-concurrent must be between 1 and the number of GPU ids")
    if any(fold < 0 or fold > 4 for fold in folds):
        raise ValueError("folds must be between 0 and 4")
    if not args.skip_preflight:
        errors = preflight(datasets, models, h5ad_path=args.h5ad_path)
        if errors:
            raise RuntimeError("Preflight failed:\n- " + "\n- ".join(errors))

    run_root = (args.output_root / args.run_name).resolve()
    tasks = prepare_tasks(
        run_root=run_root,
        split_root=args.split_root.resolve(),
        datasets=datasets,
        models=models,
        folds=folds,
        h5ad_path=args.h5ad_path,
    )
    state_dir = run_root / "orchestrator"
    log_dir = state_dir / "task_logs"
    state_path = state_dir / "state.json"
    status_path = state_dir / "task_status.csv"
    orchestrator_log = state_dir / "orchestrator.log"
    log_dir.mkdir(parents=True, exist_ok=True)

    def log(message: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}"
        print(line, flush=True)
        with orchestrator_log.open("a") as handle:
            handle.write(line + "\n")

    if args.prepare_only:
        log(f"Prepared {len(tasks)} retrieval tasks under {run_root}")
        return 0
    if args.dry_run:
        for task in tasks:
            print(f"CUDA_VISIBLE_DEVICES=<gpu> {args.python_exe} -u main.py --config_path {task.config_path}")
        return 0

    pending = [task for task in tasks if args.force_rerun or not task.metrics_path.exists()]
    completed = [status_row(task, "already_completed") for task in tasks if task not in pending]
    failed: list[dict[str, Any]] = []
    active: dict[str, dict[str, Any]] = {}
    processes: dict[str, subprocess.Popen[str]] = {}
    handles: dict[str, Any] = {}
    interrupted = False

    def persist() -> None:
        write_json(
            state_path,
            {
                "run_root": str(run_root),
                "datasets": datasets,
                "models": models,
                "folds": folds,
                "pending": [task.key for task in pending],
                "active": list(active.values()),
                "completed": completed,
                "failed": failed,
            },
        )
        running = []
        for item in active.values():
            task = next(task for task in tasks if task.key == item["task"])
            running.append(status_row(task, "running", **{key: value for key, value in item.items() if key != "task"}))
        write_status_csv(status_path, completed + failed + running + [status_row(task, "pending") for task in pending])

    def handle_signal(signum: int, _frame: Any) -> None:
        nonlocal interrupted
        interrupted = True
        log(f"Received signal {signum}; terminating {len(processes)} active tasks")
        for process in processes.values():
            terminate_process(process)

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)
    log(f"Starting {len(pending)} pending tasks; datasets={datasets}; models={models}; gpu_ids={args.gpu_ids}")

    while pending or active:
        for task_key in list(active):
            item = active[task_key]
            process = processes[task_key]
            elapsed = (time.time() - item["start_time"]) / 3600.0
            if elapsed > args.per_task_timeout_hours and process.poll() is None:
                log(f"Timeout: {task_key} after {elapsed:.2f} hours")
                terminate_process(process)
            returncode = process.poll()
            if returncode is None:
                continue
            handles.pop(task_key).close()
            task = next(task for task in tasks if task.key == task_key)
            active.pop(task_key)
            processes.pop(task_key)
            item["returncode"] = returncode
            item["finished_at"] = time.time()
            if returncode == 0 and task.metrics_path.exists():
                completed.append(status_row(task, "completed", **{key: value for key, value in item.items() if key != "task"}))
                log(f"Completed {task_key} on GPU {item['gpu_id']}")
            else:
                failed.append(status_row(task, "failed", **{key: value for key, value in item.items() if key != "task"}))
                log(f"Failed {task_key} on GPU {item['gpu_id']} returncode={returncode}")

        free_gpus = [gpu for gpu in args.gpu_ids if gpu not in {int(item["gpu_id"]) for item in active.values()}]
        replogle_active = any(item["dataset"] in SERIAL_DATASETS for item in active.values())
        while not interrupted and pending and free_gpus and len(active) < args.max_concurrent:
            selected = next(
                (idx for idx, task in enumerate(pending) if not (task.dataset in SERIAL_DATASETS and replogle_active)),
                None,
            )
            if selected is None:
                break
            task = pending.pop(selected)
            gpu_id = free_gpus.pop(0)
            log_path = log_dir / f"{task.dataset}_{task.model}_fold_{task.fold}.log"
            handle = log_path.open("w")
            process = subprocess.Popen(
                [str(args.python_exe), "-u", "main.py", "--config_path", str(task.config_path)],
                cwd=REPO_ROOT,
                stdout=handle,
                stderr=subprocess.STDOUT,
                text=True,
                env=task_env(gpu_id, task),
                preexec_fn=os.setsid,
            )
            item = {
                "task": task.key,
                "dataset": task.dataset,
                "model": task.model,
                "fold": task.fold,
                "gpu_id": gpu_id,
                "pid": process.pid,
                "log_path": str(log_path),
                "start_time": time.time(),
            }
            active[task.key] = item
            processes[task.key] = process
            handles[task.key] = handle
            if task.dataset in SERIAL_DATASETS:
                replogle_active = True
            log(f"Started {task.key} on GPU {gpu_id}")

        if interrupted and not active and pending:
            failed.extend(status_row(task, "cancelled") for task in pending)
            pending.clear()
        persist()
        if pending or active:
            time.sleep(args.poll_seconds)

    log(f"Finished: completed={len(completed)} failed={len(failed)}")
    return 1 if failed or interrupted else 0


if __name__ == "__main__":
    raise SystemExit(main())
