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
import tempfile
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
    EXISTING_C0_CHECKPOINT_ROOT,
    MODEL_CONFIGS,
    S3_SIGNED_MODELS,
    SIGNED_V2_C0_MODEL,
    SIGNED_V2_MODELS,
    SIGNED_V2_ROOT,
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
    # Replace atomically so an interrupted orchestrator leaves the previous
    # resumable state intact rather than a truncated JSON file.
    with tempfile.NamedTemporaryFile(
        mode="w", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
    ) as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
        temporary_path = Path(handle.name)
    os.replace(temporary_path, path)


def write_status_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with tempfile.NamedTemporaryFile(
        mode="w", newline="", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if fields:
            writer.writeheader()
            writer.writerows(rows)
        temporary_path = Path(handle.name)
    os.replace(temporary_path, path)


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


def preflight(datasets: list[str], models: list[str]) -> list[str]:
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
    *, run_root: Path, split_root: Path, datasets: list[str], models: list[str], folds: list[int]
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
                # v2's padded bank representation is intended to repair the
                # Norman multi-gene keys.  Existing aliases retain their
                # historical single-gene filter.
                config["model"]["ot_gene_pert_filter_single_gene_only"] = (
                    spec.filter_single_gene_only and not model.endswith("_v2")
                )
                if config["model"].get("ot_gene_pert_use_go", False):
                    dataset_name = str(config["model"].get("ot_gene_pert_dataset_name", dataset))
                    ot_root = resolve_repo_path(str(config["model"].get("ot_gene_pert_root", "")))
                    go_file = ot_root / "dataset" / f"go_{dataset_name}.csv" if ot_root else None
                    if go_file is None or not go_file.exists():
                        config["model"]["ot_gene_pert_use_go"] = False
                config["data"]["split_json_path"] = str(split_path.resolve())
                config["training"]["output_dir"] = str(output_dir.resolve())
                apply_model_overrides(config, model)
                if model in {
                    "retrieval_composed_delta_entmax_signed_residual_v2",
                    "retrieval_composed_delta_entmax_signed_residual_oracle_v2",
                }:
                    c0_dir = run_root / "runs" / dataset / "retrieval_composed_delta_entmax_retrieval_pretrain_deweighted_v2" / f"fold_{fold}"
                    config.setdefault("model", {})["ot_gene_pert_init_checkpoint_path"] = str(
                        (c0_dir / "ot_gene_pert_model.pth").resolve()
                    )
                elif model in S3_SIGNED_MODELS:
                    # S3 reuses the C0 checkpoints already trained for the
                    # S1/S2 sweep (read-only) instead of retraining C0 under
                    # this run's fresh root.
                    c0_dir = EXISTING_C0_CHECKPOINT_ROOT / dataset / SIGNED_V2_C0_MODEL / f"fold_{fold}"
                    c0_checkpoint = (c0_dir / "ot_gene_pert_model.pth").resolve()
                    if not c0_checkpoint.is_file():
                        raise FileNotFoundError(
                            f"S3 model {model!r} requires an existing C0 checkpoint at "
                            f"{c0_checkpoint}, but it was not found."
                        )
                    config.setdefault("model", {})["ot_gene_pert_init_checkpoint_path"] = str(c0_checkpoint)
                run_kind = "entmax" if "entmax" in model else "soft"
                config["training"]["wandb_run_name"] = f"{run_kind}_{dataset}_{model}_fold_{fold}"
                dump_yaml(config_path, config)
                tasks.append(Task(dataset, model, fold, config_path, output_dir))
    return tasks


def _signed_v2_dependency_ready(task: Task, tasks: list[Task]) -> bool:
    """Require the matching C0 checkpoint before launching S1/S2."""
    if task.model not in SIGNED_V2_MODELS:
        return True
    c0 = next(
        (
            candidate
            for candidate in tasks
            if candidate.dataset == task.dataset
            and candidate.fold == task.fold
            and candidate.model == SIGNED_V2_C0_MODEL
        ),
        None,
    )
    if c0 is not None:
        return c0.metrics_path.exists() and (c0.output_dir / "ot_gene_pert_model.pth").exists()
    config = load_yaml(task.config_path)
    init_path = config.get("model", {}).get("ot_gene_pert_init_checkpoint_path")
    return bool(init_path) and Path(str(init_path)).expanduser().is_file()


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
            # Avoid CUDA allocator fragmentation on the 11 GB cards and keep
            # host malloc arenas bounded when large AnnData matrices are
            # materialized.
            "PYTORCH_CUDA_ALLOC_CONF": env.get(
                "PYTORCH_CUDA_ALLOC_CONF",
                "expandable_segments:True,max_split_size_mb:128",
            ),
            "CUDA_MODULE_LOADING": env.get("CUDA_MODULE_LOADING", "LAZY"),
            "MALLOC_ARENA_MAX": env.get("MALLOC_ARENA_MAX", "2"),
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
    parser.add_argument(
        "--allow-serial-dataset-concurrency",
        action="store_true",
        help=(
            "Allow multiple tasks from SERIAL_DATASETS (including Replogle) "
            "to run concurrently. Disabled by default because each task can "
            "materialize large AnnData matrices in host memory."
        ),
    )
    parser.add_argument("--split-root", type=Path, default=SPLIT_ROOT)
    parser.add_argument("--output-root", type=Path, default=REPO_ROOT / "benchmark_runs" / "soft_retrieval_five_datasets")
    parser.add_argument("--per-task-timeout-hours", type=float, default=12.0)
    parser.add_argument("--poll-seconds", type=float, default=30.0)
    parser.add_argument("--force-rerun", action="store_true")
    parser.add_argument(
        "--max-retries",
        type=int,
        default=1,
        help="Retry a non-interrupt failure once before marking a task failed.",
    )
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
    if args.max_retries < 0:
        raise ValueError("max-retries must be nonnegative")
    if any(fold < 0 or fold > 4 for fold in folds):
        raise ValueError("folds must be between 0 and 4")
    if not args.skip_preflight:
        errors = preflight(datasets, models)
        if errors:
            raise RuntimeError("Preflight failed:\n- " + "\n- ".join(errors))

    output_root = args.output_root
    if any(model.endswith("_v2") for model in models) and output_root == REPO_ROOT / "benchmark_runs" / "soft_retrieval_five_datasets":
        output_root = SIGNED_V2_ROOT
    run_root = (output_root / args.run_name).resolve()
    tasks = prepare_tasks(run_root=run_root, split_root=args.split_root.resolve(), datasets=datasets, models=models, folds=folds)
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
    # Resumption is metric-file based: completed tasks are skipped, while
    # failed/interrupted tasks (which have no final metrics file) are queued
    # again.  This also works when the previous process was killed abruptly.
    retry_counts: dict[str, int] = {}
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
                "retry_counts": retry_counts,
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
    log(
        f"Resume selection: {len(tasks) - len(pending)} tasks already have final "
        f"metrics; {len(pending)} tasks queued; max_retries={args.max_retries}"
    )
    log(
        f"Starting {len(pending)} pending tasks; datasets={datasets}; "
        f"models={models}; gpu_ids={args.gpu_ids}; "
        f"serial_dataset_concurrency={args.allow_serial_dataset_concurrency}"
    )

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
                attempts = retry_counts.get(task_key, 0)
                retryable = returncode not in {-15, -2}
                if retryable and attempts < args.max_retries:
                    retry_counts[task_key] = attempts + 1
                    pending.append(task)
                    log(
                        f"Retrying {task_key} after returncode={returncode} "
                        f"(attempt {attempts + 1}/{args.max_retries})"
                    )
                else:
                    failed.append(status_row(task, "failed", **{key: value for key, value in item.items() if key != "task"}))
                    log(f"Failed {task_key} on GPU {item['gpu_id']} returncode={returncode}")

        free_gpus = [gpu for gpu in args.gpu_ids if gpu not in {int(item["gpu_id"]) for item in active.values()}]
        replogle_active = any(item["dataset"] in SERIAL_DATASETS for item in active.values())
        while not interrupted and pending and free_gpus and len(active) < args.max_concurrent:
            selected = next(
                (
                    idx
                    for idx, task in enumerate(pending)
                    if _signed_v2_dependency_ready(task, tasks)
                    and (
                        args.allow_serial_dataset_concurrency
                        or not (task.dataset in SERIAL_DATASETS and replogle_active)
                    )
                ),
                None,
            )
            if selected is None:
                if not active:
                    blocked = pending[:]
                    pending.clear()
                    for task in blocked:
                        failed.append(
                            status_row(
                                task,
                                "failed_dependency",
                                reason=f"matching {SIGNED_V2_C0_MODEL} checkpoint is unavailable",
                            )
                        )
                    log(f"Blocked {len(blocked)} signed v2 task(s): C0 checkpoint unavailable")
                break
            task = pending.pop(selected)
            gpu_id = free_gpus.pop(0)
            retry_suffix = (
                f"_retry{retry_counts.get(task.key, 0)}"
                if retry_counts.get(task.key, 0)
                else ""
            )
            log_path = log_dir / f"{task.dataset}_{task.model}_fold_{task.fold}{retry_suffix}.log"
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
