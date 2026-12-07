#!/usr/bin/env python3
"""Run STATE and PT-RAG serially over the 25 canonical full-gene folds.

Each task owns one output directory and is executed in this order:
training -> prediction artifact generation -> metric collection.  The default
is one process on one GPU at a time, which is intentional for the large
full-gene H5ADs.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


MODELS = ("ptrag", "state")


def _load_manifest(path: Path) -> dict[str, Any]:
    with path.open() as handle:
        manifest = json.load(handle)
    if not manifest.get("tasks"):
        raise ValueError(f"Manifest contains no tasks: {path}")
    return manifest


def _run(
    command: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    log_path: Path,
) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a") as log:
        log.write("\n$ " + " ".join(command) + "\n")
        log.flush()
        result = subprocess.run(command, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT)
    return result.returncode


def _model_overrides(model: str) -> list[str]:
    if model == "ptrag":
        return [
            "training.rag=true",
            "training.differentiable_rag=true",
            "training.retrieve_than_predict=true",
            "training.gumbel_sparsity_loss=true",
            "training.gumbel_sparsity_weight=0.1",
            "training.topk_rag=32",
            "training.use_genept=true",
        ]
    if model == "state":
        return [
            "training.rag=false",
            "training.differentiable_rag=false",
            "training.retrieve_than_predict=false",
            "training.gumbel_sparsity_loss=false",
            "training.use_genept=false",
        ]
    raise ValueError(f"Unknown model {model!r}")


def _task_paths(output_root: Path, task: dict[str, Any], model: str) -> tuple[Path, Path, Path]:
    task_root = output_root / "runs" / task["dataset"] / f"fold_{task['fold']}"
    run_dir = task_root / model
    return task_root, run_dir, output_root / "logs" / task["dataset"] / f"fold_{task['fold']}_{model}.log"


def _has_checkpoint(run_dir: Path) -> bool:
    return (run_dir / "checkpoints" / "last.ckpt").exists()


def _training_finished(run_dir: Path) -> bool:
    # ``state tx train`` writes final.ckpt only after trainer.fit() returns.
    # A last.ckpt alone may come from a killed run; re-running training then
    # resumes from that checkpoint instead of predicting from a partial model.
    return (run_dir / "checkpoints" / "final.ckpt").exists()


def _train_command(
    *,
    python_bin: str,
    task: dict[str, Any],
    model: str,
    task_root: Path,
    args: argparse.Namespace,
) -> list[str]:
    overrides = [
        "model=state",
        f"data.kwargs.toml_config_path={task['toml_config']}",
        "data.kwargs.embed_key=null",
        "data.kwargs.output_space=all",
        "data.kwargs.pert_col=condition",
        "data.kwargs.batch_col=cell_type",
        "data.kwargs.cell_type_key=cell_type",
        "data.kwargs.control_pert=ctrl",
        f"data.kwargs.num_workers={args.num_workers}",
        f"training.batch_size={args.batch_size}",
        f"training.max_steps={args.max_steps}",
        f"training.val_freq={args.val_freq}",
        f"training.ckpt_every_n_steps={args.ckpt_every_n_steps}",
        "training.devices=1",
        "training.strategy=auto",
        "training.use_mfu=false",
        "training.wandb_track=false",
        "use_wandb=false",
        "overwrite=false",
        f"output_dir={task_root}",
        f"name={model}",
    ]
    if model == "ptrag":
        overrides.append(f"training.genept_path={args.genept_path}")
    overrides.extend(_model_overrides(model))
    return [python_bin, "-m", "state.__main__", "tx", "train", *overrides]


def _predict_command(python_bin: str, run_dir: Path) -> list[str]:
    # Prediction is deliberately separated from evaluation.  This allows the
    # run to succeed in environments that have cell_eval but not optional GGE,
    # and avoids holding prediction and metric work in memory simultaneously.
    return [
        python_bin,
        "-m",
        "state.__main__",
        "tx",
        "predict",
        "--output-dir",
        str(run_dir),
        "--checkpoint",
        "last.ckpt",
        "--predict-only",
    ]


def _metrics_command(python_bin: str, repo_root: Path, run_dir: Path, source_h5ad: str) -> list[str]:
    return [
        python_bin,
        str(repo_root / "scripts" / "compute_ptrag_metrics.py"),
        "--run-dir",
        str(run_dir),
        "--source-h5ad",
        source_h5ad,
        "--output-dir",
        str(run_dir / "metrics"),
    ]


def _execute_task(
    *,
    task: dict[str, Any],
    model: str,
    args: argparse.Namespace,
    repo_root: Path,
    base_env: dict[str, str],
    prior_entry: dict[str, Any] | None,
    gpu_id: str,
) -> tuple[str, dict[str, Any], bool]:
    """Run one dataset/fold/model task; called by one scheduler worker."""
    key = f"{task['dataset']}/fold_{task['fold']}/{model}"
    task_root, run_dir, log_path = _task_paths(args.output_root, task, model)
    entry = dict(prior_entry or {})
    entry.update({"dataset": task["dataset"], "fold": task["fold"], "model": model})
    entry["run_dir"] = str(run_dir)
    entry["toml_config"] = task["toml_config"]
    entry["gpu_id"] = str(gpu_id)
    env = dict(base_env)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    def save_stage(name: str, command: list[str]) -> bool:
        entry[f"{name}_started_at"] = time.time()
        rc = _run(command, cwd=repo_root, env=env, log_path=log_path)
        entry[f"{name}_returncode"] = rc
        entry[f"{name}_finished_at"] = time.time()
        return rc == 0

    if args.mode in ("train", "all"):
        if args.resume and _training_finished(run_dir):
            entry["train_skipped"] = "final.ckpt exists"
        elif not save_stage(
            "train",
            _train_command(
                python_bin=args.python_bin,
                task=task,
                model=model,
                task_root=task_root,
                args=args,
            ),
        ):
            entry["status"] = "train_failed"
            return key, entry, True

    if args.mode in ("predict", "all"):
        if not _has_checkpoint(run_dir):
            entry["status"] = "predict_skipped_no_checkpoint"
            return key, entry, True
        prediction_dir = run_dir / "eval_last.ckpt"
        if args.resume and (prediction_dir / "adata_pred.h5ad").exists():
            entry["predict_skipped"] = "prediction artifact exists"
        elif not save_stage("predict", _predict_command(args.python_bin, run_dir)):
            entry["status"] = "predict_failed"
            return key, entry, True

    if args.mode in ("metrics", "all"):
        prediction_dir = run_dir / "eval_last.ckpt"
        metrics_path = run_dir / "metrics" / "metrics.json"
        if not (prediction_dir / "adata_pred.h5ad").exists():
            entry["status"] = "metrics_skipped_no_prediction"
            return key, entry, True
        if args.resume and metrics_path.exists():
            entry["metrics_skipped"] = "metrics.json exists"
        elif not save_stage(
            "metrics",
            _metrics_command(args.python_bin, repo_root, run_dir, task["source_h5ad"]),
        ):
            entry["status"] = "metrics_failed"
            return key, entry, True

    entry["status"] = "complete"
    return key, entry, False


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "runs" / "canonical_25_fullgene_setup" / "manifest.json",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "runs" / "canonical_25_fullgene_results",
    )
    parser.add_argument(
        "--status-path",
        type=Path,
        default=None,
        help="Status JSON (default: OUTPUT_ROOT/status.json). Use one per concurrent Slurm task.",
    )
    parser.add_argument("--python-bin", default=sys.executable)
    parser.add_argument("--gpu-id", default=None, help="Compatibility alias for a single GPU.")
    parser.add_argument("--gpu-ids", nargs="+", default=None, help="GPU IDs assigned to concurrent workers.")
    parser.add_argument("--max-parallel", type=int, default=1, help="Maximum number of dataset/fold/model jobs at once.")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--folds", nargs="+", type=int, default=None)
    parser.add_argument("--mode", choices=("train", "predict", "metrics", "all"), default="all")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-steps", type=int, default=50001)
    parser.add_argument("--val-freq", type=int, default=2000)
    parser.add_argument("--ckpt-every-n-steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--in-memory-x",
        action="store_true",
        help="Serve expression rows from a dense in-memory X (sets STATE_IN_MEMORY_X=1); "
        "much faster than per-row h5py reads for small full-gene datasets such as Norman.",
    )
    parser.add_argument(
        "--genept-path",
        default="genept_emb/genept_emb/GenePT_emebdding_v2/GenePT_gene_embedding_ada_text.pickle",
    )
    args = parser.parse_args()
    if args.max_parallel < 1:
        raise ValueError("--max-parallel must be positive")
    gpu_ids = args.gpu_ids or ([args.gpu_id] if args.gpu_id is not None else ["0"])
    gpu_ids = [str(gpu) for gpu in gpu_ids]
    if len(gpu_ids) < args.max_parallel:
        raise ValueError(
            f"--max-parallel={args.max_parallel} requires at least that many --gpu-ids; got {gpu_ids}"
        )

    repo_root = args.repo_root.resolve()
    manifest = _load_manifest(args.manifest)
    tasks = manifest["tasks"]
    if args.datasets:
        allowed = set(args.datasets)
        tasks = [task for task in tasks if task["dataset"] in allowed]
    if args.folds is not None:
        allowed_folds = set(args.folds)
        tasks = [task for task in tasks if task["fold"] in allowed_folds]
    if not tasks:
        raise ValueError("No tasks remain after --datasets/--folds filtering")

    if "ptrag" in args.models:
        genept_path = Path(args.genept_path)
        if not genept_path.is_absolute():
            genept_path = repo_root / genept_path
        if not genept_path.exists():
            raise FileNotFoundError(
                "PT-RAG requires the GenePT pickle, but it was not found at "
                f"{genept_path}. Download it using genept_emb/get_genept_emb.sh "
                "or pass --genept-path PATH."
            )
        args.genept_path = str(genept_path)

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src") + os.pathsep + env.get("PYTHONPATH", "")
    args.output_root.mkdir(parents=True, exist_ok=True)
    if args.in_memory_x:
        env["STATE_IN_MEMORY_X"] = "1"
    env["MPLCONFIGDIR"] = str(args.output_root / "matplotlib")
    env["NUMBA_CACHE_DIR"] = str(args.output_root / "numba_cache")
    env["OMP_NUM_THREADS"] = env.get("OMP_NUM_THREADS", "4")
    env["MKL_NUM_THREADS"] = env.get("MKL_NUM_THREADS", "4")
    env["OPENBLAS_NUM_THREADS"] = env.get("OPENBLAS_NUM_THREADS", "4")
    status_path = args.status_path or (args.output_root / "status.json")
    status_path.parent.mkdir(parents=True, exist_ok=True)
    status: dict[str, Any] = {"started_at": time.time(), "tasks": {}}
    if args.resume and status_path.exists():
        with status_path.open() as handle:
            status = json.load(handle)

    jobs = [(task, model) for task in tasks for model in args.models]
    failures = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_parallel) as executor:
        futures = {
            executor.submit(
                _execute_task,
                task=task,
                model=model,
                args=args,
                repo_root=repo_root,
                base_env=env,
                prior_entry=status.get("tasks", {}).get(f"{task['dataset']}/fold_{task['fold']}/{model}"),
                gpu_id=gpu_ids[index % len(gpu_ids)],
            ): (task, model)
            for index, (task, model) in enumerate(jobs)
        }
        for future in concurrent.futures.as_completed(futures):
            key, entry, failed = future.result()
            status.setdefault("tasks", {})[key] = entry
            failures += int(failed)
            with status_path.open("w") as handle:
                json.dump(status, handle, indent=2)
            print(f"[{entry['status']}] {key} (gpu {entry['gpu_id']})", flush=True)

    status["finished_at"] = time.time()
    status["failures"] = failures
    with status_path.open("w") as handle:
        json.dump(status, handle, indent=2)
    print(f"Tasks: {len(jobs)}; max_parallel: {args.max_parallel}; failures: {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
