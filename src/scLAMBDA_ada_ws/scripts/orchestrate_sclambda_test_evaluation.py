#!/usr/bin/env python3
"""Run scLAMBDA held-out test evaluation tasks across multiple GPUs."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sclambda-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--python-bin", default=sys.executable)
    parser.add_argument("--gpu-ids", nargs="+", default=["0", "1"])
    parser.add_argument("--max-parallel", type=int, default=2)
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--folds", nargs="+", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--only-failed",
        action="store_true",
        help="When prior evaluation_status.json exists, rerun only tasks previously marked failed.",
    )
    parser.add_argument("--batch-size", type=int, default=256)
    return parser.parse_args()


def load_json(path: Path):
    with path.open() as handle:
        return json.load(handle)


def run_task(args: argparse.Namespace, dataset: str, fold: int, gpu_id: str) -> dict:
    task_name = f"{dataset}_fold_{fold}"
    output_path = args.output_root / "runs" / dataset / f"fold_{fold}" / "sclambda_test_metrics.json"
    log_path = args.output_root / "task_logs" / f"{task_name}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if args.resume and output_path.exists():
        return {"dataset": dataset, "fold": fold, "status": "already_completed", "metrics_path": str(output_path)}

    command = [
        args.python_bin,
        str(Path(__file__).with_name("evaluate_sclambda_fixed_split_test.py")),
        "--sclambda-root",
        str(args.sclambda_root),
        "--dataset",
        dataset,
        "--fold",
        str(fold),
        "--output-root",
        str(args.output_root),
        "--gpu-id",
        str(gpu_id),
        "--batch-size",
        str(args.batch_size),
    ]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env.setdefault("OMP_NUM_THREADS", "16")
    env.setdefault("MKL_NUM_THREADS", "16")
    env.setdefault("WANDB_MODE", "disabled")
    with log_path.open("w") as log_handle:
        completed = subprocess.run(
            command,
            cwd=str(Path(__file__).resolve().parents[1]),
            env=env,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            check=False,
        )
    result = {
        "dataset": dataset,
        "fold": fold,
        "status": "completed" if completed.returncode == 0 else "failed",
        "returncode": completed.returncode,
        "metrics_path": str(output_path),
        "log_path": str(log_path),
        "gpu_id": str(gpu_id),
    }
    if completed.returncode != 0:
        result["error_tail"] = log_path.read_text(errors="replace")[-3000:]
    return result


def main() -> int:
    args = parse_args()
    if not args.gpu_ids:
        raise ValueError("At least one GPU id is required")
    args.max_parallel = min(args.max_parallel, len(args.gpu_ids))
    manifest = load_json(args.sclambda_root / "generated_task_manifest.json")
    tasks = manifest if isinstance(manifest, list) else manifest.get("tasks", [])
    prior_status_path = args.output_root / "evaluation_status.json"
    prior_status = load_json(prior_status_path) if args.only_failed and prior_status_path.exists() else []
    prior_by_key = {(row.get("dataset"), int(row.get("fold"))): row for row in prior_status}
    wanted_datasets = set(args.datasets) if args.datasets else None
    wanted_folds = set(args.folds) if args.folds is not None else None
    task_pairs = []
    skipped = []
    for task in tasks:
        dataset = str(task["dataset"])
        fold = int(task["fold"])
        if wanted_datasets is not None and dataset not in wanted_datasets:
            continue
        if wanted_folds is not None and fold not in wanted_folds:
            continue
        if args.only_failed and prior_by_key.get((dataset, fold), {}).get("status") != "failed":
            continue
        checkpoint = args.sclambda_root / "runs" / dataset / f"fold_{fold}" / "model" / "ckpt.pth"
        if not checkpoint.exists():
            skipped.append(
                {
                    "dataset": dataset,
                    "fold": fold,
                    "status": "skipped_missing_checkpoint",
                    "checkpoint_path": str(checkpoint),
                }
            )
        else:
            task_pairs.append((dataset, fold))

    results = []
    with ThreadPoolExecutor(max_workers=args.max_parallel) as executor:
        futures = {
            executor.submit(run_task, args, dataset, fold, args.gpu_ids[index % len(args.gpu_ids)]): (dataset, fold)
            for index, (dataset, fold) in enumerate(task_pairs)
        }
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(f"[{result['status']}] {result['dataset']} fold {result['fold']}", flush=True)

    results.extend(skipped)
    if args.only_failed:
        merged = dict(prior_by_key)
        for row in results:
            merged[(row["dataset"], int(row["fold"]))] = row
        results = list(merged.values())
    results.sort(key=lambda row: (row["dataset"], int(row["fold"])))
    args.output_root.mkdir(parents=True, exist_ok=True)
    with (args.output_root / "evaluation_status.json").open("w") as handle:
        json.dump(results, handle, indent=2)
        handle.write("\n")
    failed = [row for row in results if row["status"] not in {"completed", "already_completed"}]
    print(f"Evaluation tasks: {len(results)}; failed/skipped: {len(failed)}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
