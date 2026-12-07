#!/usr/bin/env python3
"""Run the low-memory scLAMBDA held-out evaluator serially."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sclambda-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--python-bin", default=sys.executable)
    parser.add_argument("--gpu-id", default="0")
    parser.add_argument("--prediction-batch-size", type=int, default=64)
    parser.add_argument("--prediction-control-cells", type=int, default=0, help="0 uses all controls for predictions.")
    parser.add_argument("--deg-control-cells", type=int, default=1024, help="Controls used for DEG ranking; 0 uses all controls.")
    parser.add_argument("--max-control-cells", type=int, default=None, help="Deprecated alias for --deg-control-cells.")
    parser.add_argument("--distribution-sample-size", type=int, default=0, help="0 evaluates distribution metrics on the full set.")
    parser.add_argument("--distribution-only", action="store_true", help="Only recompute distribution distance metrics.")
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--folds", nargs="+", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--only-failed", action="store_true")
    parser.add_argument(
        "--prior-status",
        type=Path,
        default=None,
        help="Status JSON used to select failed tasks; defaults to output-root/evaluation_status.json.",
    )
    args = parser.parse_args()
    if args.max_control_cells is not None:
        args.deg_control_cells = args.max_control_cells
    return args


def load_json(path: Path):
    with path.open() as handle:
        return json.load(handle)


def run_task(args: argparse.Namespace, dataset: str, fold: int) -> dict:
    output_path = args.output_root / "runs" / dataset / f"fold_{fold}" / "sclambda_test_metrics.json"
    log_path = args.output_root / "task_logs" / f"{dataset}_fold_{fold}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if args.resume and output_path.exists():
        return {"dataset": dataset, "fold": fold, "status": "already_completed", "metrics_path": str(output_path)}
    command = [
        args.python_bin,
        str(Path(__file__).with_name("evaluate_sclambda_fixed_split_test_lowmem.py")),
        "--sclambda-root", str(args.sclambda_root),
        "--dataset", dataset,
        "--fold", str(fold),
        "--output-root", str(args.output_root),
        "--gpu-id", str(args.gpu_id),
        "--prediction-batch-size", str(args.prediction_batch_size),
        "--prediction-control-cells", str(args.prediction_control_cells),
        "--deg-control-cells", str(args.deg_control_cells),
        "--distribution-sample-size", str(args.distribution_sample_size),
    ]
    if args.distribution_only:
        command.append("--distribution-only")
    env = os.environ.copy()
    env.update({
        "CUDA_VISIBLE_DEVICES": str(args.gpu_id),
        "OMP_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
        "OPENBLAS_NUM_THREADS": "4",
        "NUMEXPR_NUM_THREADS": "4",
        "NUMBA_CACHE_DIR": str(args.output_root / "numba_cache"),
        "WANDB_MODE": "disabled",
    })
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
        "gpu_id": str(args.gpu_id),
    }
    if completed.returncode != 0:
        result["error_tail"] = log_path.read_text(errors="replace")[-3000:]
    return result


def main() -> int:
    args = parse_args()
    manifest = load_json(args.sclambda_root / "generated_task_manifest.json")
    tasks = manifest if isinstance(manifest, list) else manifest.get("tasks", [])
    prior_path = args.prior_status or (args.output_root / "evaluation_status.json")
    prior = load_json(prior_path) if prior_path.exists() else []
    prior_by_key = {(row.get("dataset"), int(row.get("fold"))): row for row in prior}
    wanted_datasets = set(args.datasets) if args.datasets else None
    wanted_folds = set(args.folds) if args.folds is not None else None
    selected = []
    statuses = {}
    for task in tasks:
        dataset = str(task["dataset"])
        fold = int(task["fold"])
        key = (dataset, fold)
        if wanted_datasets is not None and dataset not in wanted_datasets:
            continue
        if wanted_folds is not None and fold not in wanted_folds:
            continue
        if args.only_failed and prior_by_key.get(key, {}).get("status") != "failed":
            statuses[key] = prior_by_key[key] if key in prior_by_key else {"dataset": dataset, "fold": fold, "status": "not_selected"}
            continue
        checkpoint = args.sclambda_root / "runs" / dataset / f"fold_{fold}" / "model" / "ckpt.pth"
        if not checkpoint.exists():
            statuses[key] = {"dataset": dataset, "fold": fold, "status": "skipped_missing_checkpoint", "checkpoint_path": str(checkpoint)}
        else:
            selected.append((dataset, fold))

    for dataset, fold in selected:
        result = run_task(args, dataset, fold)
        statuses[(dataset, fold)] = result
        print(f"[{result['status']}] {dataset} fold {fold}", flush=True)

    if args.only_failed:
        for key, row in prior_by_key.items():
            statuses.setdefault(key, row)
    results = sorted(statuses.values(), key=lambda row: (str(row.get("dataset")), int(row.get("fold", 0))))
    args.output_root.mkdir(parents=True, exist_ok=True)
    with (args.output_root / "evaluation_status.json").open("w") as handle:
        json.dump(results, handle, indent=2)
        handle.write("\n")
    failed = [row for row in results if row.get("status") not in {"completed", "already_completed", "not_selected"}]
    print(f"Evaluation tasks: {len(results)}; failed/skipped: {len(failed)}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
