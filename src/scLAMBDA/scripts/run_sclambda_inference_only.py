#!/usr/bin/env python3
"""Retry held-out scLAMBDA inference for one already-trained fold.

This script intentionally has no training code.  It requires an existing
checkpoint and a status artifact showing successful training plus failed
inference, then runs only the selected evaluator.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


DEFAULT_RUN_ROOT = Path("/scratch/saigum/scLAMBDA/runs/fivefold_fixed_splits/sclambda_fixed_splits_20260907")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--evaluation-root", type=Path, required=True)
    parser.add_argument("--gpu-id", required=True)
    parser.add_argument("--python-bin", default=sys.executable)
    parser.add_argument("--evaluator", choices=("lowmem", "full"), default="lowmem")
    parser.add_argument("--prediction-batch-size", type=int, default=64)
    parser.add_argument("--prediction-control-cells", type=int, default=0)
    parser.add_argument("--deg-control-cells", type=int, default=1024)
    parser.add_argument("--distribution-sample-size", type=int, default=0)
    return parser.parse_args()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(payload, handle, indent=2, allow_nan=True)
        handle.write("\n")


def main() -> int:
    args = parse_args()
    run_dir = args.run_root / "runs" / args.dataset / f"fold_{args.fold}"
    checkpoint_path = run_dir / "model" / "ckpt.pth"
    status_path = run_dir / "train_inference_status.json"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing trained checkpoint: {checkpoint_path}")
    if not status_path.exists():
        raise FileNotFoundError(f"Missing training/inference status: {status_path}")

    with status_path.open() as handle:
        status = json.load(handle)
    training_status = status.get("training", {}).get("status")
    inference_status = status.get("inference", {}).get("status")
    if training_status not in {"completed", "already_completed"}:
        raise ValueError(
            f"Refusing inference-only retry for {args.dataset} fold {args.fold}: "
            f"training status is {training_status!r}"
        )
    if inference_status != "failed":
        raise ValueError(
            f"Refusing inference-only retry for {args.dataset} fold {args.fold}: "
            f"inference status is {inference_status!r}, expected 'failed'"
        )

    if args.evaluator == "lowmem":
        evaluator_script = Path(__file__).with_name("evaluate_sclambda_fixed_split_test_lowmem.py")
        evaluator_args = [
            "--prediction-batch-size", str(args.prediction_batch_size),
            "--prediction-control-cells", str(args.prediction_control_cells),
            "--deg-control-cells", str(args.deg_control_cells),
            "--distribution-sample-size", str(args.distribution_sample_size),
        ]
    else:
        evaluator_script = Path(__file__).with_name("evaluate_sclambda_fixed_split_test.py")
        evaluator_args = ["--batch-size", str(args.prediction_batch_size)]

    command = [
        args.python_bin,
        str(evaluator_script),
        "--sclambda-root", str(args.run_root),
        "--dataset", args.dataset,
        "--fold", str(args.fold),
        "--output-root", str(args.evaluation_root),
        "--gpu-id", str(args.gpu_id),
        *evaluator_args,
    ]
    retry = {
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "evaluator": args.evaluator,
        "command": command,
        "checkpoint_path": str(checkpoint_path),
        "status": "running",
    }
    status["inference_retry"] = retry
    write_json(status_path, status)
    write_json(run_dir / "inference_only_status.json", retry)
    print("Running inference only: " + " ".join(command), flush=True)

    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
    environment["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    environment["PYTHONUNBUFFERED"] = "1"
    completed = subprocess.run(command, check=False, env=environment)
    retry["returncode"] = completed.returncode
    retry["status"] = "completed" if completed.returncode == 0 else "failed"
    retry["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    status["inference_retry"] = retry
    status["inference"] = {
        **status.get("inference", {}),
        "status": retry["status"],
        "returncode": completed.returncode,
        "retry": retry,
    }
    write_json(status_path, status)
    write_json(run_dir / "inference_only_status.json", retry)
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
