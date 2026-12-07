#!/usr/bin/env python3
"""Run one scLAMBDA training task and best-effort held-out inference.

Training is authoritative: a training failure returns non-zero.  Inference is
best effort and is recorded separately, so an evaluator failure cannot prevent
the parent scheduler from starting the next training task.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--fold", required=True, type=int)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--split-path", type=Path, required=True)
    parser.add_argument("--gene-embeddings", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sclambda-root", type=Path, required=True)
    parser.add_argument("--evaluation-root", type=Path, required=True)
    parser.add_argument("--python-bin", default=sys.executable)
    parser.add_argument(
        "--inference-script",
        type=Path,
        default=Path(__file__).with_name("evaluate_sclambda_fixed_split_test.py"),
    )
    parser.add_argument("--inference-batch-size", type=int, default=256)
    parser.add_argument(
        "--inference-timeout-minutes",
        type=float,
        default=0.0,
        help="Abort a stuck inference after this many minutes; 0 disables the timeout.",
    )
    parser.add_argument("--skip-inference", action="store_true")
    parser.add_argument("--force-rerun-training", action="store_true")
    return parser.parse_args()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(payload, handle, indent=2, allow_nan=True)
        handle.write("\n")


def status_path(output_dir: Path) -> Path:
    return output_dir / "train_inference_status.json"


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    status: dict[str, Any] = {
        "dataset": args.dataset,
        "fold": args.fold,
        "output_dir": str(args.output_dir),
        "training": {"status": "pending"},
        "inference": {"status": "pending"},
    }

    def persist() -> None:
        write_json(status_path(args.output_dir), status)

    checkpoint = args.output_dir / "model" / "ckpt.pth"
    train_script = Path(__file__).with_name("run_sclambda_fixed_split.py")
    if checkpoint.exists() and not args.force_rerun_training:
        status["training"] = {
            "status": "already_completed",
            "checkpoint": str(checkpoint),
        }
        print(f"Checkpoint already exists; skipping training: {checkpoint}", flush=True)
    else:
        train_command = [
            args.python_bin,
            str(train_script),
            "--dataset", args.dataset,
            "--fold", str(args.fold),
            "--data-path", str(args.data_path),
            "--split-path", str(args.split_path),
            "--gene-embeddings", str(args.gene_embeddings),
            "--output-dir", str(args.output_dir),
        ]
        status["training"] = {
            "status": "running",
            "command": train_command,
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        persist()
        print("Starting training: " + " ".join(train_command), flush=True)
        completed = subprocess.run(train_command, check=False)
        status["training"].update(
            status="completed" if completed.returncode == 0 else "failed",
            returncode=completed.returncode,
            finished_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        )
        persist()
        if completed.returncode != 0:
            status["inference"] = {"status": "not_started", "reason": "training_failed"}
            persist()
            print(
                f"Training failed for {args.dataset} fold {args.fold}; inference was not started.",
                flush=True,
            )
            return completed.returncode
        if not checkpoint.exists():
            status["training"].update(status="failed", reason="checkpoint_missing")
            status["inference"] = {"status": "not_started", "reason": "checkpoint_missing"}
            persist()
            print(f"Training returned success but checkpoint is missing: {checkpoint}", flush=True)
            return 1

    if args.skip_inference:
        status["inference"] = {"status": "skipped", "reason": "--skip-inference"}
        persist()
        return 0

    evaluation_output = args.evaluation_root / "runs" / args.dataset / f"fold_{args.fold}"
    inference_command = [
        args.python_bin,
        str(args.inference_script),
        "--sclambda-root", str(args.sclambda_root),
        "--dataset", args.dataset,
        "--fold", str(args.fold),
        "--output-root", str(args.evaluation_root),
        "--batch-size", str(args.inference_batch_size),
    ]
    status["inference"] = {
        "status": "running",
        "command": inference_command,
        "output_dir": str(evaluation_output),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    persist()
    print("Starting best-effort inference: " + " ".join(inference_command), flush=True)
    timeout = None if args.inference_timeout_minutes <= 0 else args.inference_timeout_minutes * 60
    try:
        completed = subprocess.run(inference_command, check=False, timeout=timeout)
        inference_status = "completed" if completed.returncode == 0 else "failed"
        status["inference"].update(status=inference_status, returncode=completed.returncode)
    except subprocess.TimeoutExpired:
        status["inference"].update(status="failed", reason="timeout")
    except OSError as error:
        status["inference"].update(status="failed", reason=f"{type(error).__name__}: {error}")
    status["inference"]["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    persist()

    if status["inference"]["status"] == "completed":
        print(f"Inference completed for {args.dataset} fold {args.fold}.", flush=True)
    else:
        print(
            f"Inference failed for {args.dataset} fold {args.fold}; training remains successful "
            "and the scheduler will continue.",
            flush=True,
        )
    # Inference failures are deliberately non-fatal to the training queue.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
