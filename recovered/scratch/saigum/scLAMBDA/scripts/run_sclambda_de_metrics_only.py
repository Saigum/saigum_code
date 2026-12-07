#!/usr/bin/env python3
# RECOVERED from codex transcript /home2/saigum/.codex/sessions/2026/09/07/rollout-2026-09-07T15-48-57-01a07b60-d0ee-7cc0-b70f-ae74be5f096d.jsonl ; original path /scratch/saigum/scLAMBDA/scripts/run_sclambda_de_metrics_only.py (gnode071/gnode075 /scratch/saigum); replayed patches: add@2026-09-13T15:40:19, update@2026-09-13T15:42:56
"""Launch serial one-GPU scLAMBDA DE-only evaluations.

This is the non-Slurm counterpart to
``job_launch/sclambda_de_metrics_only_1gpu_8gb.sbatch``. It launches one
existing-checkpoint evaluation at a time and continues after individual fold
failures. The evaluator updates only the three missing DE fields in each
existing ``sclambda_test_metrics.json``.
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


DEFAULT_SCLAMBDA_ROOT = Path("/scratch/saigum/scLAMBDA")
DEFAULT_RUN_ROOT = DEFAULT_SCLAMBDA_ROOT / "runs/fivefold_fixed_splits/sclambda_fixed_splits_20260907"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sclambda-root", type=Path, default=DEFAULT_SCLAMBDA_ROOT)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--evaluation-root", type=Path, default=None)
    parser.add_argument(
        "--python-bin",
        default=sys.executable,
        help="Python executable used for child evaluations; defaults to this interpreter.",
    )
    parser.add_argument("--gpu-id", default="0")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["adamson", "replogle_k562_essential", "replogle_rpe1_essential"],
    )
    parser.add_argument("--folds", nargs="+", type=int, default=list(range(5)))
    parser.add_argument("--prediction-batch-size", type=int, default=16)
    parser.add_argument(
        "--prediction-control-cells",
        type=int,
        default=0,
        help="Controls used for prediction; 0 uses all controls.",
    )
    parser.add_argument("--continue-on-error", action="store_true", default=True)
    parser.add_argument("--stop-on-error", action="store_true")
    return parser.parse_args()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w") as handle:
        json.dump(payload, handle, indent=2, allow_nan=True)
        handle.write("\n")
    os.replace(temporary, path)


def main() -> int:
    args = parse_args()
    if args.stop_on_error:
        args.continue_on_error = False
    if args.prediction_batch_size < 1 or args.prediction_control_cells < 0:
        raise ValueError("prediction-batch-size must be positive and control-cell limit cannot be negative")

    sclambda_root = args.sclambda_root.resolve()
    run_root = args.run_root.resolve()
    evaluation_root = (args.evaluation_root or run_root / "evaluation").resolve()
    task_log_root = evaluation_root / "task_logs"
    task_log_root.mkdir(parents=True, exist_ok=True)
    launcher_log = run_root / "slurm_logs" / "de-only-python-launcher.log"
    launcher_log.parent.mkdir(parents=True, exist_ok=True)
    status_path = evaluation_root / "de_only_status.json"

    environment = os.environ.copy()
    environment.update(
        {
            "CUDA_VISIBLE_DEVICES": str(args.gpu_id),
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "PYTHONUNBUFFERED": "1",
            "WANDB_MODE": "disabled",
            "WANDB_DISABLED": "true",
            "OMP_NUM_THREADS": environment.get("OMP_NUM_THREADS", "8"),
            "MKL_NUM_THREADS": environment.get("MKL_NUM_THREADS", "8"),
            "OPENBLAS_NUM_THREADS": environment.get("OPENBLAS_NUM_THREADS", "8"),
            "NUMEXPR_NUM_THREADS": environment.get("NUMEXPR_NUM_THREADS", "8"),
            "NUMBA_CACHE_DIR": environment.get(
                "NUMBA_CACHE_DIR",
                str(evaluation_root / "numba_cache"),
            ),
        }
    )
    Path(environment["NUMBA_CACHE_DIR"]).mkdir(parents=True, exist_ok=True)

    tasks = [(dataset, fold) for dataset in args.datasets for fold in args.folds]
    results: list[dict[str, Any]] = []

    def log(message: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}\n"
        with launcher_log.open("a") as handle:
            handle.write(line)
        print(line, end="", flush=True)

    for dataset, fold in tasks:
        task_log = task_log_root / f"de_only_{dataset}_fold_{fold}.log"
        command = [
            args.python_bin,
            str(sclambda_root / "scripts/evaluate_sclambda_de_metrics_only.py"),
            "--sclambda-root", str(run_root),
            "--dataset", dataset,
            "--fold", str(fold),
            "--output-root", str(evaluation_root),
            "--gpu-id", str(args.gpu_id),
            "--prediction-batch-size", str(args.prediction_batch_size),
            "--prediction-control-cells", str(args.prediction_control_cells),
        ]
        log(f"Starting {dataset} fold {fold} on GPU {args.gpu_id}")
        started = time.time()
        with task_log.open("w") as handle:
            completed = subprocess.run(
                command,
                cwd=str(sclambda_root),
                env=environment,
                stdout=handle,
                stderr=subprocess.STDOUT,
                check=False,
            )
        result: dict[str, Any] = {
            "dataset": dataset,
            "fold": fold,
            "status": "completed" if completed.returncode == 0 else "failed",
            "returncode": completed.returncode,
            "duration_seconds": round(time.time() - started, 3),
            "gpu_id": str(args.gpu_id),
            "task_log": str(task_log),
            "metrics_path": str(
                evaluation_root / "runs" / dataset / f"fold_{fold}" / "sclambda_test_metrics.json"
            ),
        }
        if completed.returncode != 0:
            result["error_tail"] = task_log.read_text(errors="replace")[-4000:]
        results.append(result)
        write_json(status_path, results)
        log(f"Finished {dataset} fold {fold}: {result['status']} rc={completed.returncode}")
        if completed.returncode != 0 and not args.continue_on_error:
            break

    failed = [row for row in results if row["status"] != "completed"]
    summary = {
        "total_tasks": len(tasks),
        "completed_tasks": len(results) - len(failed),
        "failed_tasks": len(failed),
        "status_path": str(status_path),
        "launcher_log": str(launcher_log),
    }
    write_json(evaluation_root / "de_only_summary.json", {"summary": summary, "tasks": results})
    log(f"DE-only launcher finished: {summary}")
    return 1 if failed or len(results) != len(tasks) else 0


if __name__ == "__main__":
    raise SystemExit(main())
