from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path


REPO_ROOT = Path("/scratch/saigum/DistributedscNOT")
DEFAULT_PYTHON = Path("/home2/saigum/envs/gts/bin/python")
ADAMSON_RUNNER = REPO_ROOT / "benchmark_runs" / "run_adamson_baseline_two_at_once.py"
DIXIT_RUNNER = REPO_ROOT / "benchmark_runs" / "run_dixit_full_two_at_once.py"


@dataclass
class ManagedRun:
    name: str
    cmd: list[str]
    log_path: Path
    process: subprocess.Popen[str] | None = None


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def terminate_process_group(process: subprocess.Popen[str]) -> None:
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


def build_runs(args: argparse.Namespace) -> list[ManagedRun]:
    runs: list[ManagedRun] = []
    log_root = REPO_ROOT / "benchmark_runs" / "local_launch_logs"
    ensure_dir(log_root)

    if "adamson" in args.datasets:
        runs.append(
            ManagedRun(
                name="adamson",
                cmd=[
                    str(DEFAULT_PYTHON),
                    str(ADAMSON_RUNNER),
                    "--run-name",
                    args.adamson_run_name,
                    "--gpu-ids",
                    *[str(gpu) for gpu in args.adamson_gpu_ids],
                    "--poll-seconds",
                    str(args.poll_seconds),
                    "--per-task-timeout-hours",
                    str(args.per_task_timeout_hours),
                ],
                log_path=log_root / f"{args.adamson_run_name}.log",
            )
        )

    if "dixit" in args.datasets:
        runs.append(
            ManagedRun(
                name="dixit",
                cmd=[
                    str(DEFAULT_PYTHON),
                    str(DIXIT_RUNNER),
                    "--run-name",
                    args.dixit_run_name,
                    "--gpu-ids",
                    *[str(gpu) for gpu in args.dixit_gpu_ids],
                    "--poll-seconds",
                    str(args.poll_seconds),
                    "--per-task-timeout-hours",
                    str(args.per_task_timeout_hours),
                ],
                log_path=log_root / f"{args.dixit_run_name}.log",
            )
        )

    return runs


def start_run(run: ManagedRun) -> None:
    handle = open(run.log_path, "w")
    run.process = subprocess.Popen(
        run.cmd,
        cwd=REPO_ROOT,
        stdout=handle,
        stderr=subprocess.STDOUT,
        text=True,
        preexec_fn=os.setsid,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Adamson baseline rerun and Dixit full rerun directly in this interactive session."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=["adamson", "dixit"],
        default=["adamson", "dixit"],
    )
    parser.add_argument("--adamson-run-name", default="adamson_baseline_two_at_once_rerun_local")
    parser.add_argument("--dixit-run-name", default="dixit_full_two_at_once_rerun_local")
    parser.add_argument("--adamson-gpu-ids", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--dixit-gpu-ids", nargs="+", type=int, default=[2, 3])
    parser.add_argument("--poll-seconds", type=int, default=30)
    parser.add_argument("--per-task-timeout-hours", type=float, default=5.0)
    args = parser.parse_args()

    runs = build_runs(args)
    if not runs:
        raise ValueError("No datasets selected.")

    for run in runs:
        start_run(run)
        print(f"[launch] name={run.name} pid={run.process.pid} log={run.log_path}", flush=True)
        print(f"[launch] cmd={' '.join(run.cmd)}", flush=True)

    try:
        active = list(runs)
        while active:
            for run in list(active):
                assert run.process is not None
                returncode = run.process.poll()
                if returncode is None:
                    continue
                print(f"[done] name={run.name} returncode={returncode} log={run.log_path}", flush=True)
                active.remove(run)
            if active:
                time.sleep(args.poll_seconds)
    except KeyboardInterrupt:
        print("[interrupt] terminating active runs", flush=True)
        for run in runs:
            if run.process is not None and run.process.poll() is None:
                terminate_process_group(run.process)
        raise

    failed = [run for run in runs if run.process is not None and run.process.returncode != 0]
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
