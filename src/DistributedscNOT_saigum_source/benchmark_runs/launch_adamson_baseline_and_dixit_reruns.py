from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path


REPO_ROOT = Path("/scratch/saigum/DistributedscNOT")
ADAMSON_SBATCH = REPO_ROOT / "benchmark_runs" / "run_adamson_baseline_two_at_once.sbatch"
DIXIT_SBATCH = REPO_ROOT / "benchmark_runs" / "run_dixit_full_two_at_once.sbatch"


def submit_sbatch(script_path: Path) -> tuple[int, str]:
    result = subprocess.run(
        ["sbatch", str(script_path)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    output = (result.stdout or result.stderr).strip()
    if result.returncode != 0:
        raise RuntimeError(f"sbatch failed for {script_path}:\n{output}")
    match = re.search(r"Submitted batch job (\\d+)", output)
    job_id = int(match.group(1)) if match else -1
    return job_id, output


def main() -> None:
    parser = argparse.ArgumentParser(description="Submit the Adamson baseline rerun and Dixit full rerun sbatch jobs.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=["adamson", "dixit"],
        default=["adamson", "dixit"],
        help="Which rerun jobs to submit.",
    )
    args = parser.parse_args()

    submit_map = {
        "adamson": ADAMSON_SBATCH,
        "dixit": DIXIT_SBATCH,
    }

    for dataset in args.datasets:
        script_path = submit_map[dataset]
        job_id, output = submit_sbatch(script_path)
        print(f"[submit] dataset={dataset} job_id={job_id} script={script_path}")
        print(output)


if __name__ == "__main__":
    main()
