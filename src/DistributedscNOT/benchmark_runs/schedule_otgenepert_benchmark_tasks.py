from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmark_runs.otgenepert_benchmark_common import (
    DATASET_SPECS,
    DEFAULT_PYTHON,
    load_yaml,
    prepare_config,
)


LARGE_DATASET_PREFIXES = ("replogle_",)


def dataset_resources(
    dataset_name: str,
    *,
    small_cpus: int,
    large_cpus: int,
    small_mem_gb: int,
    large_mem_gb: int,
) -> tuple[int, int]:
    if dataset_name.startswith(LARGE_DATASET_PREFIXES):
        return large_cpus, large_mem_gb
    return small_cpus, small_mem_gb


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as handle:
        fieldnames = list(rows[0].keys()) if rows else []
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if fieldnames:
            writer.writeheader()
            writer.writerows(rows)


def write_sbatch_script(
    *,
    path: Path,
    job_name: str,
    log_dir: Path,
    partition: str | None,
    nodelist: str | None,
    time_limit: str,
    cpus_per_task: int,
    mem_gb: int,
    gpus_per_task: int,
    python_exe: Path,
    config_path: Path,
) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        "#!/bin/bash",
        f"#SBATCH --job-name={job_name}",
        f"#SBATCH --output={log_dir / '%x_%j.out'}",
        f"#SBATCH --error={log_dir / '%x_%j.err'}",
        f"#SBATCH --time={time_limit}",
        f"#SBATCH --cpus-per-task={cpus_per_task}",
        f"#SBATCH --mem={mem_gb}G",
        f"#SBATCH --gres=gpu:{gpus_per_task}",
    ]
    if partition:
        lines.append(f"#SBATCH --partition={partition}")
    if nodelist:
        lines.append(f"#SBATCH --nodelist={nodelist}")
    lines.extend(
        [
            "",
            "set -euo pipefail",
            f"cd {REPO_ROOT}",
            f"CONFIG_PATH={config_path}",
            "echo \"[$(date)] host=$(hostname) job=$SLURM_JOB_ID config=$CONFIG_PATH\"",
            f"CUDA_VISIBLE_DEVICES=${{CUDA_VISIBLE_DEVICES:-0}} WANDB_MODE=disabled WANDB_DISABLED=true {python_exe} -u main.py --config_path \"$CONFIG_PATH\"",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    path.chmod(0o755)


def main() -> None:
    parser = argparse.ArgumentParser(description="Schedule task-level OTGenePert vs retrieval benchmark jobs: one job per dataset/fold/model.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=sorted(DATASET_SPECS.keys()),
        choices=sorted(DATASET_SPECS.keys()),
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["baseline", "retrieval"],
        choices=["baseline", "retrieval"],
    )
    parser.add_argument(
        "--output-root",
        default=str(REPO_ROOT / "benchmark_runs" / "retrieval_otgenepert_task_benchmark"),
    )
    parser.add_argument(
        "--launch-root",
        default="/home2/saigum/DistributedscNOT/job_launch",
    )
    parser.add_argument("--python-exe", default=str(DEFAULT_PYTHON))
    parser.add_argument("--partition", default=None)
    parser.add_argument("--nodelist", default="gnode075")
    parser.add_argument("--time-limit", default="5:00:00")
    parser.add_argument("--small-cpus", type=int, default=8)
    parser.add_argument("--large-cpus", type=int, default=36)
    parser.add_argument("--small-mem-gb", type=int, default=30)
    parser.add_argument("--large-mem-gb", type=int, default=192)
    parser.add_argument("--gpus-per-task", type=int, default=1)
    parser.add_argument("--submit", action="store_true", help="Submit generated sbatch scripts immediately.")
    args = parser.parse_args()

    output_root = Path(args.output_root).resolve()
    launch_root = Path(args.launch_root)
    python_exe = Path(args.python_exe)

    task_rows: list[dict[str, object]] = []
    submit_lines = [
        "#!/bin/bash",
        "set -euo pipefail",
        "",
        f"mkdir -p {launch_root / 'logs_retrieval_otgenepert_benchmark'}",
        f"cd {REPO_ROOT}",
        "",
    ]
    selected_datasets = " ".join(list(dict.fromkeys(args.datasets)))
    selected_models = " ".join(list(dict.fromkeys(args.models)))

    for dataset_name in list(dict.fromkeys(args.datasets)):
        spec = DATASET_SPECS[dataset_name]
        cpus_per_task, mem_gb = dataset_resources(
            dataset_name,
            small_cpus=args.small_cpus,
            large_cpus=args.large_cpus,
            small_mem_gb=args.small_mem_gb,
            large_mem_gb=args.large_mem_gb,
        )

        template_map = {
            "baseline": REPO_ROOT / spec.baseline_config,
            "retrieval": REPO_ROOT / spec.retrieval_config,
        }

        for fold_idx in range(5):
            split_path = output_root / "splits" / dataset_name / f"fold_{fold_idx}.json"
            if not split_path.exists():
                raise FileNotFoundError(
                    f"Missing split file {split_path}. Run generate_otgenepert_benchmark_splits.py first."
                )

            for model_name in list(dict.fromkeys(args.models)):
                config_path = output_root / "generated_configs" / dataset_name / model_name / f"fold_{fold_idx}.yaml"
                run_output_dir = output_root / "runs" / dataset_name / model_name / f"fold_{fold_idx}"
                prepare_config(
                    template_path=template_map[model_name],
                    output_path=config_path,
                    split_json_path=split_path,
                    output_dir=run_output_dir,
                    run_name=f"{dataset_name}_{model_name}_fold_{fold_idx}",
                    filter_single_gene_only=spec.filter_single_gene_only,
                )

                sbatch_path = launch_root / "sbatch_retrieval_otgenepert_benchmark" / f"{dataset_name}_{model_name}_fold_{fold_idx}.sbatch"
                log_dir = launch_root / "logs_retrieval_otgenepert_benchmark" / dataset_name / model_name / f"fold_{fold_idx}"
                write_sbatch_script(
                    path=sbatch_path,
                    job_name=f"{dataset_name[:10]}_{model_name[:5]}_f{fold_idx}",
                    log_dir=log_dir,
                    partition=args.partition,
                    nodelist=args.nodelist,
                    time_limit=args.time_limit,
                    cpus_per_task=cpus_per_task,
                    mem_gb=mem_gb,
                    gpus_per_task=args.gpus_per_task,
                    python_exe=python_exe,
                    config_path=config_path,
                )
                submit_lines.append(f"sbatch {sbatch_path}")
                task_rows.append(
                    {
                        "dataset": dataset_name,
                        "model": model_name,
                        "fold": fold_idx,
                        "split_json_path": str(split_path),
                        "config_path": str(config_path),
                        "sbatch_path": str(sbatch_path),
                        "run_output_dir": str(run_output_dir),
                        "cpus_per_task": cpus_per_task,
                        "mem_gb": mem_gb,
                    }
                )

    submit_script_path = launch_root / "submit_retrieval_otgenepert_benchmark_tasks.sh"
    submit_script_path.parent.mkdir(parents=True, exist_ok=True)
    submit_script_path.write_text("\n".join(submit_lines) + "\n")
    submit_script_path.chmod(0o755)

    collect_script_path = launch_root / "collect_retrieval_otgenepert_benchmark_metrics.sh"
    collect_lines = [
        "#!/bin/bash",
        "set -euo pipefail",
        f"mkdir -p {launch_root / 'logs_retrieval_otgenepert_benchmark'}",
        f"cd {REPO_ROOT}",
        f"{python_exe} benchmark_runs/collect_otgenepert_benchmark_metrics.py --output-root {output_root} --log-root {launch_root / 'logs_retrieval_otgenepert_benchmark'} --datasets {selected_datasets} --models {selected_models}",
    ]
    collect_script_path.write_text("\n".join(collect_lines) + "\n")
    collect_script_path.chmod(0o755)

    write_csv(output_root / "task_manifest.csv", task_rows)

    if args.submit:
        subprocess.run(["bash", str(submit_script_path)], check=True)


if __name__ == "__main__":
    main()
