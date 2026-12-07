from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmark_runs.otgenepert_benchmark_common import DATASET_SPECS, prepare_config, read_json, write_json

REPO_ROOT = Path("/scratch/saigum/DistributedscNOT")
DEFAULT_PYTHON = Path("/home2/saigum/envs/gts/bin/python")
NODE_LOCAL_ORCHESTRATOR = Path("/home2/saigum/DistributedscNOT/job_launch/run_retrieval_vs_otgenepert_node_local.py")
COLLECTOR = REPO_ROOT / "benchmark_runs" / "collect_otgenepert_benchmark_metrics.py"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "benchmark_runs" / "retrieval_otgenepert_task_benchmark"
DEFAULT_STATE_DIR = DEFAULT_OUTPUT_ROOT / "node_local_orchestrator_adamson_norman_dixit"
DEFAULT_LOG_ROOT = DEFAULT_OUTPUT_ROOT / "collected_metrics_adamson_norman_dixit"
DATASETS = ["adamson", "norman", "dixit"]
MODELS = ["baseline", "retrieval"]


def run_command(cmd: list[str]) -> int:
    print(f"[runner] executing: {' '.join(str(part) for part in cmd)}", flush=True)
    process = subprocess.run(cmd, cwd=REPO_ROOT)
    return int(process.returncode)


def write_manifest(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as handle:
        fieldnames = list(rows[0].keys()) if rows else []
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if fieldnames:
            writer.writeheader()
            writer.writerows(rows)


def prepare_fresh_run_root(*, fresh_root: Path, source_root: Path) -> Path:
    manifest_rows: list[dict[str, object]] = []
    for dataset_name in DATASETS:
        spec = DATASET_SPECS[dataset_name]
        template_map = {
            "baseline": REPO_ROOT / spec.baseline_config,
            "retrieval": REPO_ROOT / spec.retrieval_config,
        }
        for fold_idx in range(5):
            source_split = source_root / "splits" / dataset_name / f"fold_{fold_idx}.json"
            if not source_split.exists():
                raise FileNotFoundError(f"Missing source split file: {source_split}")
            split_payload = read_json(source_split)
            fresh_split = fresh_root / "splits" / dataset_name / f"fold_{fold_idx}.json"
            write_json(fresh_split, split_payload)

            for model_name in MODELS:
                config_path = fresh_root / "generated_configs" / dataset_name / model_name / f"fold_{fold_idx}.yaml"
                run_output_dir = fresh_root / "runs" / dataset_name / model_name / f"fold_{fold_idx}"
                prepare_config(
                    template_path=template_map[model_name],
                    output_path=config_path,
                    split_json_path=fresh_split,
                    output_dir=run_output_dir,
                    run_name=f"{dataset_name}_{model_name}_fold_{fold_idx}",
                    filter_single_gene_only=spec.filter_single_gene_only,
                )
                manifest_rows.append(
                    {
                        "dataset": dataset_name,
                        "model": model_name,
                        "fold": fold_idx,
                        "split_json_path": str(fresh_split),
                        "config_path": str(config_path),
                        "run_output_dir": str(run_output_dir),
                        "cpus_per_task": 8,
                        "mem_gb": 30,
                    }
                )

    # overwrite resource fields for large datasets
    for row in manifest_rows:
        if str(row["dataset"]).startswith("replogle_"):
            row["cpus_per_task"] = 36
            row["mem_gb"] = 192

    manifest_path = fresh_root / "task_manifest.csv"
    write_manifest(manifest_path, manifest_rows)
    write_json(fresh_root / "task_manifest.json", manifest_rows)
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run fivefold OTGenePert baseline and retrieval tasks for adamson, norman, and dixit using the node-local orchestrator."
    )
    parser.add_argument("--python-exe", default=str(DEFAULT_PYTHON))
    parser.add_argument("--manifest-path", default=str(DEFAULT_OUTPUT_ROOT / "task_manifest.csv"))
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--state-dir", default=str(DEFAULT_STATE_DIR))
    parser.add_argument("--log-root", default=str(DEFAULT_LOG_ROOT))
    parser.add_argument(
        "--fresh-run-name",
        default=None,
        help="Create a fresh rerun root under benchmark_runs/fivefold_reruns/<name> using the same existing splits but new configs/output dirs.",
    )
    parser.add_argument("--gpu-ids", nargs="+", type=int, default=[0, 1, 2, 3])
    parser.add_argument("--total-cpus", type=int, default=40)
    parser.add_argument("--per-task-timeout-hours", type=float, default=5.0)
    parser.add_argument("--poll-seconds", type=int, default=30)
    parser.add_argument("--skip-collect", action="store_true")
    args = parser.parse_args()

    python_exe = Path(args.python_exe)
    manifest_path = Path(args.manifest_path)
    output_root = Path(args.output_root)
    state_dir = Path(args.state_dir)
    log_root = Path(args.log_root)

    if args.fresh_run_name:
        output_root = REPO_ROOT / "benchmark_runs" / "fivefold_reruns" / args.fresh_run_name
        output_root.mkdir(parents=True, exist_ok=True)
        manifest_path = prepare_fresh_run_root(
            fresh_root=output_root,
            source_root=Path(args.output_root),
        )
        state_dir = output_root / "node_local_orchestrator"
        log_root = output_root / "collected_metrics"

    orchestrator_cmd = [
        str(python_exe),
        str(NODE_LOCAL_ORCHESTRATOR),
        "--manifest-path",
        str(manifest_path),
        "--state-dir",
        str(state_dir),
        "--datasets",
        *DATASETS,
        "--models",
        *MODELS,
        "--gpu-ids",
        *[str(gpu) for gpu in args.gpu_ids],
        "--total-cpus",
        str(args.total_cpus),
        "--per-task-timeout-hours",
        str(args.per_task_timeout_hours),
        "--poll-seconds",
        str(args.poll_seconds),
    ]
    orchestrator_rc = run_command(orchestrator_cmd)

    if not args.skip_collect:
        collect_cmd = [
            str(python_exe),
            str(COLLECTOR),
            "--output-root",
            str(output_root),
            "--log-root",
            str(log_root),
            "--datasets",
            *DATASETS,
            "--models",
            *MODELS,
        ]
        collect_rc = run_command(collect_cmd)
        if collect_rc != 0:
            sys.exit(collect_rc)

    if orchestrator_rc != 0:
        sys.exit(orchestrator_rc)


if __name__ == "__main__":
    main()
