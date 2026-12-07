from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import scanpy as sc
import yaml
from sklearn.model_selection import train_test_split


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PYTHON = Path("/home2/saigum/envs/gts/bin/python")


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    baseline_config: str
    retrieval_config: str
    filter_single_gene_only: bool = False


DATASETS: list[DatasetSpec] = [
    DatasetSpec(
        name="adamson",
        baseline_config="configs/datasets/adamson/full_set/Adamson_OTGenePert.yaml",
        retrieval_config="configs/datasets/adamson/full_set/Adamson_OTGenePert_RetrievalPriorSourcewise.yaml",
    ),
    DatasetSpec(
        name="dixit",
        baseline_config="configs/datasets/dixit/full_set/Dixit_OTGenePert.yaml",
        retrieval_config="configs/datasets/dixit/full_set/Dixit_OTGenePert_RetrievalPrior.yaml",
    ),
    DatasetSpec(
        name="norman",
        baseline_config="configs/datasets/norman/full_set/Norman_OTGenePert.yaml",
        retrieval_config="configs/datasets/norman/full_set/Norman_OTGenePert_RetrievalPrior.yaml",
        filter_single_gene_only=True,
    ),
    DatasetSpec(
        name="replogle_k562_essential",
        baseline_config="configs/datasets/replogle_k562_essential/full_set/Replogle_K562_Essential_OTGenePert.yaml",
        retrieval_config="configs/datasets/replogle_k562_essential/full_set/Replogle_K562_Essential_OTGenePert_RetrievalPrior.yaml",
    ),
    DatasetSpec(
        name="replogle_rpe1_essential",
        baseline_config="configs/datasets/replogle_rpe1_essential/full_set/Replogle_RPE1_Essential_OTGenePert.yaml",
        retrieval_config="configs/datasets/replogle_rpe1_essential/full_set/Replogle_RPE1_Essential_OTGenePert_RetrievalPrior.yaml",
    ),
]


def condition_is_single_gene(condition: str) -> bool:
    parts = [part for part in str(condition).split("+") if part.lower() != "ctrl"]
    return len(parts) <= 1


def load_yaml(path: Path) -> dict[str, Any]:
    with open(path, "r") as handle:
        return yaml.safe_load(handle)


def dump_yaml(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as handle:
        yaml.safe_dump(payload, handle, sort_keys=False)


def build_split_file(
    *,
    dataset_name: str,
    h5ad_path: Path,
    seed: int,
    test_split: float,
    val_split: float,
    filter_single_gene_only: bool,
    output_path: Path,
) -> dict[str, list[str]]:
    adata = sc.read_h5ad(h5ad_path)
    conds = [str(cond) for cond in adata.obs["condition"].astype(str).unique().tolist()]
    if filter_single_gene_only:
        conds = [cond for cond in conds if cond == "ctrl" or condition_is_single_gene(cond)]

    conds = [cond for cond in conds if cond != "ctrl"]
    train_conds, test_conds = train_test_split(conds, test_size=test_split, random_state=seed)
    train_conds, val_conds = train_test_split(train_conds, test_size=val_split, random_state=seed)
    split_payload = {
        "train_conds": sorted(set(train_conds) | {"ctrl"}),
        "test_conds": sorted(set(test_conds) | {"ctrl"}),
        "val_conds": sorted(set(val_conds) | {"ctrl"}),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as handle:
        json.dump(split_payload, handle, indent=2)
    return split_payload


def prepare_config(
    *,
    template_path: Path,
    output_path: Path,
    split_json_path: Path,
    output_dir: Path,
    run_name: str,
    filter_single_gene_only: bool,
) -> dict[str, Any]:
    config = load_yaml(template_path)
    config = copy.deepcopy(config)
    config.setdefault("data", {})
    config.setdefault("model", {})
    config.setdefault("training", {})
    config["data"]["split_json_path"] = str(split_json_path)
    config["training"]["output_dir"] = str(output_dir)
    config["training"]["wandb_run_name"] = run_name
    config["model"]["ot_gene_pert_filter_single_gene_only"] = filter_single_gene_only

    ot_root = REPO_ROOT / str(config["model"].get("ot_gene_pert_root", "./ot-gene-pert"))
    dataset_name = str(config["model"].get("ot_gene_pert_dataset_name", ""))
    if config["model"].get("ot_gene_pert_use_go", False):
        go_file = ot_root / "dataset" / f"go_{dataset_name}.csv"
        if dataset_name == "replogle_rpe1_essential":
            go_file = ot_root / "dataset" / "go_replogle_rpe1_essential.csv"
        if not go_file.exists():
            config["model"]["ot_gene_pert_use_go"] = False

    dump_yaml(output_path, config)
    return config


def make_run_command(python_exe: Path, config_path: Path, gpu_id: str) -> list[str]:
    return [
        "/usr/bin/env",
        f"CUDA_VISIBLE_DEVICES={gpu_id}",
        "WANDB_MODE=disabled",
        "WANDB_DISABLED=true",
        str(python_exe),
        "-u",
        "main.py",
        "--config_path",
        str(config_path),
    ]


def run_dataset_job(
    *,
    python_exe: Path,
    gpu_id: str,
    dataset_dir: Path,
    baseline_config_path: Path,
    retrieval_config_path: Path,
) -> int:
    log_dir = dataset_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    jobs = [
        ("baseline", baseline_config_path, log_dir / "baseline.log"),
        ("retrieval", retrieval_config_path, log_dir / "retrieval.log"),
    ]
    for _, config_path, log_path in jobs:
        cmd = make_run_command(python_exe, config_path, gpu_id)
        with open(log_path, "w") as log_handle:
            process = subprocess.run(
                cmd,
                cwd=REPO_ROOT,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                text=True,
            )
        if process.returncode != 0:
            return process.returncode
    return 0


def collect_metrics(metrics_path: Path) -> dict[str, Any]:
    with open(metrics_path, "r") as handle:
        return json.load(handle)


def write_summary(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def current_log_line(log_dir: Path) -> str:
    for log_name in ("retrieval.log", "baseline.log"):
        log_path = log_dir / log_name
        if not log_path.exists() or log_path.stat().st_size == 0:
            continue
        try:
            with open(log_path, "rb") as handle:
                handle.seek(0, os.SEEK_END)
                file_size = handle.tell()
                handle.seek(max(0, file_size - 4096))
                chunk = handle.read().decode("utf-8", errors="replace")
            lines = [line.strip() for line in chunk.splitlines() if line.strip()]
            if lines:
                return f"{log_name}: {lines[-1]}"
        except OSError:
            continue
    return "waiting for logs"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-root",
        default=str(REPO_ROOT / "benchmark_runs" / "otgenepert_vs_retrieval"),
    )
    parser.add_argument(
        "--python-exe",
        default=str(DEFAULT_PYTHON),
    )
    parser.add_argument(
        "--gpu-ids",
        nargs="+",
        required=True,
        help="One GPU id per dataset job. Pass 5 ids for the 5 dataset jobs.",
    )
    parser.add_argument(
        "--allow-gpu-reuse",
        action="store_true",
        help="If fewer GPU ids than datasets are supplied, cycle them instead of failing.",
    )
    parser.add_argument(
        "--skip-run",
        action="store_true",
        help="Only generate splits/configs without launching jobs.",
    )
    parser.add_argument(
        "--status-interval-seconds",
        type=int,
        default=20,
        help="How often to print live benchmark status while dataset jobs are running.",
    )
    parser.add_argument(
        "--max-concurrent-datasets",
        type=int,
        default=None,
        help=(
            "Maximum number of dataset jobs to run at once across all GPUs. "
            "Use this to avoid host RAM / scheduler kills on large full-set runs."
        ),
    )
    args = parser.parse_args()

    output_root = Path(args.output_root).resolve()
    # Keep the user-specified interpreter path verbatim instead of resolving the
    # symlink into /usr/bin/python*, which may point at a different environment.
    python_exe = Path(args.python_exe)

    if len(args.gpu_ids) < len(DATASETS) and not args.allow_gpu_reuse:
        raise ValueError(
            f"Need at least {len(DATASETS)} GPU ids for distinct per-dataset jobs; got {len(args.gpu_ids)}. "
            "Pass --allow-gpu-reuse to cycle GPUs when fewer are available."
        )

    gpu_assignments = [
        args.gpu_ids[idx] if idx < len(args.gpu_ids) else args.gpu_ids[idx % len(args.gpu_ids)]
        for idx in range(len(DATASETS))
    ]

    output_root.mkdir(parents=True, exist_ok=True)
    manifest_rows: list[dict[str, Any]] = []
    job_specs: list[tuple[DatasetSpec, str, Path, Path, Path, Path]] = []

    for spec, gpu_id in zip(DATASETS, gpu_assignments):
        baseline_template = REPO_ROOT / spec.baseline_config
        retrieval_template = REPO_ROOT / spec.retrieval_config
        baseline_config = load_yaml(baseline_template)
        seed = int(baseline_config.get("seed", 0))
        test_split = float(baseline_config["data"]["splits"]["test"])
        val_split = float(baseline_config["data"]["splits"]["val"])
        h5ad_path = Path(baseline_config["data"]["h5ad_path"])

        dataset_dir = output_root / spec.name
        split_json_path = dataset_dir / "split.json"
        build_split_file(
            dataset_name=spec.name,
            h5ad_path=h5ad_path,
            seed=seed,
            test_split=test_split,
            val_split=val_split,
            filter_single_gene_only=spec.filter_single_gene_only,
            output_path=split_json_path,
        )

        generated_dir = dataset_dir / "generated_configs"
        baseline_generated = generated_dir / f"{spec.name}_baseline.yaml"
        retrieval_generated = generated_dir / f"{spec.name}_retrieval.yaml"
        baseline_output_dir = dataset_dir / "runs" / "baseline_otgenepert"
        retrieval_output_dir = dataset_dir / "runs" / "retrieval_prior"

        prepare_config(
            template_path=baseline_template,
            output_path=baseline_generated,
            split_json_path=split_json_path,
            output_dir=baseline_output_dir,
            run_name=f"{spec.name}_baseline_otgenepert",
            filter_single_gene_only=spec.filter_single_gene_only,
        )
        prepare_config(
            template_path=retrieval_template,
            output_path=retrieval_generated,
            split_json_path=split_json_path,
            output_dir=retrieval_output_dir,
            run_name=f"{spec.name}_retrieval_prior",
            filter_single_gene_only=spec.filter_single_gene_only,
        )

        manifest_rows.append(
            {
                "dataset": spec.name,
                "gpu_id": gpu_id,
                "split_json_path": str(split_json_path),
                "baseline_config": str(baseline_generated),
                "retrieval_config": str(retrieval_generated),
                "filter_single_gene_only": spec.filter_single_gene_only,
            }
        )

        if not args.skip_run:
            log_dir = dataset_dir / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            launcher_path = dataset_dir / "run_dataset_job.sh"
            launcher_path.write_text(
                "\n".join(
                    [
                        "#!/usr/bin/env bash",
                        "set -euo pipefail",
                        f"cd {REPO_ROOT}",
                        " ".join(make_run_command(python_exe, baseline_generated, gpu_id)) + f" > {log_dir / 'baseline.log'} 2>&1",
                        " ".join(make_run_command(python_exe, retrieval_generated, gpu_id)) + f" > {log_dir / 'retrieval.log'} 2>&1",
                    ]
                )
                + "\n"
            )
            launcher_path.chmod(0o755)
            job_specs.append((spec, gpu_id, launcher_path, baseline_output_dir, retrieval_output_dir, log_dir))

    write_summary(output_root / "benchmark_manifest.csv", manifest_rows)
    with open(output_root / "benchmark_manifest.json", "w") as handle:
        json.dump(manifest_rows, handle, indent=2)

    if args.skip_run:
        print(f"Wrote configs and splits to {output_root}")
        return

    failures: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    queued_by_gpu: dict[str, list[tuple[DatasetSpec, Path, Path, Path, Path]]] = {}
    for spec, gpu_id, launcher_path, baseline_output_dir, retrieval_output_dir, log_dir in job_specs:
        queued_by_gpu.setdefault(gpu_id, []).append(
            (spec, launcher_path, baseline_output_dir, retrieval_output_dir, log_dir)
        )

    running_by_gpu: dict[str, tuple[DatasetSpec, subprocess.Popen[str], Path, Path, Path]] = {}
    max_concurrent_datasets = (
        len(set(gpu_assignments)) if args.max_concurrent_datasets is None else max(1, args.max_concurrent_datasets)
    )

    def launch_next(gpu_id: str) -> None:
        if len(running_by_gpu) >= max_concurrent_datasets:
            return
        queue = queued_by_gpu.get(gpu_id, [])
        if not queue:
            return
        spec, launcher_path, baseline_output_dir, retrieval_output_dir, log_dir = queue.pop(0)
        print(
            f"[launch] dataset={spec.name} gpu={gpu_id} "
            f"baseline={launcher_path.parent / 'generated_configs' / (spec.name + '_baseline.yaml')}"
        )
        process = subprocess.Popen(
            ["/bin/bash", str(launcher_path)],
            cwd=REPO_ROOT,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        running_by_gpu[gpu_id] = (spec, process, baseline_output_dir, retrieval_output_dir, log_dir)

    for gpu_id in sorted(set(gpu_assignments), key=gpu_assignments.index):
        launch_next(gpu_id)

    while True:
        active = []
        for gpu_id, (spec, process, _, _, log_dir) in list(running_by_gpu.items()):
            if process.poll() is None:
                active.append((gpu_id, spec, log_dir))
                continue
            returncode = process.returncode
            baseline_output_dir = running_by_gpu[gpu_id][2]
            retrieval_output_dir = running_by_gpu[gpu_id][3]
            if returncode != 0:
                failures.append({"dataset": spec.name, "returncode": returncode})
                print(
                    f"[done] dataset={spec.name} gpu={gpu_id} returncode={returncode} "
                    f"last_log='{current_log_line(log_dir)}'"
                )
            else:
                print(f"[done] dataset={spec.name} gpu={gpu_id} returncode=0")
                for variant, output_dir in [("baseline", baseline_output_dir), ("retrieval", retrieval_output_dir)]:
                    metrics_path = output_dir / "ot_gene_pert_metrics.json"
                    if not metrics_path.exists():
                        failures.append({"dataset": spec.name, "variant": variant, "error": "missing_metrics"})
                        continue
                    metrics = collect_metrics(metrics_path)
                    row = {"dataset": spec.name, "variant": variant}
                    row.update(metrics)
                    summary_rows.append(row)
            del running_by_gpu[gpu_id]
            launch_next(gpu_id)
            if len(running_by_gpu) < max_concurrent_datasets:
                for next_gpu_id in sorted(set(gpu_assignments), key=gpu_assignments.index):
                    if next_gpu_id in running_by_gpu:
                        continue
                    launch_next(next_gpu_id)
                    if len(running_by_gpu) >= max_concurrent_datasets:
                        break

        if not running_by_gpu:
            break

        print("[status] active dataset jobs:")
        for gpu_id, spec, log_dir in active:
            print(f"  - gpu={gpu_id} {spec.name}: {current_log_line(log_dir)}")
        time.sleep(max(1, args.status_interval_seconds))

    write_summary(output_root / "summary.csv", summary_rows)
    with open(output_root / "summary.json", "w") as handle:
        json.dump(summary_rows, handle, indent=2)
    with open(output_root / "failures.json", "w") as handle:
        json.dump(failures, handle, indent=2)

    print(f"Benchmark outputs written to {output_root}")
    if failures:
        print(f"Failures recorded in {output_root / 'failures.json'}")


if __name__ == "__main__":
    main()
