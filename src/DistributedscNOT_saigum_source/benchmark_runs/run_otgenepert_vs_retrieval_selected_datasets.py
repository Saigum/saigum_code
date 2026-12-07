from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import subprocess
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


DATASET_SPECS: dict[str, DatasetSpec] = {
    "adamson": DatasetSpec(
        name="adamson",
        baseline_config="configs/datasets/adamson/full_set/Adamson_OTGenePert.yaml",
        retrieval_config="configs/datasets/adamson/full_set/Adamson_OTGenePert_RetrievalPriorSourcewise.yaml",
    ),
    "dixit": DatasetSpec(
        name="dixit",
        baseline_config="configs/datasets/dixit/full_set/Dixit_OTGenePert.yaml",
        retrieval_config="configs/datasets/dixit/full_set/Dixit_OTGenePert_RetrievalPrior.yaml",
    ),
    "norman": DatasetSpec(
        name="norman",
        baseline_config="configs/datasets/norman/full_set/Norman_OTGenePert.yaml",
        retrieval_config="configs/datasets/norman/full_set/Norman_OTGenePert_RetrievalPrior.yaml",
        filter_single_gene_only=True,
    ),
    "replogle_k562_essential": DatasetSpec(
        name="replogle_k562_essential",
        baseline_config="configs/datasets/replogle_k562_essential/full_set/Replogle_K562_Essential_OTGenePert.yaml",
        retrieval_config="configs/datasets/replogle_k562_essential/full_set/Replogle_K562_Essential_OTGenePert_RetrievalPrior.yaml",
    ),
    "replogle_rpe1_essential": DatasetSpec(
        name="replogle_rpe1_essential",
        baseline_config="configs/datasets/replogle_rpe1_essential/full_set/Replogle_RPE1_Essential_OTGenePert.yaml",
        retrieval_config="configs/datasets/replogle_rpe1_essential/full_set/Replogle_RPE1_Essential_OTGenePert_RetrievalPrior.yaml",
    ),
}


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
) -> None:
    config = copy.deepcopy(load_yaml(template_path))
    config.setdefault("data", {})
    config.setdefault("training", {})
    config["data"]["split_json_path"] = str(split_json_path)
    config["training"]["output_dir"] = str(output_dir)
    config["training"]["wandb_run_name"] = run_name
    dump_yaml(output_path, config)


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


def current_log_line(log_path: Path) -> str:
    if not log_path.exists() or log_path.stat().st_size == 0:
        return "waiting for logs"
    try:
        with open(log_path, "rb") as handle:
            handle.seek(0, os.SEEK_END)
            file_size = handle.tell()
            handle.seek(max(0, file_size - 4096))
            chunk = handle.read().decode("utf-8", errors="replace")
        lines = [line.strip() for line in chunk.splitlines() if line.strip()]
        return lines[-1] if lines else "waiting for logs"
    except OSError:
        return "waiting for logs"


def collect_metrics(metrics_path: Path) -> dict[str, Any]:
    with open(metrics_path, "r") as handle:
        return json.load(handle)


def write_summary(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--datasets",
        nargs="+",
        required=True,
        choices=sorted(DATASET_SPECS.keys()),
        help="Choose one or two datasets.",
    )
    parser.add_argument(
        "--output-root",
        default=str(REPO_ROOT / "benchmark_runs" / "otgenepert_vs_retrieval_selected"),
    )
    parser.add_argument("--python-exe", default=str(DEFAULT_PYTHON))
    parser.add_argument("--gpu-ids", nargs="+", required=True, help="2 GPUs for one dataset, 4 GPUs for two datasets.")
    parser.add_argument("--status-interval-seconds", type=int, default=10)
    parser.add_argument("--skip-run", action="store_true")
    args = parser.parse_args()

    dataset_names = list(dict.fromkeys(args.datasets))
    if len(dataset_names) not in {1, 2}:
        raise ValueError("Pass exactly one or two dataset names.")
    required_gpus = 2 * len(dataset_names)
    if len(args.gpu_ids) != required_gpus:
        raise ValueError(f"Need exactly {required_gpus} GPU ids for {len(dataset_names)} dataset(s); got {len(args.gpu_ids)}.")

    output_root = Path(args.output_root).resolve()
    python_exe = Path(args.python_exe)
    output_root.mkdir(parents=True, exist_ok=True)

    specs = [DATASET_SPECS[name] for name in dataset_names]
    gpu_map: dict[tuple[str, str], str] = {}
    for idx, spec in enumerate(specs):
        gpu_map[(spec.name, "baseline")] = args.gpu_ids[2 * idx]
        gpu_map[(spec.name, "retrieval")] = args.gpu_ids[(2 * idx) + 1]

    manifest_rows: list[dict[str, Any]] = []
    run_specs: list[tuple[str, str, str, Path, Path, Path]] = []

    for spec in specs:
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
            h5ad_path=h5ad_path,
            seed=seed,
            test_split=test_split,
            val_split=val_split,
            filter_single_gene_only=spec.filter_single_gene_only,
            output_path=split_json_path,
        )

        generated_dir = dataset_dir / "generated_configs"
        log_dir = dataset_dir / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        runs_dir = dataset_dir / "runs"

        generated = {
            "baseline": generated_dir / f"{spec.name}_baseline.yaml",
            "retrieval": generated_dir / f"{spec.name}_retrieval.yaml",
        }
        outputs = {
            "baseline": runs_dir / "baseline_otgenepert",
            "retrieval": runs_dir / "retrieval_prior",
        }
        templates = {
            "baseline": baseline_template,
            "retrieval": retrieval_template,
        }
        for variant in ("baseline", "retrieval"):
            prepare_config(
                template_path=templates[variant],
                output_path=generated[variant],
                split_json_path=split_json_path,
                output_dir=outputs[variant],
                run_name=f"{spec.name}_{variant}",
            )
            gpu_id = gpu_map[(spec.name, variant)]
            log_path = log_dir / f"{variant}.log"
            manifest_rows.append(
                {
                    "dataset": spec.name,
                    "variant": variant,
                    "gpu_id": gpu_id,
                    "split_json_path": str(split_json_path),
                    "config_path": str(generated[variant]),
                    "log_path": str(log_path),
                    "output_dir": str(outputs[variant]),
                }
            )
            run_specs.append((spec.name, variant, gpu_id, generated[variant], outputs[variant], log_path))

    write_summary(output_root / "benchmark_manifest.csv", manifest_rows)
    with open(output_root / "benchmark_manifest.json", "w") as handle:
        json.dump(manifest_rows, handle, indent=2)

    if args.skip_run:
        print(f"Wrote configs and splits to {output_root}")
        return

    processes: list[tuple[str, str, str, subprocess.Popen[str], Path, Path, Any]] = []
    for dataset_name, variant, gpu_id, config_path, output_dir, log_path in run_specs:
        print(f"[launch] dataset={dataset_name} variant={variant} gpu={gpu_id} config={config_path}")
        log_handle = open(log_path, "w")
        process = subprocess.Popen(
            make_run_command(python_exe, config_path, gpu_id),
            cwd=REPO_ROOT,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            text=True,
        )
        processes.append((dataset_name, variant, gpu_id, process, output_dir, log_path, log_handle))

    failures: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    while True:
        active = []
        for dataset_name, variant, gpu_id, process, output_dir, log_path, _ in processes:
            if process.poll() is None:
                active.append((dataset_name, variant, gpu_id, log_path))
        if not active:
            break
        print("[status] active runs:")
        for dataset_name, variant, gpu_id, log_path in active:
            print(f"  - gpu={gpu_id} {dataset_name}/{variant}: {current_log_line(log_path)}")
        time.sleep(max(1, args.status_interval_seconds))

    for dataset_name, variant, gpu_id, process, output_dir, log_path, log_handle in processes:
        returncode = process.wait()
        log_handle.close()
        if returncode != 0:
            failures.append(
                {
                    "dataset": dataset_name,
                    "variant": variant,
                    "gpu_id": gpu_id,
                    "returncode": returncode,
                    "last_log": current_log_line(log_path),
                }
            )
            print(
                f"[done] dataset={dataset_name} variant={variant} gpu={gpu_id} "
                f"returncode={returncode} last_log='{current_log_line(log_path)}'"
            )
            continue
        metrics_path = output_dir / "ot_gene_pert_metrics.json"
        if not metrics_path.exists():
            failures.append(
                {
                    "dataset": dataset_name,
                    "variant": variant,
                    "gpu_id": gpu_id,
                    "error": "missing_metrics",
                }
            )
            continue
        row = {"dataset": dataset_name, "variant": variant, "gpu_id": gpu_id}
        row.update(collect_metrics(metrics_path))
        summary_rows.append(row)
        print(f"[done] dataset={dataset_name} variant={variant} gpu={gpu_id} returncode=0")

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
