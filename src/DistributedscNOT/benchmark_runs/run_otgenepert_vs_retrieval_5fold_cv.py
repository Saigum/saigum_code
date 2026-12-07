from __future__ import annotations

import argparse
import copy
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import scanpy as sc
import yaml
from sklearn.model_selection import KFold, train_test_split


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


def eligible_conditions(h5ad_path: Path, *, filter_single_gene_only: bool) -> list[str]:
    adata = sc.read_h5ad(h5ad_path)
    conds = [str(cond) for cond in adata.obs["condition"].astype(str).unique().tolist()]
    if filter_single_gene_only:
        conds = [cond for cond in conds if cond == "ctrl" or condition_is_single_gene(cond)]
    return sorted(cond for cond in conds if cond != "ctrl")


def build_cv_splits(
    *,
    conditions: list[str],
    n_splits: int,
    seed: int,
    val_split: float,
) -> list[dict[str, list[str]]]:
    folds: list[dict[str, list[str]]] = []
    kfold = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold_idx, (train_val_idx, test_idx) in enumerate(kfold.split(conditions)):
        train_val_conds = [conditions[idx] for idx in train_val_idx]
        test_conds = [conditions[idx] for idx in test_idx]
        train_conds, val_conds = train_test_split(
            train_val_conds,
            test_size=val_split,
            random_state=seed + fold_idx,
            shuffle=True,
        )
        folds.append(
            {
                "train_conds": sorted(set(train_conds) | {"ctrl"}),
                "val_conds": sorted(set(val_conds) | {"ctrl"}),
                "test_conds": sorted(set(test_conds) | {"ctrl"}),
            }
        )
    return folds


def prepare_config(
    *,
    template_path: Path,
    output_path: Path,
    split_json_path: Path,
    output_dir: Path,
    run_name: str,
    filter_single_gene_only: bool,
) -> dict[str, Any]:
    config = copy.deepcopy(load_yaml(template_path))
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


def write_manifest(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as handle:
        fieldnames = list(rows[0].keys()) if rows else []
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if fieldnames:
            writer.writeheader()
            writer.writerows(rows)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as handle:
        json.dump(payload, handle, indent=2)


def write_sbatch_script(
    *,
    path: Path,
    job_name: str,
    log_dir: Path,
    partition: str | None,
    time_limit: str,
    mem_gb: int,
    cpus_per_task: int,
    gpus_per_task: int,
    python_exe: Path,
    manifest_path: Path,
) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        "#!/bin/bash",
        f"#SBATCH --job-name={job_name}",
        "#SBATCH --array=0-4",
        f"#SBATCH --output={log_dir / '%x_%A_%a.out'}",
        f"#SBATCH --error={log_dir / '%x_%A_%a.err'}",
        f"#SBATCH --time={time_limit}",
        f"#SBATCH --cpus-per-task={cpus_per_task}",
        f"#SBATCH --mem={mem_gb}G",
        f"#SBATCH --gres=gpu:{gpus_per_task}",
    ]
    if partition:
        lines.append(f"#SBATCH --partition={partition}")
    lines.extend(
        [
            "",
            "set -euo pipefail",
            f"cd {REPO_ROOT}",
            f"PYTHON_EXE={python_exe}",
            f"MANIFEST={manifest_path}",
            "CONFIG_PATH=$(sed -n \"$((SLURM_ARRAY_TASK_ID + 1))p\" \"$MANIFEST\")",
            "echo \"[$(date)] fold=$SLURM_ARRAY_TASK_ID config=$CONFIG_PATH\"",
            "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} WANDB_MODE=disabled WANDB_DISABLED=true \"$PYTHON_EXE\" -u main.py --config_path \"$CONFIG_PATH\"",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    path.chmod(0o755)


def write_submit_script(path: Path, sbatch_paths: list[Path]) -> None:
    lines = [
        "#!/bin/bash",
        "set -euo pipefail",
        "",
    ]
    for sbatch_path in sbatch_paths:
        lines.append(f"sbatch {sbatch_path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    path.chmod(0o755)


def collect_metrics(metrics_path: Path) -> dict[str, Any]:
    with open(metrics_path, "r") as handle:
        return json.load(handle)


def aggregate_metric_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault((str(row["dataset"]), str(row["variant"])), []).append(row)

    summary_rows: list[dict[str, Any]] = []
    for (dataset, variant), group_rows in sorted(grouped.items()):
        summary: dict[str, Any] = {
            "dataset": dataset,
            "variant": variant,
            "num_completed_folds": len(group_rows),
        }
        metric_keys = [key for key in group_rows[0].keys() if key not in {"dataset", "variant", "fold", "metrics_path"}]
        for key in metric_keys:
            values = [row[key] for row in group_rows if isinstance(row[key], (int, float))]
            if not values:
                continue
            mean_value = sum(values) / len(values)
            var_value = sum((value - mean_value) ** 2 for value in values) / len(values)
            summary[f"{key}_mean"] = mean_value
            summary[f"{key}_std"] = var_value ** 0.5
        summary_rows.append(summary)
    return summary_rows


def generate(args: argparse.Namespace) -> None:
    output_root = Path(args.output_root).resolve()
    python_exe = Path(args.python_exe)
    dataset_names = list(dict.fromkeys(args.datasets))
    specs = [DATASET_SPECS[name] for name in dataset_names]

    manifest_rows: list[dict[str, Any]] = []
    submit_scripts: list[Path] = []

    for spec in specs:
        baseline_template = REPO_ROOT / spec.baseline_config
        retrieval_template = REPO_ROOT / spec.retrieval_config
        baseline_config = load_yaml(baseline_template)
        seed = int(baseline_config.get("seed", 0))
        val_split = float(baseline_config["data"]["splits"]["val"])
        h5ad_path = Path(baseline_config["data"]["h5ad_path"])

        dataset_dir = output_root / spec.name
        conditions = eligible_conditions(h5ad_path, filter_single_gene_only=spec.filter_single_gene_only)
        folds = build_cv_splits(
            conditions=conditions,
            n_splits=args.n_splits,
            seed=seed,
            val_split=val_split,
        )

        generated_dir = dataset_dir / "generated_configs"
        split_dir = dataset_dir / "splits"
        runs_dir = dataset_dir / "runs"
        slurm_dir = dataset_dir / "slurm"
        logs_dir = dataset_dir / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)

        variant_manifests: dict[str, list[str]] = {"baseline": [], "retrieval": []}

        for fold_idx, split_payload in enumerate(folds):
            split_json_path = split_dir / f"fold_{fold_idx}.json"
            write_json(split_json_path, split_payload)

            fold_configs = {
                "baseline": generated_dir / f"{spec.name}_baseline_fold_{fold_idx}.yaml",
                "retrieval": generated_dir / f"{spec.name}_retrieval_fold_{fold_idx}.yaml",
            }
            fold_outputs = {
                "baseline": runs_dir / "baseline" / f"fold_{fold_idx}",
                "retrieval": runs_dir / "retrieval" / f"fold_{fold_idx}",
            }
            templates = {
                "baseline": baseline_template,
                "retrieval": retrieval_template,
            }

            for variant in ("baseline", "retrieval"):
                prepare_config(
                    template_path=templates[variant],
                    output_path=fold_configs[variant],
                    split_json_path=split_json_path,
                    output_dir=fold_outputs[variant],
                    run_name=f"{spec.name}_{variant}_fold_{fold_idx}",
                    filter_single_gene_only=spec.filter_single_gene_only,
                )
                variant_manifests[variant].append(str(fold_configs[variant]))
                manifest_rows.append(
                    {
                        "dataset": spec.name,
                        "variant": variant,
                        "fold": fold_idx,
                        "split_json_path": str(split_json_path),
                        "config_path": str(fold_configs[variant]),
                        "output_dir": str(fold_outputs[variant]),
                    }
                )

        sbatch_paths: list[Path] = []
        for variant in ("baseline", "retrieval"):
            manifest_path = dataset_dir / f"{variant}_configs.txt"
            manifest_path.write_text("\n".join(variant_manifests[variant]) + "\n")
            sbatch_path = slurm_dir / f"{variant}_5fold.sbatch"
            write_sbatch_script(
                path=sbatch_path,
                job_name=f"{spec.name[:12]}_{variant[:5]}_5cv",
                log_dir=logs_dir / variant,
                partition=args.partition,
                time_limit=args.time_limit,
                mem_gb=args.mem_gb,
                cpus_per_task=args.cpus_per_task,
                gpus_per_task=args.gpus_per_task,
                python_exe=python_exe,
                manifest_path=manifest_path,
            )
            sbatch_paths.append(sbatch_path)
        submit_path = dataset_dir / "submit_all.sh"
        write_submit_script(submit_path, sbatch_paths)
        submit_scripts.append(submit_path)

    write_manifest(output_root / "cv_manifest.csv", manifest_rows)
    write_json(output_root / "cv_manifest.json", manifest_rows)
    write_submit_script(output_root / "submit_all_datasets.sh", submit_scripts)


def collect(args: argparse.Namespace) -> None:
    output_root = Path(args.output_root).resolve()
    dataset_names = list(dict.fromkeys(args.datasets))
    specs = [DATASET_SPECS[name] for name in dataset_names]

    fold_rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    for spec in specs:
        for variant in ("baseline", "retrieval"):
            for fold_idx in range(args.n_splits):
                metrics_path = output_root / spec.name / "runs" / variant / f"fold_{fold_idx}" / "ot_gene_pert_metrics.json"
                if not metrics_path.exists():
                    failures.append(
                        {
                            "dataset": spec.name,
                            "variant": variant,
                            "fold": fold_idx,
                            "reason": "missing_metrics",
                            "metrics_path": str(metrics_path),
                        }
                    )
                    continue
                metrics = collect_metrics(metrics_path)
                row = {
                    "dataset": spec.name,
                    "variant": variant,
                    "fold": fold_idx,
                    "metrics_path": str(metrics_path),
                }
                row.update(metrics)
                fold_rows.append(row)

    summary_rows = aggregate_metric_rows(fold_rows) if fold_rows else []
    write_manifest(output_root / "fivefold_fold_metrics.csv", fold_rows)
    write_json(output_root / "fivefold_fold_metrics.json", fold_rows)
    write_manifest(output_root / "fivefold_summary.csv", summary_rows)
    write_json(output_root / "fivefold_summary.json", summary_rows)
    write_json(output_root / "fivefold_failures.json", failures)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 5-fold CV splits/configs and sbatch scripts for OTGenePert baseline vs retrieval-prior.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        required=True,
        choices=sorted(DATASET_SPECS.keys()),
        help="Datasets to prepare for 5-fold CV.",
    )
    parser.add_argument(
        "--output-root",
        default=str(REPO_ROOT / "benchmark_runs" / "otgenepert_vs_retrieval_5fold_cv"),
    )
    parser.add_argument("--python-exe", default=str(DEFAULT_PYTHON))
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--partition", default=None)
    parser.add_argument("--time-limit", default="24:00:00")
    parser.add_argument("--mem-gb", type=int, default=64)
    parser.add_argument("--cpus-per-task", type=int, default=8)
    parser.add_argument("--gpus-per-task", type=int, default=1)
    parser.add_argument("--collect-only", action="store_true", help="Only collect finished fold metrics into summary files.")
    args = parser.parse_args()

    if args.n_splits != 5:
        raise ValueError("This script is intended for fivefold CV. Pass --n-splits 5.")

    if not args.collect_only:
        generate(args)
    if args.collect_only:
        collect(args)


if __name__ == "__main__":
    main()
