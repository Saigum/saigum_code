from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmark_runs.otgenepert_benchmark_common import DATASET_SPECS, DEFAULT_PYTHON, read_json, write_json
from gears import GEARS, PertData
from gears.data_utils import get_DE_genes, get_dropout_non_zero_genes
from gears.inference import (
    compute_metrics,
    deeper_analysis,
    distribution_distance_analysis,
    evaluate,
    non_dropout_analysis,
)


DEFAULT_SPLIT_ROOT = REPO_ROOT / "benchmark_runs" / "retrieval_otgenepert_task_benchmark" / "splits"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "benchmark_runs" / "gears_fixed_split_benchmark"
DEFAULT_DATA_ROOT = REPO_ROOT / "gears_data"
DEFAULT_CACHE_ROOT = REPO_ROOT / "benchmark_runs" / "cache" / "runtime" / "gears_fixed_split_benchmark"
# Validated GEARS prior files (gene2go_all.pkl, essential_all_data_pert_genes.pkl,
# go_essential_all/).  In the bundle layout REPO_ROOT is <bundle>/source/<repo>.
DEFAULT_GEARS_RESOURCE_DIR = REPO_ROOT.parents[1] / "inputs" / "gears_data"
GEARS_PICKLE_RESOURCES = ["gene2go_all.pkl", "essential_all_data_pert_genes.pkl"]
GEARS_DIR_RESOURCES = {"go_essential_all": "go_essential_all.csv"}
MODELS = ["gears"]


@dataclass(frozen=True)
class Task:
    dataset: str
    fold: int
    split_pickle_path: Path
    run_output_dir: Path

    @property
    def key(self) -> str:
        return f"{self.dataset}:gears:fold{self.fold}"

    @property
    def summary_path(self) -> Path:
        return self.run_output_dir / "summary.json"


def bootstrap_local_runtime_paths(cache_root: Path) -> None:
    local_env = {
        "XDG_CACHE_HOME": cache_root / "xdg",
        "TORCH_HOME": cache_root / "torch",
        "MPLCONFIGDIR": cache_root / "matplotlib",
        "NUMBA_CACHE_DIR": cache_root / "numba",
        "PYTHONPYCACHEPREFIX": cache_root / "pycache",
        "PYTHON_EGG_CACHE": cache_root / "egg-cache",
    }
    for key, value in local_env.items():
        value.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault(key, str(value))


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def to_serializable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): to_serializable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [to_serializable(v) for v in value]
    if isinstance(value, tuple):
        return [to_serializable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, Path):
        return str(value)
    return value


def append_log(path: Path, message: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(path, "a") as handle:
        handle.write(f"[{timestamp}] {message}\n")


def write_json_file(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as handle:
        json.dump(to_serializable(payload), handle, indent=2, sort_keys=True)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if fieldnames:
            writer.writeheader()
            writer.writerows(rows)


def aggregate_metric_dict(metric_dict: dict[str, dict[str, Any]]) -> dict[str, float | None]:
    keys = set()
    for values in metric_dict.values():
        keys.update(values.keys())

    summary: dict[str, float | None] = {}
    for key in sorted(keys):
        vals = [values[key] for values in metric_dict.values() if key in values]
        vals = [v for v in vals if not pd.isna(v)]
        summary[key] = float(np.mean(vals)) if vals else None
    return summary


def metric_dict_to_frame(metric_dict: dict[str, dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for pert, metrics in metric_dict.items():
        row = {"perturbation": pert}
        row.update(to_serializable(metrics))
        rows.append(row)
    if not rows:
        return pd.DataFrame(columns=["perturbation"])
    return pd.DataFrame(rows).sort_values("perturbation")


def flatten_summary(summary: dict[str, Any]) -> dict[str, Any]:
    row: dict[str, Any] = {
        "dataset": summary["dataset"],
        "model": "gears",
        "fold": summary["fold"],
        "device": summary["device"],
        "cuda_visible_devices": summary.get("cuda_visible_devices"),
        "elapsed_seconds": summary["elapsed_seconds"],
        "summary_path": summary["summary_path"],
    }

    for key, value in summary.get("overall_metrics", {}).items():
        if isinstance(value, (int, float, np.integer, np.floating)):
            row[f"overall/{key}"] = float(value)
    for family in ["distribution_metrics_mean", "deeper_metrics_mean", "non_dropout_metrics_mean"]:
        for key, value in summary.get(family, {}).items():
            if isinstance(value, (int, float, np.integer, np.floating)):
                row[f"{family}/{key}"] = float(value)
    return row


def build_custom_split_pickle(split_json_path: Path, split_pickle_path: Path) -> None:
    split_payload = read_json(split_json_path)
    custom_split = {
        "train": split_payload["train_conds"],
        "val": split_payload["val_conds"],
        "test": split_payload["test_conds"],
    }
    split_pickle_path.parent.mkdir(parents=True, exist_ok=True)
    with open(split_pickle_path, "wb") as handle:
        pickle.dump(custom_split, handle, protocol=pickle.HIGHEST_PROTOCOL)


def load_custom_split_pickle(split_pickle_path: Path) -> dict[str, list[str]]:
    with open(split_pickle_path, "rb") as handle:
        split_payload = pickle.load(handle)
    return {str(key): [str(item) for item in value] for key, value in split_payload.items()}


def filter_split_to_available_conditions(
    split_payload: dict[str, list[str]],
    available_conditions: set[str],
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    filtered_split: dict[str, list[str]] = {}
    dropped_conditions: dict[str, list[str]] = {}
    for split_name, conditions in split_payload.items():
        kept = [condition for condition in conditions if condition in available_conditions]
        dropped = [condition for condition in conditions if condition not in available_conditions]
        filtered_split[split_name] = kept
        dropped_conditions[split_name] = dropped
    return filtered_split, dropped_conditions


def is_valid_pickle(path: Path) -> bool:
    try:
        with open(path, "rb") as handle:
            pickle.load(handle)
    except Exception:
        return False
    return True


def stage_gears_resources(data_root: Path, resource_dir: Path) -> None:
    """Link validated GEARS prior files into data_root so PertData never downloads.

    GEARS' downloader writes whatever Dataverse returns, including HTML error
    pages, and then reuses that file forever.  Invalid local copies are moved
    aside and replaced by links to the validated resource directory.
    """
    data_root.mkdir(parents=True, exist_ok=True)
    for name in GEARS_PICKLE_RESOURCES:
        target = data_root / name
        if target.exists() and is_valid_pickle(target):
            continue
        source = resource_dir / name
        if not source.exists() or not is_valid_pickle(source):
            raise FileNotFoundError(f"Missing or invalid GEARS resource {source}; see --gears-resource-dir")
        if target.exists() or target.is_symlink():
            target.rename(target.with_name(f"{name}.invalid_{int(time.time())}"))
        target.symlink_to(source.resolve())
    for name, required_file in GEARS_DIR_RESOURCES.items():
        target = data_root / name
        if (target / required_file).exists():
            continue
        source = resource_dir / name
        if not (source / required_file).exists():
            raise FileNotFoundError(f"Missing GEARS resource {source / required_file}; see --gears-resource-dir")
        if target.exists() or target.is_symlink():
            target.rename(target.with_name(f"{name}.invalid_{int(time.time())}"))
        target.symlink_to(source.resolve())


def prepare_gears_dataset(data_root: Path, dataset_name: str, recompute_de: bool) -> Path | None:
    """Return the local GEARS dataset directory, recomputing DE metadata if requested.

    The corrected Norman H5AD renames X+ctrl conditions to ctrl+X but keeps the
    historical GEARS uns DE dictionaries, which are keyed by the old names and
    include combinatorial conditions.  Most single-gene conditions then have no
    DE genes (NaN DE metrics, and val DE-MSE model selection silently keeps the
    untrained model), while merged conditions carry DE lists from only part of
    their cells.  GEARS' own per-condition-vs-ctrl DE routine is rerun on the
    filtered cells; it uses no information across perturbations or folds.
    """
    local_h5ad = data_root / dataset_name / "perturb_processed.h5ad"
    if not local_h5ad.exists():
        return None
    if not recompute_de:
        return local_h5ad.parent
    prepared_dir = data_root / f"{dataset_name}_gears_de"
    prepared_h5ad = prepared_dir / "perturb_processed.h5ad"
    if prepared_h5ad.exists():
        return prepared_dir

    import anndata as ad

    source = ad.read_h5ad(local_h5ad)
    adata = ad.AnnData(X=source.X, obs=source.obs.copy(), var=source.var.copy())
    del source
    adata.obs["condition"] = adata.obs["condition"].astype(str)
    adata.obs["cell_type"] = adata.obs["cell_type"].astype(str)
    adata = get_DE_genes(adata, skip_calc_de=False)
    adata = get_dropout_non_zero_genes(adata)
    adata.uns["distributedscnot_gears_de_source_h5ad"] = str(local_h5ad.resolve())
    prepared_dir.mkdir(parents=True, exist_ok=True)
    tmp_h5ad = prepared_dir / f"perturb_processed.h5ad.tmp.{os.getpid()}"
    adata.write_h5ad(tmp_h5ad)
    os.replace(tmp_h5ad, prepared_h5ad)
    return prepared_dir


def prepare_tasks(*, datasets: list[str], split_root: Path, output_root: Path, n_folds: int) -> list[Task]:
    tasks: list[Task] = []
    for dataset_name in datasets:
        if dataset_name not in DATASET_SPECS:
            raise KeyError(f"Unknown dataset: {dataset_name}")
        for fold_idx in range(n_folds):
            split_json_path = split_root / dataset_name / f"fold_{fold_idx}.json"
            if not split_json_path.exists():
                raise FileNotFoundError(f"Missing split JSON: {split_json_path}")
            split_pickle_path = output_root / "splits" / dataset_name / f"fold_{fold_idx}.pkl"
            build_custom_split_pickle(split_json_path, split_pickle_path)
            run_output_dir = output_root / "runs" / dataset_name / "gears" / f"fold_{fold_idx}"
            tasks.append(
                Task(
                    dataset=dataset_name,
                    fold=fold_idx,
                    split_pickle_path=split_pickle_path,
                    run_output_dir=run_output_dir,
                )
            )
    return tasks


def task_env(gpu_id: int) -> dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["WANDB_MODE"] = "disabled"
    env["WANDB_DISABLED"] = "true"
    env["PYTHONUNBUFFERED"] = "1"
    return env


def task_status_row(task: Task, status: str, **extra: Any) -> dict[str, Any]:
    row = {
        "dataset": task.dataset,
        "model": "gears",
        "fold": task.fold,
        "status": status,
        "split_pickle_path": str(task.split_pickle_path),
        "run_output_dir": str(task.run_output_dir),
        "summary_path": str(task.summary_path),
    }
    row.update(extra)
    return row


def run_gears_fold(
    *,
    dataset_name: str,
    fold: int,
    split_pickle_path: Path,
    run_output_dir: Path,
    data_root: Path,
    gears_resource_dir: Path,
    recompute_de: bool,
    device: str,
    batch_size: int,
    test_batch_size: int,
    epochs: int,
    lr: float,
    weight_decay: float,
    hidden_size: int,
    num_go_gnn_layers: int,
    num_gene_gnn_layers: int,
    decoder_hidden_size: int,
    num_similar_genes_go_graph: int,
    num_similar_genes_co_express_graph: int,
    coexpress_threshold: float,
    uncertainty: bool,
    uncertainty_reg: float,
    direction_lambda: float,
) -> dict[str, Any]:
    run_output_dir.mkdir(parents=True, exist_ok=True)

    stage_gears_resources(data_root, gears_resource_dir)
    pert_data = PertData(str(data_root))
    # A local dataset directory is preferred when present.  This is important
    # for corrected Norman labels: the GEARS downloader's historical H5AD can
    # still contain the pre-normalization X+ctrl spelling.
    local_dataset_dir = prepare_gears_dataset(data_root, dataset_name, recompute_de)
    if local_dataset_dir is not None:
        pert_data.load(data_path=str(local_dataset_dir))
    else:
        pert_data.load(data_name=dataset_name)
    original_split = load_custom_split_pickle(split_pickle_path)
    # ctrl cells are GEARS' model input and a training condition; scoring them
    # again in val/test would reuse training cells and inflate the metrics.
    original_split = {
        split_name: [condition for condition in conditions if split_name == "train" or condition != "ctrl"]
        for split_name, conditions in original_split.items()
    }
    split_sets = {split_name: set(conditions) for split_name, conditions in original_split.items()}
    for first, second in [("train", "val"), ("train", "test"), ("val", "test")]:
        overlap = sorted(split_sets[first] & split_sets[second])
        if overlap:
            raise ValueError(f"Fold {fold} {first}/{second} conditions overlap: {overlap[:10]}")
    available_conditions = {str(condition) for condition in pert_data.adata.obs["condition"].astype(str).unique().tolist()}
    filtered_split, dropped_conditions = filter_split_to_available_conditions(original_split, available_conditions)

    filtered_split_path = run_output_dir / "gears_filtered_split.pkl"
    dropped_conditions_path = run_output_dir / "gears_dropped_conditions.json"
    write_json_file(dropped_conditions_path, dropped_conditions)
    with open(filtered_split_path, "wb") as handle:
        pickle.dump(filtered_split, handle, protocol=pickle.HIGHEST_PROTOCOL)

    pert_data.prepare_split(split="custom", split_dict_path=str(filtered_split_path))
    pert_data.get_dataloader(batch_size=batch_size, test_batch_size=test_batch_size)

    model = GEARS(pert_data, device=device)
    model.model_initialize(
        hidden_size=hidden_size,
        num_go_gnn_layers=num_go_gnn_layers,
        num_gene_gnn_layers=num_gene_gnn_layers,
        decoder_hidden_size=decoder_hidden_size,
        num_similar_genes_go_graph=num_similar_genes_go_graph,
        num_similar_genes_co_express_graph=num_similar_genes_co_express_graph,
        coexpress_threshold=coexpress_threshold,
        uncertainty=uncertainty,
        uncertainty_reg=uncertainty_reg,
        direction_lambda=direction_lambda,
    )
    model.train(
        epochs=epochs,
        lr=lr,
        weight_decay=weight_decay,
    )
    model.save_model(str(run_output_dir / "model"))

    test_res = evaluate(
        model.dataloader["test_loader"],
        model.best_model,
        model.config["uncertainty"],
        model.device,
    )
    overall_metrics, per_pert_metrics = compute_metrics(test_res)
    deeper_metrics = deeper_analysis(pert_data.adata, test_res)
    non_dropout_metrics = non_dropout_analysis(pert_data.adata, test_res)
    distribution_metrics = distribution_distance_analysis(pert_data.adata, test_res)

    metric_dict_to_frame(per_pert_metrics).to_csv(run_output_dir / "per_pert_metrics.csv", index=False)
    metric_dict_to_frame(deeper_metrics).to_csv(run_output_dir / "per_pert_deeper_metrics.csv", index=False)
    metric_dict_to_frame(non_dropout_metrics).to_csv(run_output_dir / "per_pert_non_dropout_metrics.csv", index=False)
    metric_dict_to_frame(distribution_metrics).to_csv(run_output_dir / "per_pert_distribution_metrics.csv", index=False)

    summary = {
        "dataset": dataset_name,
        "model": "gears",
        "fold": fold,
        "device": device,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "started_at": utc_now(),
        "original_split_pickle_path": str(split_pickle_path),
        "filtered_split_pickle_path": str(filtered_split_path),
        "dropped_conditions_path": str(dropped_conditions_path),
        "dropped_conditions": dropped_conditions,
        "overall_metrics": overall_metrics,
        "distribution_metrics_mean": aggregate_metric_dict(distribution_metrics),
        "deeper_metrics_mean": aggregate_metric_dict(deeper_metrics),
        "non_dropout_metrics_mean": aggregate_metric_dict(non_dropout_metrics),
        "summary_path": str(run_output_dir / "summary.json"),
    }
    return summary


def build_worker_command(args: argparse.Namespace, task: Task) -> list[str]:
    return [
        args.python_exe,
        str(Path(__file__).resolve()),
        "--worker-dataset",
        task.dataset,
        "--worker-fold",
        str(task.fold),
        "--worker-split-pickle",
        str(task.split_pickle_path),
        "--worker-output-dir",
        str(task.run_output_dir),
        "--output-root",
        str(args.output_root),
        "--data-root",
        str(args.data_root),
        "--gears-resource-dir",
        str(args.gears_resource_dir),
        "--cache-root",
        str(args.cache_root / task.dataset / f"fold_{task.fold}"),
        "--device",
        "cuda",
        "--batch-size",
        str(args.batch_size),
        "--test-batch-size",
        str(args.test_batch_size),
        "--epochs",
        str(args.epochs),
        "--lr",
        str(args.lr),
        "--weight-decay",
        str(args.weight_decay),
        "--hidden-size",
        str(args.hidden_size),
        "--num-go-gnn-layers",
        str(args.num_go_gnn_layers),
        "--num-gene-gnn-layers",
        str(args.num_gene_gnn_layers),
        "--decoder-hidden-size",
        str(args.decoder_hidden_size),
        "--num-similar-genes-go-graph",
        str(args.num_similar_genes_go_graph),
        "--num-similar-genes-co-express-graph",
        str(args.num_similar_genes_co_express_graph),
        "--coexpress-threshold",
        str(args.coexpress_threshold),
        "--uncertainty-reg",
        str(args.uncertainty_reg),
        "--direction-lambda",
        str(args.direction_lambda),
    ] + (["--uncertainty"] if args.uncertainty else []) + (["--skip-de-recompute"] if args.skip_de_recompute else [])


def collect_summaries(output_root: Path, datasets: list[str], n_folds: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    summary_rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for dataset_name in datasets:
        for fold_idx in range(n_folds):
            summary_path = output_root / "runs" / dataset_name / "gears" / f"fold_{fold_idx}" / "summary.json"
            if not summary_path.exists():
                failures.append(
                    {
                        "dataset": dataset_name,
                        "model": "gears",
                        "fold": fold_idx,
                        "reason": "missing_summary",
                        "summary_path": str(summary_path),
                    }
                )
                continue
            with open(summary_path, "r") as handle:
                summary_rows.append(flatten_summary(json.load(handle)))
    return summary_rows, failures


def aggregate_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["dataset"])].append(row)

    summary_rows: list[dict[str, Any]] = []
    for dataset_name, group_rows in sorted(grouped.items()):
        summary: dict[str, Any] = {
            "dataset": dataset_name,
            "model": "gears",
            "num_completed_folds": len(group_rows),
        }
        keys = [key for key in group_rows[0] if key not in {"dataset", "model", "fold", "device", "cuda_visible_devices", "elapsed_seconds", "summary_path"}]
        for key in keys:
            values = [float(row[key]) for row in group_rows if isinstance(row.get(key), (int, float))]
            if values:
                summary[f"{key}_mean"] = float(np.mean(values))
                summary[f"{key}_std"] = float(np.std(values))
        summary_rows.append(summary)
    return summary_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark GEARS on fixed fivefold split JSONs with up to 4 concurrent GPU jobs.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=sorted(DATASET_SPECS.keys()),
        choices=sorted(DATASET_SPECS.keys()),
    )
    parser.add_argument("--split-root", type=Path, default=DEFAULT_SPLIT_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT)
    parser.add_argument("--gears-resource-dir", type=Path, default=DEFAULT_GEARS_RESOURCE_DIR)
    parser.add_argument(
        "--skip-de-recompute",
        action="store_true",
        help="Use the local H5AD's uns DE dictionaries as-is instead of recomputing them per condition.",
    )
    parser.add_argument("--python-exe", default=str(DEFAULT_PYTHON))
    parser.add_argument("--gpu-ids", nargs="+", type=int, default=[0, 1, 2, 3])
    parser.add_argument("--max-parallel", type=int, default=4)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--poll-seconds", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--test-batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--num-go-gnn-layers", type=int, default=1)
    parser.add_argument("--num-gene-gnn-layers", type=int, default=1)
    parser.add_argument("--decoder-hidden-size", type=int, default=16)
    parser.add_argument("--num-similar-genes-go-graph", type=int, default=20)
    parser.add_argument("--num-similar-genes-co-express-graph", type=int, default=20)
    parser.add_argument("--coexpress-threshold", type=float, default=0.4)
    parser.add_argument("--uncertainty", action="store_true")
    parser.add_argument("--uncertainty-reg", type=float, default=1.0)
    parser.add_argument("--direction-lambda", type=float, default=1e-1)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--worker-dataset", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--worker-fold", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--worker-split-pickle", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--worker-output-dir", type=Path, default=None, help=argparse.SUPPRESS)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    bootstrap_local_runtime_paths(args.cache_root)

    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.worker_dataset is not None:
        if args.worker_fold is None or args.worker_split_pickle is None or args.worker_output_dir is None:
            raise ValueError("Worker mode requires fold, split pickle, and output dir.")
        started = time.time()
        summary = run_gears_fold(
            dataset_name=args.worker_dataset,
            fold=args.worker_fold,
            split_pickle_path=args.worker_split_pickle,
            run_output_dir=args.worker_output_dir,
            data_root=args.data_root,
            gears_resource_dir=args.gears_resource_dir,
            recompute_de=not args.skip_de_recompute,
            device=args.device,
            batch_size=args.batch_size,
            test_batch_size=args.test_batch_size,
            epochs=args.epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            hidden_size=args.hidden_size,
            num_go_gnn_layers=args.num_go_gnn_layers,
            num_gene_gnn_layers=args.num_gene_gnn_layers,
            decoder_hidden_size=args.decoder_hidden_size,
            num_similar_genes_go_graph=args.num_similar_genes_go_graph,
            num_similar_genes_co_express_graph=args.num_similar_genes_co_express_graph,
            coexpress_threshold=args.coexpress_threshold,
            uncertainty=args.uncertainty,
            uncertainty_reg=args.uncertainty_reg,
            direction_lambda=args.direction_lambda,
        )
        summary["elapsed_seconds"] = round(time.time() - started, 3)
        summary["finished_at"] = utc_now()
        write_json_file(args.worker_output_dir / "summary.json", summary)
        return

    if not args.gpu_ids:
        raise ValueError("Pass at least one GPU id.")

    args.output_root.mkdir(parents=True, exist_ok=True)
    # Stage priors and the DE-corrected dataset once, before concurrent workers.
    stage_gears_resources(args.data_root, args.gears_resource_dir)
    for dataset_name in dict.fromkeys(args.datasets):
        prepare_gears_dataset(args.data_root, dataset_name, not args.skip_de_recompute)
    tasks = prepare_tasks(
        datasets=list(dict.fromkeys(args.datasets)),
        split_root=args.split_root,
        output_root=args.output_root,
        n_folds=args.n_folds,
    )

    state_dir = args.output_root / "node_local_orchestrator"
    log_dir = state_dir / "task_logs"
    orchestrator_log = state_dir / "orchestrator.log"
    state_json = state_dir / "state.json"
    status_csv = state_dir / "task_status.csv"
    reports_dir = args.output_root / "reports"
    log_dir.mkdir(parents=True, exist_ok=True)

    pending = [task for task in tasks if not task.summary_path.exists()]
    completed_rows = [task_status_row(task, "already_completed") for task in tasks if task.summary_path.exists()]
    failed_rows: list[dict[str, Any]] = []
    active: list[dict[str, Any]] = []
    active_processes: dict[str, subprocess.Popen[str]] = {}

    append_log(orchestrator_log, f"Starting GEARS fixed-split benchmark with {len(pending)} pending tasks; gpu_ids={args.gpu_ids}, max_parallel={args.max_parallel}")

    def persist_state() -> None:
        payload = {
            "pending": [task.key for task in pending],
            "active": active,
            "completed": completed_rows,
            "failed": failed_rows,
        }
        write_json_file(state_json, payload)
        running_rows = [
            task_status_row(
                Task(
                    dataset=str(item["dataset"]),
                    fold=int(item["fold"]),
                    split_pickle_path=Path(item["split_pickle_path"]),
                    run_output_dir=Path(item["run_output_dir"]),
                ),
                "running",
                gpu_id=item["gpu_id"],
                pid=item["pid"],
                log_path=item["log_path"],
                elapsed_minutes=round((time.time() - item["start_time"]) / 60.0, 2),
            )
            for item in active
        ]
        pending_rows = [task_status_row(task, "pending") for task in pending]
        write_csv(status_csv, completed_rows + failed_rows + running_rows + pending_rows)

    while pending or active:
        for item in list(active):
            proc = active_processes[item["task_key"]]
            returncode = proc.poll()
            if returncode is None:
                continue
            active.remove(item)
            task = Task(
                dataset=str(item["dataset"]),
                fold=int(item["fold"]),
                split_pickle_path=Path(item["split_pickle_path"]),
                run_output_dir=Path(item["run_output_dir"]),
            )
            if returncode == 0 and task.summary_path.exists():
                completed_rows.append(
                    task_status_row(task, "completed", gpu_id=item["gpu_id"], returncode=returncode, log_path=item["log_path"])
                )
                append_log(orchestrator_log, f"Completed {task.key} on GPU {item['gpu_id']}")
            else:
                failed_rows.append(
                    task_status_row(task, "failed", gpu_id=item["gpu_id"], returncode=returncode, log_path=item["log_path"])
                )
                append_log(orchestrator_log, f"Failed {task.key} on GPU {item['gpu_id']} with returncode={returncode}")
            del active_processes[item["task_key"]]

        free_gpus = [gpu for gpu in args.gpu_ids if gpu not in {int(item["gpu_id"]) for item in active}]
        while pending and free_gpus and len(active) < min(args.max_parallel, len(args.gpu_ids)):
            task = pending.pop(0)
            gpu_id = free_gpus.pop(0)
            log_path = log_dir / f"{task.dataset}_gears_fold_{task.fold}.log"
            log_handle = open(log_path, "w")
            cmd = build_worker_command(args, task)
            proc = subprocess.Popen(
                cmd,
                cwd=REPO_ROOT,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                text=True,
                env=task_env(gpu_id),
            )
            active_item = {
                "task_key": task.key,
                "dataset": task.dataset,
                "fold": task.fold,
                "split_pickle_path": str(task.split_pickle_path),
                "run_output_dir": str(task.run_output_dir),
                "gpu_id": gpu_id,
                "pid": proc.pid,
                "log_path": str(log_path),
                "start_time": time.time(),
            }
            active.append(active_item)
            active_processes[task.key] = proc
            append_log(orchestrator_log, f"Started {task.key} on GPU {gpu_id}")

        persist_state()
        if pending or active:
            time.sleep(args.poll_seconds)

    summary_rows, failures = collect_summaries(args.output_root, list(dict.fromkeys(args.datasets)), args.n_folds)
    aggregate_rows_out = aggregate_rows(summary_rows) if summary_rows else []
    write_csv(reports_dir / "fold_metrics.csv", summary_rows)
    write_json_file(reports_dir / "fold_metrics.json", summary_rows)
    write_csv(reports_dir / "summary_metrics.csv", aggregate_rows_out)
    write_json_file(reports_dir / "summary_metrics.json", aggregate_rows_out)
    write_json_file(reports_dir / "collection_failures.json", failures)

    append_log(orchestrator_log, "All GEARS fixed-split tasks have either completed or failed.")
    persist_state()
    if failed_rows:
        sys.exit(1)


if __name__ == "__main__":
    main()
