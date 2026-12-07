#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any

import anndata as ad
import yaml


DEFAULT_DISTRIBUTEDSCNOT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FIVEFOLD_RUN_NAME = "adamson_norman_dixit_rerun_20260630"
DEFAULT_DATASETS = ("adamson", "norman", "dixit")
DEFAULT_MODEL = "gat"
DEFAULT_FOLDS = (0, 1, 2, 3, 4)

SOURCE_CELL_TYPE_OVERRIDES = {
    "adamson": "K562(?)",
    "norman": "A549",
    "dixit": "K562",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare real TxPert training caches and Hydra configs that reuse the "
            "Adamson/Norman/Dixit fixed fivefold splits from DistributedscNOT."
        )
    )
    parser.add_argument(
        "--distributedscnot-root",
        type=Path,
        default=DEFAULT_DISTRIBUTEDSCNOT_ROOT,
        help="Path to the DistributedscNOT checkout containing datasets and benchmark splits.",
    )
    parser.add_argument(
        "--dataset-h5ad",
        type=Path,
        default=None,
        help="Optional Norman H5AD override, useful for a single-gene-only materialized dataset.",
    )
    parser.add_argument(
        "--fivefold-run-name",
        default=DEFAULT_FIVEFOLD_RUN_NAME,
        help="Subdirectory under benchmark_runs/fivefold_reruns containing the shared split manifest.",
    )
    parser.add_argument(
        "--split-root",
        type=Path,
        default=None,
        help=(
            "Optional custom split root containing DATASET/fold_N.json files. "
            "When supplied, this is used instead of the legacy fivefold task manifest."
        ),
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Name used below --output-root for generated configs and run outputs.",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=list(DEFAULT_DATASETS),
        choices=list(DEFAULT_DATASETS),
        help="Datasets to prepare.",
    )
    parser.add_argument(
        "--folds",
        nargs="+",
        type=int,
        default=list(DEFAULT_FOLDS),
        help="Fold ids to prepare.",
    )
    parser.add_argument(
        "--model",
        choices=[DEFAULT_MODEL],
        default=DEFAULT_MODEL,
        help="TxPert model family to train. Currently fixed to the GAT-based TxPert model.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("runs") / "fivefold_fixed_splits",
        help="Root directory inside the outer TxPert workspace for generated configs and run outputs.",
    )
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=50,
        help="Training epochs written into the generated Hydra configs.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Batch size written into the generated Hydra configs.",
    )
    parser.add_argument(
        "--refresh-cache",
        action="store_true",
        help="Rewrite normalized dataset caches even if they already exist.",
    )
    return parser.parse_args()


def ensure_exists(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{label} not found: {path}")


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open() as handle:
        return yaml.safe_load(handle)


def dump_yaml(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        yaml.safe_dump(payload, handle, sort_keys=False)


def load_json(path: Path) -> Any:
    with path.open() as handle:
        return json.load(handle)


def dump_pickle(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(payload, handle)


def write_generated_manifest(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(rows, handle, indent=2)


def resolve_task_manifest(root: Path, run_name: str) -> list[dict[str, Any]]:
    manifest_path = root / "benchmark_runs" / "fivefold_reruns" / run_name / "task_manifest.json"
    ensure_exists(manifest_path, "fivefold task manifest")
    manifest = load_json(manifest_path)
    if not isinstance(manifest, list):
        raise ValueError(f"Unexpected manifest shape in {manifest_path}")
    return manifest


def select_split_tasks(
    manifest: list[dict[str, Any]],
    datasets: set[str],
    folds: set[int],
) -> list[dict[str, Any]]:
    selected = [
        task
        for task in manifest
        if task["dataset"] in datasets and task["model"] == "baseline" and int(task["fold"]) in folds
    ]
    selected.sort(key=lambda task: (task["dataset"], int(task["fold"])))
    if not selected:
        raise ValueError("No baseline split tasks matched the requested datasets/folds.")
    return selected


def select_custom_split_tasks(
    split_root: Path,
    datasets: set[str],
    folds: set[int],
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for dataset in sorted(datasets):
        for fold in sorted(folds):
            split_json_path = split_root / dataset / f"fold_{fold}.json"
            ensure_exists(split_json_path, f"{dataset} fold {fold} custom split json")
            selected.append(
                {
                    "dataset": dataset,
                    "model": DEFAULT_MODEL,
                    "fold": fold,
                    "split_json_path": str(split_json_path),
                }
            )
    if not selected:
        raise ValueError("No custom split tasks matched the requested datasets/folds.")
    return selected


def normalize_dataset_cache(
    dataset: str,
    distributedscnot_root: Path,
    txpert_inner_root: Path,
    refresh_cache: bool,
    dataset_h5ad: Path | None = None,
) -> tuple[Path, str]:
    dataset_source = dataset_h5ad or (
        distributedscnot_root / "datasets" / dataset / dataset / "perturb_processed_embeddings.h5ad"
    )
    ensure_exists(dataset_source, f"{dataset} source h5ad")

    shared_cache_dir = txpert_inner_root / "cache" / "distributed_fixed_splits" / dataset
    shared_cache_dir.mkdir(parents=True, exist_ok=True)
    shared_h5ad_path = shared_cache_dir / "de_adata_test.h5ad"

    if not shared_h5ad_path.exists() or refresh_cache:
        adata = ad.read_h5ad(dataset_source)
        if "cell_line" not in adata.obs.columns:
            if "cell_type" not in adata.obs.columns:
                raise ValueError(f"{dataset_source} is missing both 'cell_line' and 'cell_type'")
            adata.obs["cell_line"] = adata.obs["cell_type"].astype(str)
        else:
            adata.obs["cell_line"] = adata.obs["cell_line"].astype(str)

        if "batch" not in adata.obs.columns:
            if "batch_num" in adata.obs.columns:
                adata.obs["batch"] = adata.obs["batch_num"].astype(str)
            else:
                adata.obs["batch"] = "0"
        else:
            adata.obs["batch"] = adata.obs["batch"].astype(str)

        adata.obs["condition"] = adata.obs["condition"].astype(str)
        adata.obs["condition_name"] = adata.obs["condition_name"].astype(str)
        adata.obs["control"] = adata.obs["control"].astype(int)

        shared_h5ad_path.parent.mkdir(parents=True, exist_ok=True)
        adata.write_h5ad(shared_h5ad_path)

    source_cell_type = SOURCE_CELL_TYPE_OVERRIDES.get(dataset)
    if source_cell_type is None:
        adata = ad.read_h5ad(shared_h5ad_path, backed="r")
        source_cell_type = str(adata.obs["cell_line"].astype(str).unique()[0])

    return shared_h5ad_path, source_cell_type


def build_subgroup_payload() -> dict[str, dict[str, list[str]]]:
    return {
        "test_subgroup": {},
        "val_subgroup": {},
    }


def materialize_fold_cache(
    txpert_inner_root: Path,
    dataset: str,
    fold: int,
    shared_h5ad_path: Path,
    split_json_path: Path,
) -> str:
    task_type = f"fixed_splits/{dataset}/fold_{fold}"
    fold_cache_dir = txpert_inner_root / "cache" / "fixed_splits" / dataset / f"fold_{fold}"
    fold_cache_dir.mkdir(parents=True, exist_ok=True)

    fold_h5ad_path = fold_cache_dir / "de_adata_test.h5ad"
    if fold_h5ad_path.exists() or fold_h5ad_path.is_symlink():
        fold_h5ad_path.unlink()
    fold_h5ad_path.symlink_to(shared_h5ad_path)

    split_payload = load_json(split_json_path)
    split_pickle_payload = {
        "train": list(split_payload["train_conds"]),
        "val": list(split_payload["val_conds"]),
        "test": list(split_payload["test_conds"]),
    }
    dump_pickle(fold_cache_dir / "splits" / "train_test_split.pkl", split_pickle_payload)
    dump_pickle(fold_cache_dir / "splits" / "subgroup.pkl", build_subgroup_payload())
    return task_type


def build_training_config(
    base_config: dict[str, Any],
    task_type: str,
    source_cell_type: str,
    run_output_dir: Path,
    max_epochs: int,
    batch_size: int,
) -> dict[str, Any]:
    config = json.loads(json.dumps(base_config))
    config["mode"] = "train"
    config["download_zenodo"] = False
    config["checkpoint_name"] = None
    config.setdefault("save_dir", str(run_output_dir / "predictions"))

    config.setdefault("datamodule", {})
    config["datamodule"]["mode"] = "baseline"
    config["datamodule"]["task_type"] = task_type
    config["datamodule"]["batch_size"] = batch_size
    config["datamodule"]["train_cell_types"] = [source_cell_type]
    config["datamodule"]["val_cell_type"] = None
    config["datamodule"]["test_cell_type"] = source_cell_type
    config["datamodule"]["suppress_cell_type_validation"] = True

    config["training"] = {
        "max_epochs": max_epochs,
        "lr": 0.001,
        "min_lr": 0.0,
        "weight_decay": 0.0,
        "log_every_n_steps": 10,
        "default_root_dir": str(run_output_dir),
        "checkpoint_dir": str(run_output_dir / "checkpoints"),
        "monitor": "val_pearson_delta",
        "monitor_mode": "max",
        "save_top_k": 1,
        "save_last": True,
        "lr_scheduler_args": {
            "type": "cosine",
            "total_epochs": max_epochs,
            "warmup_epochs": 0,
        },
    }
    return config


def main() -> int:
    args = parse_args()
    outer_root = Path(__file__).resolve().parents[1]
    txpert_inner_root = outer_root / "TxPert"
    distributedscnot_root = args.distributedscnot_root.resolve()

    ensure_exists(txpert_inner_root / "main.py", "TxPert training entrypoint")
    ensure_exists(txpert_inner_root / "configs" / "config-gat.yaml", "TxPert base config")

    if args.split_root is None:
        manifest = resolve_task_manifest(distributedscnot_root, args.fivefold_run_name)
        selected_tasks = select_split_tasks(manifest, set(args.datasets), set(args.folds))
    else:
        selected_tasks = select_custom_split_tasks(
            args.split_root.resolve(), set(args.datasets), set(args.folds)
        )

    run_name = args.run_name or args.fivefold_run_name

    base_config = load_yaml(txpert_inner_root / "configs" / "config-gat.yaml")

    dataset_cache_info: dict[str, tuple[Path, str]] = {}
    generated_rows: list[dict[str, Any]] = []
    for task in selected_tasks:
        dataset = str(task["dataset"])
        fold = int(task["fold"])
        split_json_path = Path(task["split_json_path"])
        ensure_exists(split_json_path, f"{dataset} fold {fold} split json")

        if dataset not in dataset_cache_info:
            dataset_cache_info[dataset] = normalize_dataset_cache(
                dataset=dataset,
                distributedscnot_root=distributedscnot_root,
                txpert_inner_root=txpert_inner_root,
                refresh_cache=args.refresh_cache,
                dataset_h5ad=args.dataset_h5ad.resolve() if args.dataset_h5ad is not None else None,
            )

        shared_h5ad_path, source_cell_type = dataset_cache_info[dataset]
        task_type = materialize_fold_cache(
            txpert_inner_root=txpert_inner_root,
            dataset=dataset,
            fold=fold,
            shared_h5ad_path=shared_h5ad_path,
            split_json_path=split_json_path,
        )

        run_output_dir = (
            outer_root
            / args.output_root
            / run_name
            / "runs"
            / dataset
            / args.model
            / f"fold_{fold}"
        )
        generated_config = build_training_config(
            base_config=base_config,
            task_type=task_type,
            source_cell_type=source_cell_type,
            run_output_dir=run_output_dir,
            max_epochs=args.max_epochs,
            batch_size=args.batch_size,
        )

        generated_config_path = (
            outer_root
            / args.output_root
            / run_name
            / "generated_configs"
            / dataset
            / args.model
            / f"fold_{fold}.yaml"
        )
        dump_yaml(generated_config_path, generated_config)

        generated_rows.append(
            {
                "dataset": dataset,
                "model": args.model,
                "fold": fold,
                "generated_config_path": str(generated_config_path),
                "run_output_dir": str(run_output_dir),
                "task_type": task_type,
                "source_split_json_path": str(split_json_path),
                "source_h5ad_path": str(
                    args.dataset_h5ad.resolve()
                    if args.dataset_h5ad is not None
                    else distributedscnot_root / "datasets" / dataset / dataset / "perturb_processed_embeddings.h5ad"
                ),
                "cache_h5ad_path": str(shared_h5ad_path),
            }
        )

    generated_manifest_path = (
        outer_root
        / args.output_root
        / run_name
        / "generated_task_manifest.json"
    )
    write_generated_manifest(generated_manifest_path, generated_rows)
    print(f"Wrote {len(generated_rows)} TxPert training config(s) to {generated_manifest_path.parent}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
