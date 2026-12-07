#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import pickle
from pathlib import Path
from typing import Any

import anndata as ad
import yaml


DEFAULT_RUN_NAME = "adamson_norman_dixit_rerun_20260630"
DEFAULT_DATASETS = (
    "adamson",
    "norman",
    "dixit",
    "replogle_k562_essential",
    "replogle_rpe1_essential",
)
DEFAULT_FOLDS = (0, 1, 2, 3, 4)
DEFAULT_MODEL = "gat"
DEFAULT_REPLOGLE_RUN_NAME = "replogle_txpert_fixed_splits_20260726"

SOURCE_DATA_ROOT = Path("/scratch/saigum/DistributedscNOT/datasets")
DEFAULT_SPLIT_ROOT = (
    Path("/scratch/saigum/scLAMBDA/runs/fivefold_fixed_splits/sclambda_fixed_splits_20260801")
    / "splits"
)

DATASET_CELL_TYPE_OVERRIDES = {
    "replogle_k562_essential": "K562",
    "replogle_rpe1_essential": "rpe1",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare TxPert fixed-split caches and configs.")
    parser.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS), choices=list(DEFAULT_DATASETS))
    parser.add_argument("--folds", nargs="+", type=int, default=list(DEFAULT_FOLDS))
    parser.add_argument(
        "--split-root",
        type=Path,
        default=DEFAULT_SPLIT_ROOT,
        help="Directory containing per-dataset fixed split folders.",
    )
    parser.add_argument(
        "--run-root",
        type=Path,
        default=Path("runs") / "fivefold_fixed_splits" / DEFAULT_RUN_NAME,
    )
    parser.add_argument(
        "--cache-root",
        type=Path,
        default=Path("cache"),
    )
    parser.add_argument(
        "--retrieval",
        action="store_true",
        help="Enable the gated Top-K perturbation-delta retrieval branch.",
    )
    parser.add_argument("--retrieval-top-k", type=int, default=5)
    parser.add_argument("--retrieval-temperature", type=float, default=0.1)
    return parser.parse_args()


def load_source_adata(dataset: str) -> ad.AnnData:
    path = SOURCE_DATA_ROOT / dataset / dataset / "perturb_processed_embeddings.h5ad"
    if not path.exists():
        raise FileNotFoundError(f"Missing source dataset: {path}")
    adata = ad.read_h5ad(path)
    if "cell_line" not in adata.obs and "cell_type" in adata.obs:
        adata.obs["cell_line"] = adata.obs["cell_type"]
    return adata


def normalize_adata(adata: ad.AnnData) -> ad.AnnData:
    out = adata.copy()
    if "control" not in out.obs and "condition" in out.obs:
        out.obs["control"] = (out.obs["condition"] == "ctrl").astype(int)
    if "batch" not in out.obs:
        if "batch_num" in out.obs:
            out.obs["batch"] = out.obs["batch_num"].astype(str)
        else:
            out.obs["batch"] = "0"
    if "condition_name" not in out.obs:
        dose = out.obs["dose_val"] if "dose_val" in out.obs else "1+1"
        cell_type = out.obs["cell_line"] if "cell_line" in out.obs else out.obs["cell_type"]
        out.obs["condition_name"] = cell_type.astype(str) + "_" + out.obs["condition"].astype(str) + "_" + dose.astype(str)
    return out


def split_candidates(dataset: str, fold: int) -> list[Path]:
    """Return canonical split locations, including legacy cached artifacts."""
    return [
        args_split_root / dataset / f"fold_{fold}.json",
        args_split_root / dataset / f"fold_{fold}.pkl",
        Path("/scratch/saigum/DistributedscNOT/benchmark_runs/retrieval_otgenepert_task_benchmark")
        / "splits" / dataset / f"fold_{fold}.json",
        Path("/scratch/saigum/DistributedscNOT/benchmark_runs/fivefold_retrieval_prior_ablations")
        / "retrieval_only_metric_pretrain_three_datasets_v1" / "splits" / dataset / f"fold_{fold}.json",
        Path("/scratch/saigum/DistributedscNOT/benchmark_runs/fivefold_retrieval_prior_ablations")
        / "replogle_retrieval_family_v1" / "splits" / dataset / f"fold_{fold}.json",
        Path("/scratch/saigum/scLAMBDA/runs/fivefold_fixed_splits/sclambda_fixed_splits_20260801")
        / "splits" / dataset / f"fold_{fold}.json",
        Path("/scratch/saigum/TxPert/cache/fixed_splits")
        / dataset / f"fold_{fold}" / "splits" / "train_test_split.pkl",
    ]


def load_split_json(dataset: str, fold: int) -> dict[str, Any]:
    split_path = next((path for path in split_candidates(dataset, fold) if path.exists()), None)
    if split_path is None:
        searched = "\n  ".join(str(path) for path in split_candidates(dataset, fold))
        raise FileNotFoundError(f"No fixed split found for {dataset} fold {fold}. Searched:\n  {searched}")
    if split_path.suffix == ".pkl":
        with split_path.open("rb") as handle:
            payload = pickle.load(handle)
    else:
        with split_path.open() as handle:
            payload = json.load(handle)
    if "train" in payload:
        return payload
    if "train_conds" in payload:
        return {
            "train": payload["train_conds"],
            "val": payload["val_conds"],
            "test": payload["test_conds"],
        }
    raise ValueError(f"Unsupported split format in {split_path}")


def write_pickle(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(payload, handle)


def symlink_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.symlink(src, dst)
    except OSError:
        import shutil

        shutil.copy2(src, dst)


def build_txpert_config(
    *,
    dataset: str,
    fold: int,
    task_type: str,
    test_cell_type: str,
    train_cell_types: list[str],
    cache_path: Path,
    run_output_dir: Path,
    retrieval_enabled: bool,
    retrieval_top_k: int,
    retrieval_temperature: float,
) -> dict[str, Any]:
    return {
        "download_zenodo": False,
        "seed": 1,
        "match_cntr_for_eval": True,
        "mode": "train",
        "model": {
            "model_type": "txpert",
            "no_basal_model": False,
            "no_pert_model": False,
            "hidden_dim": 512,
            "latent_dim": 64,
            "dropout": 0.2,
            "use_batch_norm": True,
            "use_layer_norm": False,
            "omit_cntr": False,
            "mse_weight": 1,
            "slow_benchmark": False,
            "retrieval_enabled": retrieval_enabled,
            "retrieval_top_k": retrieval_top_k,
            "retrieval_temperature": retrieval_temperature,
            "cntr_model": {
                "model_type": "mlp",
                "rank": 16,
                "decode_latent": False,
                "use_batch_norm": True,
                "use_layer_norm": False,
            },
            "pert_model": {
                "model_type": "gnn",
                "layer_type": "gat_v2",
                "num_layers": 4,
                "hidden_dim": 128,
                "skip": "skip_cat",
                "dropout": 0.2,
                "num_heads": 2,
                "concat": True,
                "add_self_loops": True,
                "use_edge_weight": False,
                "use_struc_feat": False,
            },
        },
        "datamodule": {
            "mode": "train",
            "task_type": task_type,
            "cache_dir": str(cache_path.parent),
            "match_cntr": True,
            "avg_cntr": True,
            "batch_size": 64,
            "embed_cntr": True,
            "obsm_key": "X_aido_cell",
            "train_cell_types": train_cell_types,
            "val_cell_type": test_cell_type,
            "test_cell_type": test_cell_type,
            "suppress_cell_type_validation": True,
        },
        "graph": {
            "graph_cfg": {
                "graph1": {
                    "graph_type": "string",
                    "reduce2perts": True,
                    "norm_weights": False,
                    "mode": "top_20",
                    "p_downsample": 1.0,
                    "p_rewire_src": 0.0,
                    "p_rewire_tgt": 0.0,
                }
            }
        },
        "training": {
            "lr": 0.001,
            "min_lr": 0.0,
            "weight_decay": 0.0,
            "lr_scheduler_args": {},
            "max_epochs": 50,
            "default_root_dir": str(run_output_dir),
            "checkpoint_dir": str(run_output_dir / "checkpoints"),
            "monitor": "val_pearson_delta",
            "monitor_mode": "max",
            "save_top_k": 1,
            "save_last": True,
            "log_every_n_steps": 10,
        },
    }


def main() -> int:
    args = parse_args()
    run_root = args.run_root.resolve()
    cache_root = args.cache_root.resolve()
    distributed_cache_root = cache_root / "distributed_fixed_splits"
    txpert_cache_root = cache_root / "fixed_splits"
    global args_split_root
    args_split_root = args.split_root.resolve()

    manifest_rows: list[dict[str, Any]] = []

    for dataset in args.datasets:
        adata = normalize_adata(load_source_adata(dataset))
        shared_dataset_dir = distributed_cache_root / dataset
        shared_dataset_dir.mkdir(parents=True, exist_ok=True)
        shared_h5ad_path = shared_dataset_dir / "de_adata_test.h5ad"
        adata.write_h5ad(shared_h5ad_path)

        test_cell_type = DATASET_CELL_TYPE_OVERRIDES.get(
            dataset, str(adata.obs["cell_line"].iloc[0])
        )
        train_cell_types = [test_cell_type]

        for fold in args.folds:
            split_json = load_split_json(dataset, fold)
            cache_path = txpert_cache_root / dataset / f"fold_{fold}"
            splits_dir = cache_path / "splits"
            splits_dir.mkdir(parents=True, exist_ok=True)
            symlink_or_copy(shared_h5ad_path, cache_path / "de_adata_test.h5ad")
            write_pickle(splits_dir / "train_test_split.pkl", split_json)
            write_pickle(splits_dir / "subgroup.pkl", {"test_subgroup": {}})

            run_output_dir = run_root / "runs" / dataset / DEFAULT_MODEL / f"fold_{fold}"
            config_dir = run_root / "generated_configs" / dataset / DEFAULT_MODEL
            config_dir.mkdir(parents=True, exist_ok=True)
            config_path = config_dir / f"fold_{fold}.yaml"

            config_payload = build_txpert_config(
                dataset=dataset,
                fold=fold,
                task_type=f"fold_{fold}",
                test_cell_type=test_cell_type,
                train_cell_types=train_cell_types,
                cache_path=cache_path,
                run_output_dir=run_output_dir,
                retrieval_enabled=args.retrieval,
                retrieval_top_k=args.retrieval_top_k,
                retrieval_temperature=args.retrieval_temperature,
            )
            with config_path.open("w") as handle:
                yaml.safe_dump(config_payload, handle, sort_keys=False)

            manifest_rows.append(
                {
                    "dataset": dataset,
                    "model": DEFAULT_MODEL,
                    "fold": fold,
                    "generated_config_path": str(config_path),
                    "run_output_dir": str(run_output_dir),
                }
            )

    manifest_path = run_root / "generated_task_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w") as handle:
        json.dump(manifest_rows, handle, indent=2)

    print(f"Wrote {len(manifest_rows)} task configs to {run_root}")
    print(f"Manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
