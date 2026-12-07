#!/usr/bin/env python3
"""Prepare scLAMBDA runs on the fixed DistributedscNOT five-fold splits.

Existing split files are always preferred.  If a split artifact is missing,
the script deterministically reconstructs the canonical DistributedscNOT split
(seed 0, five shuffled folds, 10% validation), rather than choosing a new split.
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any


DATASETS = ("norman",)
DATASET_ALIASES = {"replogle_62": "replogle_k562_essential"}
DEFAULT_SPLIT_ROOT = Path(
    "/scratch/saigum/DistributedscNOT/benchmark_runs/retrieval_otgenepert_task_benchmark/splits"
)
DEFAULT_DATA_ROOT = Path("/scratch/saigum/DistributedscNOT/datasets")
DEFAULT_RUN_ROOT = Path("/scratch/saigum/scLAMBDA/runs/fivefold_fixed_splits/sclambda_norman_fixed_20260907")
DEFAULT_EMBEDDINGS = Path("/scratch/saigum/DistributedscNOT/gembeddings/hig2vec_human_1000dim.pth")


def canonical_dataset(name: str) -> str:
    return DATASET_ALIASES.get(name, name)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS))
    parser.add_argument("--folds", nargs="+", type=int, default=list(range(5)))
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--split-root", type=Path, default=DEFAULT_SPLIT_ROOT)
    parser.add_argument("--gene-embeddings", type=Path, default=DEFAULT_EMBEDDINGS)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    return parser.parse_args()


def dataset_path(data_root: Path, dataset: str) -> Path:
    return data_root / dataset / dataset / "perturb_processed_embeddings.h5ad"


def locate_data_path(data_root: Path, dataset: str) -> Path:
    candidates = [
        dataset_path(data_root, dataset),
        Path("/scratch/saigum/TxPert/cache/distributed_fixed_splits") / dataset / "de_adata_test.h5ad",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    searched = "\n  ".join(str(path) for path in candidates)
    raise FileNotFoundError(f"Missing dataset for {dataset}. Searched:\n  {searched}")


def split_candidates(split_root: Path, dataset: str, fold: int) -> list[Path]:
    # The first entry is the TxPert source layout.  The remaining entries keep
    # this compatible with the retrieval benchmark layouts already in the repo.
    return [
        split_root / dataset / f"fold_{fold}.json",
        split_root / dataset / f"fold_{fold}.pkl",
        Path("/scratch/saigum/DistributedscNOT/benchmark_runs/retrieval_otgenepert_task_benchmark")
        / "splits" / dataset / f"fold_{fold}.json",
        Path("/scratch/saigum/DistributedscNOT/benchmark_runs/fivefold_retrieval_prior_ablations")
        / "replogle_retrieval_family_v1" / "splits" / dataset / f"fold_{fold}.json",
        Path("/scratch/saigum/scLAMBDA/runs/fivefold_fixed_splits/sclambda_fixed_splits_20260801")
        / "splits" / dataset / f"fold_{fold}.json",
        Path("/scratch/saigum/TxPert/cache/fixed_splits")
        / dataset / f"fold_{fold}" / "splits" / "train_test_split.pkl",
    ]


def locate_split(split_root: Path, dataset: str, fold: int) -> Path:
    for candidate in split_candidates(split_root, dataset, fold):
        if candidate.exists():
            return candidate
    searched = "\n  ".join(str(path) for path in split_candidates(split_root, dataset, fold))
    raise FileNotFoundError(f"No premade split found for {dataset} fold {fold}. Searched:\n  {searched}")


def load_split(path: Path) -> dict[str, list[str]]:
    if path.suffix == ".pkl":
        with path.open("rb") as handle:
            payload = pickle.load(handle)
    else:
        with path.open() as handle:
            payload = json.load(handle)
    if {"train", "val", "test"}.issubset(payload):
        return {key: [str(value) for value in payload[key]] for key in ("train", "val", "test")}
    if {"train_conds", "val_conds", "test_conds"}.issubset(payload):
        return {
            "train": [str(value) for value in payload["train_conds"]],
            "val": [str(value) for value in payload["val_conds"]],
            "test": [str(value) for value in payload["test_conds"]],
        }
    raise ValueError(f"Unsupported split format: {path}")


def reconstruct_split(data_path: Path, dataset: str, fold: int) -> dict[str, list[str]]:
    """Reproduce DistributedscNOT's benchmark split generator exactly."""
    import anndata as ad
    from sklearn.model_selection import KFold, train_test_split

    adata = ad.read_h5ad(data_path, backed="r")
    try:
        conditions = sorted(
            str(condition)
            for condition in adata.obs["condition"].astype(str).unique()
            if str(condition) != "ctrl"
        )
    finally:
        if getattr(adata, "file", None) is not None:
            adata.file.close()

    if dataset == "norman":
        conditions = [
            condition
            for condition in conditions
            if len([part for part in condition.split("+") if part.lower() != "ctrl"]) <= 1
        ]

    kfold = KFold(n_splits=5, shuffle=True, random_state=0)
    folds = list(kfold.split(conditions))
    train_val_indices, test_indices = folds[fold]
    train_val = [conditions[index] for index in train_val_indices]
    test = [conditions[index] for index in test_indices]
    train, val = train_test_split(
        train_val,
        test_size=0.1,
        random_state=fold,
        shuffle=True,
    )
    return {
        "train": sorted(set(train) | {"ctrl"}),
        "val": sorted(set(val) | {"ctrl"}),
        "test": sorted(set(test) | {"ctrl"}),
    }


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(payload, handle, indent=2)


def main() -> int:
    args = parse_args()
    run_root = args.run_root.resolve()
    manifest: list[dict[str, Any]] = []

    for requested_dataset in args.datasets:
        dataset = canonical_dataset(requested_dataset)
        if dataset not in DATASETS:
            raise ValueError(f"Unknown dataset {requested_dataset!r}; choices: {', '.join(DATASETS)}")
        data_path = locate_data_path(args.data_root.resolve(), dataset)
        for fold in args.folds:
            try:
                source_split = locate_split(args.split_root.resolve(), dataset, fold)
            except FileNotFoundError:
                split = reconstruct_split(data_path, dataset, fold)
                split_source = "reconstructed_from_canonical_rules"
            else:
                split = load_split(source_split)
                split_source = str(source_split)
            split_path = run_root / "splits" / dataset / f"fold_{fold}.json"
            write_json(split_path, split)
            output_dir = run_root / "runs" / dataset / f"fold_{fold}"
            manifest.append(
                {
                    "dataset": dataset,
                    "fold": fold,
                    "data_path": str(data_path),
                    "split_path": str(split_path),
                    "split_source": split_source,
                    "gene_embeddings": str(args.gene_embeddings.resolve()),
                    "run_output_dir": str(output_dir),
                }
            )

    manifest_path = run_root / "generated_task_manifest.json"
    write_json(manifest_path, manifest)
    print(f"Wrote {len(manifest)} scLAMBDA tasks to {run_root}")
    print(f"Manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


