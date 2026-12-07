#!/usr/bin/env python3
"""Train one scLAMBDA model on one premade fixed split."""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--fold", required=True, type=int)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--split-path", type=Path, required=True)
    parser.add_argument("--gene-embeddings", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--latent-dim", type=int, default=30)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--lambda-mi", type=float, default=200.0)
    parser.add_argument(
        "--retrieval",
        action="store_true",
        help="Enable gated Top-K retrieval of training perturbation deltas",
    )
    parser.add_argument("--retrieval-top-k", type=int, default=5)
    parser.add_argument("--retrieval-temperature", type=float, default=0.1)
    return parser.parse_args()


def canonical_condition(condition: str, *, single_gene: bool) -> str:
    parts = [part for part in str(condition).split("+") if part]
    if single_gene:
        perturbation_genes = [part for part in parts if part.lower() != "ctrl"]
        return perturbation_genes[0] if perturbation_genes else "ctrl"
    return "+".join(parts) if parts else "ctrl"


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


def load_gene_embeddings(path: Path) -> dict[str, np.ndarray]:
    suffix = path.suffix.lower()
    if suffix in {".pkl", ".pickle"}:
        with path.open("rb") as handle:
            payload = pickle.load(handle)
    elif suffix == ".npy":
        payload = np.load(path, allow_pickle=True)
        if isinstance(payload, np.ndarray) and payload.shape == ():
            payload = payload.item()
    elif suffix in {".pt", ".pth"}:
        import torch

        try:
            payload = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:  # torch <= 1.13 has no weights_only argument.
            payload = torch.load(path, map_location="cpu")
    else:
        raise ValueError(f"Unsupported gene embedding file: {path}")

    if isinstance(payload, dict) and "embeddings" in payload and "objects" in payload:
        payload = {
            str(name): vector
            for name, vector in zip(payload["objects"], payload["embeddings"])
            if ":" not in str(name)
        }
    if not isinstance(payload, dict):
        raise ValueError("Gene embeddings must be a dict or a checkpoint containing objects/embeddings")

    result: dict[str, np.ndarray] = {}
    for name, vector in payload.items():
        array = vector.detach().cpu().numpy() if hasattr(vector, "detach") else np.asarray(vector)
        if array.ndim != 1:
            continue
        result[str(name)] = array.astype(np.float32, copy=False)
    if not result:
        raise ValueError(f"No one-dimensional gene embeddings found in {path}")
    dimensions = {array.shape[0] for array in result.values()}
    if len(dimensions) != 1:
        raise ValueError(f"Gene embeddings have inconsistent dimensions: {sorted(dimensions)}")
    return result


def prepare_adata(
    path: Path,
    split: dict[str, list[str]],
    *,
    single_gene: bool,
    drop_unassigned: bool = False,
):
    import anndata as ad
    from scipy import sparse

    adata = ad.read_h5ad(path)
    adata = adata.copy()
    if "condition" not in adata.obs:
        raise KeyError(f"{path} has no obs['condition'] column")
    adata.obs["condition"] = [
        canonical_condition(value, single_gene=single_gene) for value in adata.obs["condition"]
    ]
    if sparse.issparse(adata.X):
        adata.X = adata.X.toarray()
    adata.X = np.asarray(adata.X, dtype=np.float32)
    if "gene_name" not in adata.var:
        adata.var["gene_name"] = adata.var_names.astype(str)

    split_map: dict[str, str] = {}
    for split_name in ("train", "val", "test"):
        for condition in split[split_name]:
            normalized = canonical_condition(condition, single_gene=single_gene)
            # DistributedscNOT includes the shared control condition in every
            # split. AnnData rows can only receive one label, so controls are
            # assigned to training and omitted from the val/test row masks.
            if normalized == "ctrl":
                if split_name == "train":
                    split_map[normalized] = "train"
                continue
            previous = split_map.setdefault(normalized, split_name)
            if previous != split_name:
                raise ValueError(f"Condition {normalized!r} appears in both {previous} and {split_name}")
    adata.obs["split"] = adata.obs["condition"].map(split_map)
    if adata.obs["split"].isna().any():
        unassigned = adata.obs["split"].isna()
        missing = sorted(adata.obs.loc[unassigned, "condition"].unique())
        if not drop_unassigned:
            raise ValueError(f"Dataset contains conditions absent from the fixed split: {missing[:10]}")
        print(
            f"Warning: dropping {int(unassigned.sum())} cells from conditions absent "
            f"from the fixed split ({len(missing)} conditions), e.g. {missing[:10]}"
        )
        # AnnData supports positional/boolean indexing, not pandas .loc.\n        adata = adata[~unassigned].copy()
    return adata


def main() -> int:
    args = parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("epochs and batch-size must be positive")
    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from sclambda.model import Model

    single_gene = args.dataset in {"replogle_k562_essential", "replogle_rpe1_essential", "replogle_62"}
    split = load_split(args.split_path)
    # The canonical Norman fixed splits intentionally benchmark the
    # single-gene subset.  The source Norman file also contains combinatorial
    # conditions, which are not represented in those splits; exclude those
    # rows rather than allowing them to invalidate every fold.
    adata = prepare_adata(
        args.data_path,
        split,
        single_gene=single_gene,
        drop_unassigned=args.dataset == "norman",
    )
    gene_embeddings = load_gene_embeddings(args.gene_embeddings)

    genes = {
        gene
        for condition in adata.obs["condition"].unique()
        for gene in str(condition).split("+")
        if gene != "ctrl"
    }
    missing = sorted(genes - set(gene_embeddings))
    if missing:
        embedding_dim = next(iter(gene_embeddings.values())).shape[0]
        print(
            f"Warning: zero-filling {len(missing)} missing gene embeddings "
            f"(dimension={embedding_dim}), e.g. {missing[:10]}"
        )
        for gene in missing:
            gene_embeddings[gene] = np.zeros(embedding_dim, dtype=np.float32)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    metadata: dict[str, Any] = {
        "dataset": args.dataset,
        "fold": args.fold,
        "data_path": str(args.data_path),
        "split_path": str(args.split_path),
        "gene_embeddings": str(args.gene_embeddings),
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "latent_dim": args.latent_dim,
        "hidden_dim": args.hidden_dim,
        "lambda_mi": args.lambda_mi,
        "retrieval": args.retrieval,
        "retrieval_top_k": args.retrieval_top_k,
        "retrieval_temperature": args.retrieval_temperature,
        "multi_gene": not single_gene,
        "n_cells": int(adata.n_obs),
        "n_genes": int(adata.n_vars),
        "split_cell_counts": {
            key: int((adata.obs["split"] == key).sum()) for key in ("train", "val", "test")
        },
    }
    with (args.output_dir / "run_metadata.json").open("w") as handle:
        json.dump(metadata, handle, indent=2)

    model = Model(
        adata,
        gene_embeddings,
        split_name="split",
        latent_dim=args.latent_dim,
        hidden_dim=args.hidden_dim,
        training_epochs=args.epochs,
        batch_size=args.batch_size,
        lambda_MI=args.lambda_mi,
        seed=args.seed,
        model_path=str(args.output_dir / "model"),
        multi_gene=not single_gene,
        retrieval_enabled=args.retrieval,
        retrieval_top_k=args.retrieval_top_k,
        retrieval_temperature=args.retrieval_temperature,
    )
    model.train()
    print(f"Finished scLAMBDA {args.dataset} fold {args.fold}: {args.output_dir / 'model' / 'ckpt.pth'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


