#!/usr/bin/env python3

from __future__ import annotations

import argparse
import os
from pathlib import Path


os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import scanpy as sc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute highly variable genes for all .h5ad datasets under a root directory."
    )
    parser.add_argument(
        "--datasets-root",
        type=Path,
        default=Path("datasets"),
        help="Root directory to scan for .h5ad files.",
    )
    parser.add_argument(
        "--n-top-genes",
        type=int,
        default=2000,
        help="Number of HVGs to keep.",
    )
    parser.add_argument(
        "--flavor",
        default="seurat",
        choices=["seurat", "cell_ranger", "seurat_v3"],
        help="Scanpy HVG flavor. Default uses a log-data compatible method.",
    )
    parser.add_argument(
        "--batch-key",
        default=None,
        help="Optional obs column for batch-aware HVG selection.",
    )
    parser.add_argument(
        "--min-cells",
        type=int,
        default=3,
        help="Minimum detected cells per gene before HVG computation.",
    )
    parser.add_argument(
        "--min-genes",
        type=int,
        default=200,
        help="Minimum detected genes per cell before HVG computation.",
    )
    parser.add_argument(
        "--output-suffix",
        default="",
        help="Optional suffix for output files, e.g. '_hvg'. Empty string overwrites in place.",
    )
    return parser.parse_args()


def find_h5ad_files(root: Path) -> list[Path]:
    return sorted(path for path in root.rglob("*.h5ad") if path.is_file())


def compute_hvg_for_file(
    path: Path,
    *,
    n_top_genes: int,
    flavor: str,
    batch_key: str | None,
    min_cells: int,
    min_genes: int,
    output_suffix: str,
) -> None:
    print(f"[read] {path}")
    adata = sc.read_h5ad(path)
    original_shape = adata.shape

    # Match the repo's existing filtering step before downstream training.
    sc.pp.filter_genes(adata, min_cells=min_cells)
    sc.pp.filter_cells(adata, min_genes=min_genes)

    effective_batch_key = batch_key if batch_key in adata.obs.columns else None
    if batch_key is not None and effective_batch_key is None:
        print(f"[warn] {path}: batch key '{batch_key}' not found, computing without batching")

    sc.pp.highly_variable_genes(
        adata,
        n_top_genes=n_top_genes,
        flavor=flavor,
        batch_key=effective_batch_key,
        inplace=True,
    )

    hvg_count = int(adata.var["highly_variable"].sum())
    output_path = path if not output_suffix else path.with_name(f"{path.stem}{output_suffix}{path.suffix}")
    adata.write_h5ad(output_path)
    print(
        f"[wrote] {output_path} | original_shape={original_shape} "
        f"filtered_shape={adata.shape} hvg_count={hvg_count}"
    )


def main() -> None:
    args = parse_args()
    paths = find_h5ad_files(args.datasets_root)
    if not paths:
        raise SystemExit(f"No .h5ad files found under {args.datasets_root}")

    for path in paths:
        compute_hvg_for_file(
            path,
            n_top_genes=args.n_top_genes,
            flavor=args.flavor,
            batch_key=args.batch_key,
            min_cells=args.min_cells,
            min_genes=args.min_genes,
            output_suffix=args.output_suffix,
        )


if __name__ == "__main__":
    main()
