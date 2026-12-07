#!/usr/bin/env python3
"""Materialize a Norman H5AD containing ctrl and single-gene conditions only."""

from __future__ import annotations

import argparse
from pathlib import Path

import anndata as ad


def is_single_gene(condition: str) -> bool:
    parts = [part for part in str(condition).split("+") if part.lower() != "ctrl"]
    return str(condition) == "ctrl" or (
        len(parts) == 1 and str(condition).lower().startswith("ctrl+")
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.output.exists() and not args.force:
        print(f"Using existing single-gene H5AD: {args.output}")
        return 0

    source = ad.read_h5ad(args.input, backed="r")
    try:
        if "condition" not in source.obs.columns:
            raise ValueError(f"Missing obs['condition'] in {args.input}")
        keep = source.obs["condition"].astype(str).map(is_single_gene).to_numpy()
        filtered = source[keep].to_memory()
        filtered.uns["distributedscnot_single_gene_only"] = True
        filtered.uns["distributedscnot_source_h5ad"] = str(args.input.resolve())
        args.output.parent.mkdir(parents=True, exist_ok=True)
        filtered.write_h5ad(args.output)
        print(
            f"Wrote {args.output}: {filtered.n_obs} cells, {filtered.n_vars} genes, "
            f"{filtered.obs['condition'].astype(str).nunique()} conditions"
        )
        return 0
    finally:
        if getattr(source, "file", None) is not None:
            source.file.close()


if __name__ == "__main__":
    raise SystemExit(main())
