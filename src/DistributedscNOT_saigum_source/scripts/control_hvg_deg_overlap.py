#!/usr/bin/env python3
"""Measure how many perturbation DEGs are retained by control-cell HVGs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc


SIZES = (64, 512, 1024, 2048)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets-root", type=Path, default=Path("datasets"))
    parser.add_argument("--output-dir", type=Path, default=Path("analysis/control_hvg_deg_overlap"))
    parser.add_argument("--deg-top", type=int, default=20)
    parser.add_argument(
        "--hvg-cellset",
        choices=["control", "all"],
        default="control",
        help="Cells used to rank HVGs: control-only (default) or the entire dataset.",
    )
    parser.add_argument(
        "--recompute-unresolved-deg",
        action="store_true",
        help="For malformed stored DEG IDs, recompute rank_genes_groups on the current matrix.",
    )
    return parser.parse_args()


def dataset_name(path: Path) -> str:
    return path.parent.parent.name


def hvg_order(adata: ad.AnnData, n_top_genes: int, cellset: str) -> list[str]:
    if cellset == "control":
        control_mask = adata.obs["condition"].astype(str).str.lower().eq("ctrl").to_numpy()
        if not control_mask.any():
            raise ValueError("No condition == 'ctrl' cells found")
        cells = adata[control_mask].to_memory()
    else:
        cells = adata.to_memory() if getattr(adata, "isbacked", False) else adata

    # Recompute uniformly rather than reusing Replogle's full-dataset marker,
    # so all datasets use the same Scanpy procedure.
    sc.pp.highly_variable_genes(
        cells,
        n_top_genes=min(n_top_genes, cells.n_vars),
        flavor="seurat",
        inplace=True,
    )
    hvg = cells.var.loc[cells.var["highly_variable"]].copy()
    # Scanpy's boolean marker is sufficient for membership; rank by normalized
    # dispersion when available to make the ordering deterministic.
    rank_col = "dispersions_norm" if "dispersions_norm" in hvg else "dispersions"
    hvg = hvg.sort_values(rank_col, ascending=False, kind="mergesort")
    # datasets.py resolves DEGs against var['ensembl_id']; use the same ID
    # coordinate for HVG membership rather than the var index/gene symbol.
    return hvg["ensembl_id"].astype(str).tolist()


def deg_records(adata: ad.AnnData, deg_top: int, recompute_unresolved: bool = False) -> list[dict]:
    if "rank_genes_groups_cov_all" not in adata.uns:
        raise ValueError("Missing uns['rank_genes_groups_cov_all']")
    if "condition" not in adata.obs or "condition_name" not in adata.obs:
        raise ValueError("Expected obs columns condition and condition_name")
    if "ensembl_id" not in adata.var:
        raise ValueError("Missing var['ensembl_id']")

    condition_names = adata.obs["condition_name"].astype(str)
    conditions = adata.obs["condition"].astype(str)
    gene_to_idx = {str(g): i for i, g in enumerate(adata.var["ensembl_id"].astype(str))}
    rows: list[dict] = []
    fallback_names = None
    needs_fallback = False
    if recompute_unresolved:
        for condition in pd.unique(conditions):
            if condition.lower() == "ctrl":
                continue
            cond_name = condition_names.loc[conditions.eq(condition)].iloc[0]
            ranked_probe = np.asarray(adata.uns["rank_genes_groups_cov_all"][cond_name]).astype(str)
            if not any(gene_id in gene_to_idx for gene_id in ranked_probe[:deg_top]):
                needs_fallback = True
                break
    if recompute_unresolved and needs_fallback:
        # Used only when the stored ranked IDs cannot be resolved against the
        # current var identifiers (Dixit's file has this legacy mismatch).
        fallback_adata = adata.to_memory() if getattr(adata, "isbacked", False) else adata
        sc.tl.rank_genes_groups(
            fallback_adata,
            groupby="condition",
            reference="ctrl",
            n_genes=deg_top,
            method="t-test",
            key_added="_control_hvg_deg_fallback",
        )
        fallback_names = fallback_adata.uns["_control_hvg_deg_fallback"]["names"]

    # This mirrors datasets.py: for each non-control condition, look up the
    # precomputed ranked Ensembl IDs and convert them to expression indices.
    for condition in pd.unique(conditions):
        if condition.lower() == "ctrl":
            continue
        cond_name = condition_names.loc[conditions.eq(condition)].iloc[0]
        ranked = np.asarray(adata.uns["rank_genes_groups_cov_all"][cond_name]).astype(str)
        deg_ids = []
        deg_indices = []
        for gene_id in ranked[:deg_top]:
            if gene_id in gene_to_idx and gene_id not in deg_ids:
                deg_ids.append(gene_id)
                deg_indices.append(gene_to_idx[gene_id])
        source = "stored_rank_genes_groups_cov_all"
        if not deg_ids and fallback_names is not None:
            # The fallback names are gene symbols; resolve them through the
            # same current var table, then compare by Ensembl IDs downstream.
            symbol_to_ensembl = {
                str(symbol): str(ensembl)
                for symbol, ensembl in zip(adata.var["gene_name"], adata.var["ensembl_id"])
                if str(ensembl) != "Not Found"
            }
            fallback_key = condition
            if fallback_names.dtype.names and fallback_key in fallback_names.dtype.names:
                fallback_ranked = np.asarray(fallback_names[fallback_key]).astype(str)
                for symbol in fallback_ranked[:deg_top]:
                    gene_id = symbol_to_ensembl.get(symbol)
                    if gene_id is not None and gene_id not in deg_ids:
                        deg_ids.append(gene_id)
                        deg_indices.append(gene_to_idx[gene_id])
                source = "recomputed_rank_genes_groups"
        rows.append(
            {
                "condition": condition,
                "condition_name": cond_name,
                "deg_ids": deg_ids,
                "deg_indices": deg_indices,
                "deg_source": source,
            }
        )
    return rows


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    paths = sorted(args.datasets_root.rglob("*.h5ad"))
    if not paths:
        raise SystemExit(f"No H5AD files under {args.datasets_root}")

    summary_rows = []
    perturbation_rows = []
    for path in paths:
        name = dataset_name(path)
        print(f"[{name}] reading {path}", flush=True)
        adata = ad.read_h5ad(path, backed="r")
        hvg_genes = hvg_order(adata, max(SIZES), args.hvg_cellset)
        degs = deg_records(adata, args.deg_top, args.recompute_unresolved_deg)

        dataset_row = {"dataset": name, "hvg_cellset": args.hvg_cellset, "n_hvg_genes": len(hvg_genes), "n_perturbations": len(degs)}
        all_deg_ids = set()
        all_hvg_hits = {size: 0 for size in SIZES}
        all_deg_count = 0
        for deg in degs:
            all_deg_ids.update(deg["deg_ids"])
            row = {"dataset": name, "hvg_cellset": args.hvg_cellset, "condition": deg["condition"], "condition_name": deg["condition_name"], "deg_source": deg["deg_source"], "n_degs": len(deg["deg_ids"])}
            all_deg_count += len(deg["deg_ids"])
            for size in SIZES:
                cutoff = set(hvg_genes[:size])
                hits = sum(gene in cutoff for gene in deg["deg_ids"])
                all_hvg_hits[size] += hits
                row[f"n_hvg_hits_{size}"] = hits
                row[f"pct_degs_in_hvg_{size}"] = 100.0 * hits / len(deg["deg_ids"]) if deg["deg_ids"] else np.nan
            perturbation_rows.append(row)

        for size in SIZES:
            cutoff = set(hvg_genes[:size])
            union_hits = len(all_deg_ids & cutoff)
            dataset_row[f"n_degs_total_{size}"] = all_deg_count
            dataset_row[f"n_hits_micro_{size}"] = all_hvg_hits[size]
            dataset_row[f"pct_degs_micro_{size}"] = 100.0 * all_hvg_hits[size] / all_deg_count if all_deg_count else np.nan
            dataset_row[f"n_unique_degs_{size}"] = len(all_deg_ids)
            dataset_row[f"n_unique_hits_{size}"] = union_hits
            dataset_row[f"pct_unique_degs_{size}"] = 100.0 * union_hits / len(all_deg_ids) if all_deg_ids else np.nan
            values = [r[f"pct_degs_in_hvg_{size}"] for r in perturbation_rows if r["dataset"] == name]
            dataset_row[f"pct_degs_macro_mean_{size}"] = float(np.nanmean(values)) if values else np.nan
        summary_rows.append(dataset_row)

        with (args.output_dir / f"{name}_control_hvg_genes.json").open("w") as handle:
            json.dump({"dataset": name, "hvg_cellset": args.hvg_cellset, "gene_order": hvg_genes}, handle, indent=2)
        print(f"[{name}] controls={int((adata.obs['condition'].astype(str).str.lower() == 'ctrl').sum())} hvg={len(hvg_genes)} perturbations={len(degs)}", flush=True)

    summary = pd.DataFrame(summary_rows)
    perturbations = pd.DataFrame(perturbation_rows)
    summary.to_csv(args.output_dir / "dataset_summary.csv", index=False)
    perturbations.to_csv(args.output_dir / "per_perturbation.csv", index=False)
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
