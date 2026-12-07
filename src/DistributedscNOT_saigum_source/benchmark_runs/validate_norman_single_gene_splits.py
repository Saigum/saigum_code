#!/usr/bin/env python3
"""Fail closed if the Norman five-fold benchmark is not single-gene-only.

The validator is intentionally independent of any model implementation.  It
checks the source H5AD labels and every split artifact before a training batch
is allowed to start.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import anndata as ad


def split_payload(path: Path) -> dict[str, list[str]]:
    with path.open() as handle:
        payload = json.load(handle)
    if {"train_conds", "val_conds", "test_conds"}.issubset(payload):
        return {
            "train": [str(value) for value in payload["train_conds"]],
            "val": [str(value) for value in payload["val_conds"]],
            "test": [str(value) for value in payload["test_conds"]],
        }
    if {"train", "val", "test"}.issubset(payload):
        return {key: [str(value) for value in payload[key]] for key in ("train", "val", "test")}
    raise ValueError(f"{path} does not contain a recognized split format")


def perturbation_gene(condition: str) -> str | None:
    parts = [part for part in str(condition).split("+") if part.lower() != "ctrl"]
    if len(parts) != 1:
        return None
    if not str(condition).lower().startswith("ctrl+"):
        return None
    return parts[0]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--h5ad", type=Path, required=True)
    parser.add_argument("--split-root", type=Path, required=True)
    parser.add_argument("--dataset", default="norman")
    parser.add_argument("--folds", nargs="+", type=int, default=list(range(5)))
    parser.add_argument("--audit-json", type=Path, default=None)
    args = parser.parse_args()

    adata = ad.read_h5ad(args.h5ad, backed="r")
    try:
        if "condition" not in adata.obs.columns:
            raise ValueError(f"{args.h5ad} has no obs['condition'] column")
        conditions = {str(value) for value in adata.obs["condition"].astype(str).unique()}
        bad_source = sorted(
            condition
            for condition in conditions
            if condition != "ctrl" and "+" not in condition
            or (condition != "ctrl" and perturbation_gene(condition) is None
                and len([part for part in condition.split("+") if part.lower() != "ctrl"]) <= 1)
        )
        # The source may contain valid multi-gene Norman conditions, but every
        # single-gene condition must use the canonical ctrl+X spelling.
        single_gene_source = {
            condition
            for condition in conditions
            if len([part for part in condition.split("+") if part.lower() != "ctrl"]) == 1
        }
        bad_single_gene_orientation = sorted(
            condition
            for condition in single_gene_source
            if condition != "ctrl" and perturbation_gene(condition) is None
        )
        if bad_source or bad_single_gene_orientation:
            raise ValueError(
                "Source H5AD contains noncanonical single-gene labels: "
                f"{sorted(set(bad_source + bad_single_gene_orientation))[:20]}"
            )

        true_genes = {perturbation_gene(condition) for condition in single_gene_source}
        true_genes.discard(None)
        true_conditions = {f"ctrl+{gene}" for gene in true_genes}
        audit: dict[str, Any] = {
            "h5ad": str(args.h5ad.resolve()),
            "split_root": str(args.split_root.resolve()),
            "dataset": args.dataset,
            "source_condition_count": len(conditions),
            "true_single_gene_count": len(true_conditions),
            "folds": [],
        }

        test_union: set[str] = set()
        for fold in args.folds:
            path = args.split_root / args.dataset / f"fold_{fold}.json"
            if not path.exists():
                raise FileNotFoundError(path)
            split = split_payload(path)
            split_genes: dict[str, set[str]] = {}
            for name, values in split.items():
                if "ctrl" not in values:
                    raise ValueError(f"{path}: {name} is missing ctrl")
                non_ctrl = set(values) - {"ctrl"}
                if len(non_ctrl) != len([value for value in values if value != "ctrl"]):
                    raise ValueError(f"{path}: {name} contains duplicate conditions")
                unknown = sorted(non_ctrl - true_conditions)
                if unknown:
                    raise ValueError(f"{path}: {name} contains non-single-gene/unknown labels {unknown[:20]}")
                split_genes[name] = {perturbation_gene(value) for value in non_ctrl}

            overlaps = {
                f"{left}_vs_{right}": sorted(split_genes[left] & split_genes[right])
                for left, right in (("train", "val"), ("train", "test"), ("val", "test"))
            }
            if any(overlaps.values()):
                raise ValueError(f"{path}: gene overlap across splits: {overlaps}")
            test_union.update(set(split["test"]) - {"ctrl"})
            audit["folds"].append(
                {
                    "fold": fold,
                    "path": str(path.resolve()),
                    "train_conditions": len(split["train"]) - 1,
                    "val_conditions": len(split["val"]) - 1,
                    "test_conditions": len(split["test"]) - 1,
                    "has_x_plus_ctrl": any(value.lower().endswith("+ctrl") for values in split.values() for value in values),
                }
            )

        if test_union != true_conditions:
            raise ValueError(
                "Test-fold union is not exactly the source single-gene set: "
                f"missing={sorted(true_conditions - test_union)[:20]}, "
                f"extra={sorted(test_union - true_conditions)[:20]}"
            )
        audit["test_union_matches_source"] = True
        if args.audit_json is not None:
            args.audit_json.parent.mkdir(parents=True, exist_ok=True)
            args.audit_json.write_text(json.dumps(audit, indent=2) + "\n")
        print(json.dumps(audit, indent=2))
        return 0
    finally:
        if getattr(adata, "file", None) is not None:
            adata.file.close()


if __name__ == "__main__":
    raise SystemExit(main())
