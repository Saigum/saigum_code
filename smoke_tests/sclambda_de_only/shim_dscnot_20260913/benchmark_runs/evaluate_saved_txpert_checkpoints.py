# SMOKE-TEST SHIM, not a full file. Rebuilt 2026-10-21 for smoke_tests/sclambda_de_only.
# The 2026-09-13 DE-only recompute imports only build_condition_to_de_idx and valid_de_gene_indices from
# gnode071 /scratch/saigum/DistributedscNOT/benchmark_runs/evaluate_saved_txpert_checkpoints.py. That file at that date is
# lost: every surviving copy (d44cb813, 4fdc7065, 335525c8) lacks the `single_gene` kw the DE-only script passes.
# Source: codex transcript /home2/saigum/.codex/sessions/2026/09/07/rollout-2026-09-07T15-48-57-01a07b60-d0ee-7cc0-b70f-ae74be5f096d.jsonl
#   line 1622 (2026-09-13T15:16:08Z): `sed -n '158,205p' DistributedscNOT/benchmark_runs/evaluate_saved_txpert_checkpoints.py`
#            -> pre-patch build_condition_to_de_idx (copied verbatim below, lines 161-197 of the original)
#   line 1625/1626 (2026-09-13T15:16:24Z): apply_patch adding `*, single_gene: bool = False` and the single-gene key collapse
#            (replayed below; patch_apply_end confirms it applied to /scratch/saigum/DistributedscNOT/... at @@ -163 / -187)
#   valid_de_gene_indices / parse_condition_from_condition_name: identical text in the same transcript (lines 1222, 48) and d44cb813.
# Differences vs d44cb813 build_condition_to_de_idx: no de-duplication of indices, and the single_gene kw.
from __future__ import annotations

import anndata as ad
import numpy as np


def valid_de_gene_indices(de_idx, upper_bound: int) -> np.ndarray:
    indices = np.asarray(de_idx, dtype=np.int64).reshape(-1)
    return indices[(indices >= 0) & (indices < upper_bound)]


def parse_condition_from_condition_name(condition_name: str) -> str:
    parts = str(condition_name).split("_")
    if len(parts) < 3:
        raise ValueError(f"Unexpected condition_name format: {condition_name}")
    return parts[1]


def build_condition_to_de_idx(
    adata: ad.AnnData,
    n_genes: int = 20,
    *,
    single_gene: bool = False,
) -> dict[str, np.ndarray]:
    """Map each condition's ranked DE genes to expression-column indices.

    The stored ``rank_genes_groups_cov_all`` arrays are often Ensembl IDs,
    while ``adata.var_names`` may contain gene symbols. Resolve both
    ``var_names`` and the common ``gene_name``/``ensembl_id`` columns. The
    benchmark DE metrics use the top 20 ranked genes, matching the
    ``PerturbationDataset(num_degenes=20)`` convention.
    """
    rank_groups = adata.uns.get("rank_genes_groups_cov_all", {})
    identifier_to_idx: dict[str, int] = {
        str(gene): i for i, gene in enumerate(adata.var_names)
    }
    for column in ("gene_name", "ensembl_id"):
        if column not in adata.var:
            continue
        for i, gene in enumerate(adata.var[column].astype(str).to_numpy()):
            if gene not in {"nan", "None"}:
                identifier_to_idx.setdefault(gene, i)
    out: dict[str, np.ndarray] = {}
    if not hasattr(rank_groups, "keys"):
        return out
    for key in rank_groups.keys():
        condition = parse_condition_from_condition_name(str(key))
        if single_gene:
            condition = next(
                (part for part in condition.split("+") if part.lower() != "ctrl"),
                "ctrl",
            )
        ranked = np.asarray(rank_groups[key]).reshape(-1)[:n_genes]
        indices = [
            identifier_to_idx[str(gene)]
            for gene in ranked
            if str(gene) in identifier_to_idx
        ]
        if indices:
            out[condition] = np.asarray(indices, dtype=np.int64)
    return out
