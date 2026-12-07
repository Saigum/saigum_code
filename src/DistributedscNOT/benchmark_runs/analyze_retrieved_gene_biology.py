#!/usr/bin/env python3
"""Analyze biological/network similarity of retrieved Adamson genes.

This is intentionally a standalone post-processing script.  It consumes the
CSV files emitted by ``analyze_retrieval_interpretability.py`` and the cached
GO/STRING interaction-profile tensors used by OTGenePert.  It does not alter
training or inference code.

The cached matrices are source-gene x expression-gene interaction profiles.
Consequently, the reported GO/STRING similarities are *network-profile*
similarities, not GO-term semantic similarities.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch


QUERY_KEYS = ["fold", "split", "query_gene", "control_repeat"]


# Broad, intentionally conservative modules for the recurrent top-8 genes.
# A gene is assigned to the first matching module.  These labels are for
# interpretation/reporting, not a replacement for an ontology enrichment test.
MODULES: dict[str, tuple[str, ...]] = {
    "ER translocation / signal recognition": (
        "SEC61A1", "SEC61B", "SEC61G", "SEC63", "SRP68", "SRP72", "SRPRB",
    ),
    "ER folding / stress / ERAD": (
        "DDRGK1", "DERL2", "HSPA5", "HYOU1", "MANF", "P4HB", "PDIA6",
        "SEL1L", "SYVN1",
    ),
    "Golgi / vesicle trafficking": (
        "COPB1", "COPZ1", "GBF1", "SCYL1", "SPCS2", "SPCS3", "TMED10",
        "TMED2", "YIPF5",
    ),
    "N-glycosylation / secretory pathway": (
        "DAD1", "DDOST", "OST4", "SLC35B1", "STT3A",
    ),
    "Mitochondrial import / organization": (
        "DNAJC19", "HSPA9", "SAMM50", "TIMM23", "TIMM44",
    ),
    "Translation / RNA / proteasome": (
        "ASCC3", "EIF2B2", "EIF2B3", "EIF2B4", "EIF2S1", "FARSB", "IARS2",
        "MRPL39", "PSMD4", "PPWD1", "XRN1",
    ),
    "UFM1 / ubiquitin-like protein quality control": (
        "NEDD8", "UFL1", "UFM1",
    ),
    "Metabolism / lipid / glycosylation substrate": (
        "CAD", "FECH", "GMPPB", "GNPNAT1", "HSD17B12", "IDH3A", "MTHFD1",
        "PTDSS1",
    ),
    "Cell-cycle / stress / signaling": (
        "BHLHE40", "CCND3", "CREB1", "DDIT3", "IER3IP1", "SOCS1",
    ),
    "Chromatin / transcription / other regulation": (
        "ARHGAP22", "CHERP", "KCTD16", "MRGBP", "TELO2", "TTI1", "TTI2",
        "ZNF326",
    ),
    "Cell-surface / membrane organization": ("AMIGO3", "SLC39A7", "TMEM167A"),
    "Other / not manually classified": (),
}


def classify_gene(gene: str) -> str:
    for module, genes in MODULES.items():
        if gene in genes:
            return module
    return "Other / not manually classified"


def cosine_matrix(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    normalized = matrix / np.maximum(norms, 1e-12)
    return normalized @ normalized.T


def _fmt_table(frame: pd.DataFrame, digits: int = 4) -> str:
    return frame.to_string(index=False, float_format=lambda value: f"{value:.{digits}f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--go-cache", type=Path, required=True)
    parser.add_argument("--string-cache", type=Path, required=True)
    parser.add_argument("--topk", type=int, default=8)
    parser.add_argument("--top-frequency", type=int, default=25)
    args = parser.parse_args()

    output_dir = args.output_dir or args.input_dir / "biology"
    output_dir.mkdir(parents=True, exist_ok=True)
    edges = pd.read_csv(args.input_dir / "retrieval_edges.csv")
    edges = edges[edges["topk"] == args.topk].copy()
    if edges.empty:
        raise ValueError(f"No rows with topk={args.topk}")

    genes = sorted(set(edges["query_gene"].astype(str)) | set(edges["bank_gene"].astype(str)))
    go = torch.load(args.go_cache, map_location="cpu", weights_only=False).numpy()
    string = torch.load(args.string_cache, map_location="cpu", weights_only=False).numpy()
    if go.shape[0] != len(genes) or string.shape[0] != len(genes):
        raise ValueError(
            f"Cache rows ({go.shape[0]}, {string.shape[0]}) do not match the {len(genes)} genes "
            "in the retrieval output. Use caches generated for the same dataset/configuration."
        )
    gene_to_idx = {gene: idx for idx, gene in enumerate(genes)}
    go_cos = cosine_matrix(go)
    string_cos = cosine_matrix(string)
    combined_cos = np.nanmean(np.stack([go_cos, string_cos]), axis=0)

    edges["go_profile_cosine"] = [
        go_cos[gene_to_idx[q], gene_to_idx[b]] for q, b in zip(edges.query_gene, edges.bank_gene)
    ]
    edges["string_profile_cosine"] = [
        string_cos[gene_to_idx[q], gene_to_idx[b]] for q, b in zip(edges.query_gene, edges.bank_gene)
    ]
    edges["network_profile_cosine"] = [
        combined_cos[gene_to_idx[q], gene_to_idx[b]] for q, b in zip(edges.query_gene, edges.bank_gene)
    ]
    edges["retrieved_module"] = edges["bank_gene"].map(classify_gene)
    edges.to_csv(output_dir / "topk_retrieval_functional_edges.csv", index=False)

    # The baseline is the mean similarity from each query to all other genes
    # in the 75-gene perturbation universe.  It is a broad reference, not a
    # fold-specific bank baseline, because the analyzer only writes the top 16
    # rows and therefore does not retain every bank candidate.
    baseline_rows = []
    query_keys = ["variant", "split", *QUERY_KEYS]
    for key, group in edges.groupby(query_keys, dropna=False):
        query = str(group.iloc[0]["query_gene"])
        qidx = gene_to_idx[query]
        others = [idx for gene, idx in gene_to_idx.items() if gene != query]
        selected = group.sort_values("rank").head(args.topk)
        selected_idx = [gene_to_idx[str(gene)] for gene in selected["bank_gene"]]
        row = dict(zip(query_keys, key if isinstance(key, tuple) else [key]))
        for label, matrix in [
            ("go", go_cos), ("string", string_cos), ("network", combined_cos)
        ]:
            all_values = matrix[qidx, others]
            selected_values = matrix[qidx, selected_idx]
            row[f"{label}_selected_mean"] = float(np.mean(selected_values))
            row[f"{label}_universe_mean"] = float(np.mean(all_values))
            row[f"{label}_selected_minus_universe"] = float(np.mean(selected_values) - np.mean(all_values))
            row[f"{label}_selected_percentile"] = float(
                np.mean([np.mean(all_values <= value) for value in selected_values])
            )
        row["mean_retrieval_similarity"] = float(selected["similarity"].mean())
        row["mean_retrieval_weight"] = float(selected["retrieval_weight"].mean())
        baseline_rows.append(row)
    query_summary = pd.DataFrame(baseline_rows)
    query_summary.to_csv(output_dir / "functional_similarity_query_summary.csv", index=False)

    grouped = []
    for (variant, split), group in edges.groupby(["variant", "split"], dropna=False):
        selected = group
        row = {"variant": variant, "split": split, "n_edges": len(selected), "n_queries": selected["query_gene"].nunique()}
        for col in ["go_profile_cosine", "string_profile_cosine", "network_profile_cosine"]:
            row[f"mean_{col}"] = float(selected[col].mean())
        for col in ["go", "string", "network"]:
            row[f"mean_{col}_selected_minus_universe"] = float(
                query_summary[(query_summary["variant"] == variant) & (query_summary["split"] == split)][
                    f"{col}_selected_minus_universe"
                ].mean()
            )
            row[f"mean_{col}_selected_percentile"] = float(
                query_summary[(query_summary["variant"] == variant) & (query_summary["split"] == split)][
                    f"{col}_selected_percentile"
                ].mean()
            )
        grouped.append(row)
    functional_summary = pd.DataFrame(grouped)
    functional_summary.to_csv(output_dir / "functional_similarity_summary.csv", index=False)

    frequency = (
        edges.groupby(["variant", "split", "bank_gene"], dropna=False)
        .agg(top8_rows=("query_gene", "size"), distinct_queries=("query_gene", "nunique"),
             mean_rank=("rank", "mean"), mean_similarity=("similarity", "mean"),
             mean_network_profile_cosine=("network_profile_cosine", "mean"),
             mean_go_profile_cosine=("go_profile_cosine", "mean"),
             mean_string_profile_cosine=("string_profile_cosine", "mean"))
        .reset_index()
    )
    frequency["module"] = frequency["bank_gene"].map(classify_gene)
    frequency = frequency.sort_values(["variant", "split", "top8_rows", "mean_rank"], ascending=[True, True, False, True])
    frequency.to_csv(output_dir / "top8_retrieved_gene_frequency_with_modules.csv", index=False)

    module_summary = (
        frequency.groupby(["variant", "split", "module"], dropna=False)
        .agg(genes=("bank_gene", "nunique"), top8_rows=("top8_rows", "sum"),
             mean_network_profile_cosine=("mean_network_profile_cosine", "mean"))
        .reset_index()
    )
    module_summary.to_csv(output_dir / "top8_module_summary.csv", index=False)

    # Report only the most recurrent genes, but retain the full CSV above.
    report_lines = [
        "# Biological interpretation of retrieved Adamson genes",
        "",
        f"Input: `{args.input_dir}`; selected top-k: `{args.topk}`.",
        "",
        "The GO and STRING caches are interaction profiles. Their cosine values measure "
        "similarity of network neighborhoods, not direct GO-term semantic similarity.",
        "",
        "## Network-functional similarity",
        "",
        _fmt_table(functional_summary),
        "",
        "The universe baseline is the mean query-to-other-gene profile cosine over the "
        "75-gene perturbation universe. Positive selected-minus-universe values mean "
        "retrieval favors network-neighbor-like genes relative to that broad baseline.",
        "",
        "## Recurrent top-8 genes and modules",
        "",
    ]
    for (variant, split), group in frequency.groupby(["variant", "split"], dropna=False):
        report_lines.append(f"### {variant} / {split}")
        report_lines.append("")
        report_lines.append(_fmt_table(group.head(args.top_frequency)[[
            "bank_gene", "top8_rows", "distinct_queries", "mean_rank", "module",
            "mean_network_profile_cosine",
        ]], digits=3))
        report_lines.append("")
    report_lines.extend([
        "## Interpretation guardrails",
        "",
        "1. A recurrent retrieved gene is a model-selected bank hub; it is not necessarily "
        "a biological partner of every query gene.",
        "2. Module labels are broad manual annotations intended to organize the recurrent "
        "genes. Formal GO/Reactome enrichment should be run on the top-8 gene sets with "
        "a fold-aware background before making pathway-level claims.",
        "3. The strongest evidence for query-specific biological retrieval is enrichment "
        "of selected pairs for high network-profile similarity, together with low-frequency "
        "or query-specific retrievals. High frequency alone mainly indicates a shared hub.",
    ])
    (output_dir / "biological_interpretation.md").write_text("\n".join(report_lines) + "\n")
    print(f"Wrote biological analysis to {output_dir}")


if __name__ == "__main__":
    main()
