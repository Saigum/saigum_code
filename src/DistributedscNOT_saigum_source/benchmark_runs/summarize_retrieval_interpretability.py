#!/usr/bin/env python3
"""Summarize retrieval-interpretability CSVs produced by the analyzer."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


QUERY_KEYS = ["fold", "split", "query_gene", "control_repeat"]


def _spearman(left: pd.Series, right: pd.Series) -> float:
    frame = pd.concat([left, right], axis=1).dropna()
    if len(frame) < 3:
        return float("nan")
    left_rank = frame.iloc[:, 0].rank()
    right_rank = frame.iloc[:, 1].rank()
    if left_rank.nunique() < 2 or right_rank.nunique() < 2:
        return float("nan")
    return float(left_rank.corr(right_rank))


def _query_weight_stats(edges: pd.DataFrame) -> pd.DataFrame:
    keys = ["variant", *QUERY_KEYS, "topk"]
    rows = []
    for group_key, group in edges.groupby(keys, dropna=False):
        weights = group["retrieval_weight"].to_numpy(dtype=float)
        rows.append({
            **dict(zip(keys, group_key if isinstance(group_key, tuple) else [group_key])),
            "effective_k": float(1.0 / np.sum(weights * weights)),
            "top1_similarity": float(group.iloc[0]["similarity"]),
            "top1_bank_gene": group.sort_values("rank").iloc[0]["bank_gene"],
        })
    return pd.DataFrame(rows)


def _set_overlap(edges: pd.DataFrame, model_a: str, model_b: str, topk: int) -> dict[str, float]:
    subset = edges[edges["topk"] == topk]
    key_cols = [*QUERY_KEYS]
    a = subset[subset["variant"] == model_a].groupby(key_cols)["bank_gene"].apply(set)
    b = subset[subset["variant"] == model_b].groupby(key_cols)["bank_gene"].apply(set)
    common = sorted(set(a.index).intersection(b.index))
    if not common:
        return {"n_queries": 0, "top1_agreement": float("nan"), "jaccard": float("nan")}
    agreements = []
    jaccards = []
    for key in common:
        aa, bb = a.loc[key], b.loc[key]
        agreements.append(float(next(iter(aa)) == next(iter(bb))) if topk == 1 else float("nan"))
        union = aa | bb
        jaccards.append(len(aa & bb) / len(union) if union else float("nan"))
    return {
        "n_queries": len(common),
        "top1_agreement": float(np.nanmean(agreements)) if topk == 1 else float("nan"),
        "jaccard": float(np.nanmean(jaccards)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output_dir = args.output_dir or args.input_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    edges = pd.read_csv(args.input_dir / "retrieval_edges.csv")
    summaries = pd.read_csv(args.input_dir / "query_summaries.csv")
    raw = pd.read_csv(args.input_dir / "raw_source_edges.csv") if (args.input_dir / "raw_source_edges.csv").exists() else pd.DataFrame()

    query_stats = _query_weight_stats(edges)
    summary_group = ["variant", "split", "topk"]
    model_summary = (
        summaries.groupby(summary_group, dropna=False)
        .agg(
            n_queries=("query_gene", "nunique"),
            mean_selected_delta_cosine=("selected_delta_cosine", "mean"),
            mean_selected_delta_pearson=("selected_delta_pearson", "mean"),
            mean_selected_delta_mse=("selected_delta_mse", "mean"),
            mean_native_retrieved_delta_cosine=("retrieved_delta_cosine", "mean"),
            mean_native_retrieved_delta_pearson=("retrieved_delta_pearson", "mean"),
        )
        .reset_index()
    )
    query_agg = (
        query_stats.groupby(["variant", "split", "topk"], dropna=False)
        .agg(mean_effective_k=("effective_k", "mean"), mean_top1_similarity=("top1_similarity", "mean"))
        .reset_index()
    )
    model_summary = model_summary.merge(query_agg, on=summary_group, how="left")
    model_summary.to_csv(output_dir / "model_summary.csv", index=False)

    source_cols = [column for column in summaries.columns if column.startswith("source_weight_")]
    source_summary = summaries.groupby(["variant", "split"], dropna=False)[source_cols].agg(["mean", "std"]).reset_index()
    source_summary.to_csv(output_dir / "source_weight_summary.csv", index=False)

    overlap_rows = []
    variants = sorted(edges["variant"].unique())
    if len(variants) >= 2:
        for topk in sorted(edges["topk"].unique()):
            stats = _set_overlap(edges, variants[0], variants[1], int(topk))
            overlap_rows.append({"comparison": f"{variants[0]}_vs_{variants[1]}", "topk": topk, **stats})
    pd.DataFrame(overlap_rows).to_csv(output_dir / "model_overlap_summary.csv", index=False)

    if not raw.empty:
        raw_overlap_rows = []
        learned_keys = [*QUERY_KEYS, "topk"]
        for variant in variants:
            for source in sorted(raw["source"].unique()):
                for topk in (1, 4, 8):
                    learned = edges[(edges["variant"] == variant) & (edges["topk"] == topk)]
                    source_rows = raw[raw["source"] == source]
                    learned_sets = learned.groupby(learned_keys)["bank_gene"].apply(set)
                    source_sets = source_rows[source_rows["rank"] <= topk].groupby(QUERY_KEYS)["bank_gene"].apply(set)
                    common = [key for key in learned_sets.index if key[:-1] in source_sets.index]
                    values = []
                    for key in common:
                        reference = source_sets.loc[key[:-1]]
                        selected = learned_sets.loc[key]
                        values.append(len(selected & reference) / len(selected | reference))
                    raw_overlap_rows.append({
                        "variant": variant, "source": source, "topk": topk,
                        "n_queries": len(values), "mean_jaccard": float(np.mean(values)) if values else float("nan"),
                    })
        pd.DataFrame(raw_overlap_rows).to_csv(output_dir / "raw_source_overlap_summary.csv", index=False)

    top_genes = (
        edges.groupby(["variant", "split", "topk", "bank_gene"], dropna=False)
        .agg(rows=("query_gene", "size"), queries=("query_gene", "nunique"), mean_weight=("retrieval_weight", "mean"))
        .reset_index()
        .sort_values(["variant", "split", "topk", "rows"], ascending=[True, True, True, False])
    )
    top_genes.to_csv(output_dir / "retrieved_gene_frequency.csv", index=False)

    alignment = []
    for (variant, split, topk), group in edges.groupby(["variant", "split", "topk"], dropna=False):
        alignment.append({
            "variant": variant, "split": split, "topk": topk,
            "n_edges": len(group),
            "spearman_retrieval_similarity_vs_candidate_delta_cosine": _spearman(group["similarity"], group["candidate_delta_cosine"]),
            "spearman_retrieval_weight_vs_candidate_delta_cosine": _spearman(group["retrieval_weight"], group["candidate_delta_cosine"]),
        })
    pd.DataFrame(alignment).to_csv(output_dir / "retrieval_alignment_summary.csv", index=False)

    lines = ["# Adamson retrieval interpretability analytics", "", f"Input: `{args.input_dir}`", ""]
    lines.append("## Model and k summary\n")
    lines.append(model_summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    if overlap_rows:
        lines.extend(["", "## Cross-model overlap\n", pd.DataFrame(overlap_rows).to_string(index=False, float_format=lambda value: f"{value:.4f}")])
    lines.extend([
        "", "## Interpretation", "",
        "`selected_delta_*` evaluates the weighted top-k bank deltas for the requested k. "
        "`retrieved_delta_*` evaluates the checkpoint's native retrieval top-k. "
        "The overlap table measures whether the two models choose the same bank genes for identical fold/query keys. "
        "Raw-source overlap compares learned rankings with the unadapted LLM, Hig2Vec, GO, and STRING rankings.",
    ])
    (output_dir / "analytics_report.md").write_text("\n".join(lines) + "\n")
    print(f"Wrote analytics to {output_dir}")


if __name__ == "__main__":
    main()
