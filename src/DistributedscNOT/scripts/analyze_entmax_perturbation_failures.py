#!/usr/bin/env python3
"""Analyze condition-level retrieval failures from saved Entmax diagnostics.

This deliberately analyzes the retrieved delta prior, not the neural residual. The
current runs did not persist per-cell predictions, while diagnostics contain every
bank weight. A top-8 truncation is included as a controlled operator comparison;
it is not presented as output from the archived hard-top-k checkpoint.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import sparse


DATASETS = (
    "adamson",
    "dixit",
    "norman",
    "replogle_k562_essential",
    "replogle_rpe1_essential",
)


def _decode(values: np.ndarray) -> list[str]:
    return [value.decode() if isinstance(value, bytes) else str(value) for value in values]


def condition_means(path: Path) -> tuple[list[str], np.ndarray]:
    """Load X and reproduce the repository's detection-based QC before grouping."""
    with h5py.File(path, "r") as handle:
        group = handle["X"]
        shape = tuple(int(value) for value in group.attrs["shape"])
        matrix = sparse.csr_matrix(
            (group["data"][:], group["indices"][:], group["indptr"][:]),
            shape=shape,
        )
        condition_group = handle["obs"]["condition"]
        categories = _decode(condition_group["categories"][:])
        codes = condition_group["codes"][:].astype(np.int64, copy=False)

    # perform_qc_log_data first removes genes seen in <3 cells, then cells with
    # <200 retained genes. These masks are normally all-true but are reproduced.
    gene_mask = np.asarray(matrix.getnnz(axis=0)).ravel() >= 3
    matrix = matrix[:, gene_mask]
    cell_mask = np.asarray(matrix.getnnz(axis=1)).ravel() >= 200
    matrix = matrix[cell_mask]
    codes = codes[cell_mask]

    n_conditions = len(categories)
    selector = sparse.csr_matrix(
        (np.ones(len(codes), dtype=np.float32), (codes, np.arange(len(codes)))),
        shape=(n_conditions, len(codes)),
    )
    counts = np.bincount(codes, minlength=n_conditions).astype(np.float32)
    means = (selector @ matrix).toarray().astype(np.float32, copy=False)
    means /= np.maximum(counts[:, None], 1.0)
    return categories, means


def vector_metrics(pred: np.ndarray, true: np.ndarray) -> dict[str, float]:
    pred_centered = pred - pred.mean()
    true_centered = true - true.mean()
    denom = float(np.linalg.norm(pred_centered) * np.linalg.norm(true_centered))
    pcc = float(np.dot(pred_centered, true_centered) / denom) if denom > 0 else np.nan
    cosine_denom = float(np.linalg.norm(pred) * np.linalg.norm(true))
    cosine = float(np.dot(pred, true) / cosine_denom) if cosine_denom > 0 else np.nan
    true_norm = float(np.linalg.norm(true))
    return {
        "pcc": pcc,
        "cosine": cosine,
        "mse": float(np.mean(np.square(pred - true))),
        "signflip": float(np.mean(np.sign(pred) != np.sign(true))),
        "magnitude_ratio": float(np.linalg.norm(pred) / true_norm) if true_norm > 0 else np.nan,
    }


def oracle_by_pcc(bank: np.ndarray, query: np.ndarray) -> tuple[int, float]:
    bank_centered = bank - bank.mean(axis=1, keepdims=True)
    query_centered = query - query.mean()
    denominator = np.linalg.norm(bank_centered, axis=1) * np.linalg.norm(query_centered)
    scores = np.divide(
        bank_centered @ query_centered,
        denominator,
        out=np.full(len(bank), -np.inf, dtype=np.float32),
        where=denominator > 0,
    )
    index = int(np.argmax(scores))
    return index, float(scores[index])


def classify(row: dict[str, object]) -> str:
    if float(row["oracle_pcc"]) < 0.2:
        return "bank_coverage"
    if float(row["oracle_pcc"]) - float(row["entmax_pcc"]) >= 0.4:
        return "ranking"
    if float(row["top8_pcc"]) - float(row["entmax_pcc"]) >= 0.1:
        return "overmixing"
    if float(row["entmax_magnitude_ratio"]) < 0.5:
        return "magnitude_collapse"
    if float(row["entmax_signflip"]) > 0.5:
        return "direction"
    return "moderate_or_residual"


def analyze_dataset(dataset: str, run_root: Path, data_root: Path) -> list[dict[str, object]]:
    h5ad = data_root / dataset / dataset / "perturb_processed_embeddings.h5ad"
    condition_names, means = condition_means(h5ad)
    condition_to_index = {name: index for index, name in enumerate(condition_names)}
    ctrl = means[condition_to_index["ctrl"]]
    delta_by_condition = means - ctrl[None, :]

    rows: list[dict[str, object]] = []
    pattern = run_root / dataset / "retrieval_composed_delta_entmax"
    for diagnostic_path in sorted(pattern.glob("fold_*/retrieval_diagnostics.json")):
        fold = int(diagnostic_path.parent.name.split("_")[-1])
        payload = json.loads(diagnostic_path.read_text())
        bank_names = payload["bank_condition_names"]
        bank = np.stack([delta_by_condition[condition_to_index[name]] for name in bank_names])
        for query in payload["queries"]:
            query_name = query["query_condition"]
            truth = delta_by_condition[condition_to_index[query_name]]
            weights = np.asarray(query["full_bank_weights"], dtype=np.float32)
            entmax_delta = weights @ bank

            top_indices = np.argsort(weights)[-min(8, len(weights)):]
            top_weights = weights[top_indices]
            if float(top_weights.sum()) > 0:
                top_weights = top_weights / top_weights.sum()
            top8_delta = top_weights @ bank[top_indices]

            oracle_index, oracle_pcc = oracle_by_pcc(bank, truth)
            entmax_metrics = vector_metrics(entmax_delta, truth)
            top8_metrics = vector_metrics(top8_delta, truth)
            top1_index = int(np.argmax(weights))
            top1_metrics = vector_metrics(bank[top1_index], truth)
            row: dict[str, object] = {
                "dataset": dataset,
                "fold": fold,
                "perturbation": query_name,
                "n_bank": len(bank_names),
                "support_size": int(query["support_size"]),
                "effective_neighbors": float(query["effective_neighbor_count"]),
                "max_weight": float(query["max_weight"]),
                "response_disagreement": float(query["response_disagreement"]),
                "top1_condition": bank_names[top1_index],
                "top1_weight": float(weights[top1_index]),
                "oracle_condition": bank_names[oracle_index],
                "oracle_pcc": oracle_pcc,
                "top_conditions": ";".join(query["top_conditions"][:8]),
            }
            for prefix, metrics in (
                ("entmax", entmax_metrics),
                ("top8", top8_metrics),
                ("top1", top1_metrics),
            ):
                row.update({f"{prefix}_{key}": value for key, value in metrics.items()})
            row["ranking_regret"] = oracle_pcc - entmax_metrics["pcc"]
            row["top8_gain"] = top8_metrics["pcc"] - entmax_metrics["pcc"]
            row["failure_mode"] = classify(row)
            rows.append(row)
    return rows


def write_markdown(frame: pd.DataFrame, path: Path) -> None:
    def markdown_table(table: pd.DataFrame, *, include_index: bool = False) -> str:
        display = table.reset_index() if include_index else table.copy()
        columns = [str(column) for column in display.columns]
        body = ["| " + " | ".join(columns) + " |", "|" + "|".join("---" for _ in columns) + "|"]
        for values in display.itertuples(index=False, name=None):
            cells = []
            for value in values:
                cells.append(f"{value:.3f}" if isinstance(value, float) else str(value))
            body.append("| " + " | ".join(cells) + " |")
        return "\n".join(body)

    lines = [
        "# Perturbation-level Entmax retrieval analysis",
        "",
        "This analyzes the retrieved mean-delta prior reconstructed from saved full-bank weights. "
        "`top8` is the same learned Entmax ranking truncated to eight nonzero weights and renormalized; "
        "it is a controlled diagnostic, not the missing archived hard-top-k model output.",
        "",
        "TxPert DE metrics are not used.",
        "",
        "## Dataset summary",
        "",
        "| Dataset | Queries | Entmax PCC | Top-8 PCC | Oracle PCC | PCC < 0.2 | Sign flip > 0.5 | Top-8 rescues |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for dataset, group in frame.groupby("dataset", sort=False):
        lines.append(
            f"| {dataset} | {len(group)} | {group.entmax_pcc.mean():.3f} | "
            f"{group.top8_pcc.mean():.3f} | {group.oracle_pcc.mean():.3f} | "
            f"{(group.entmax_pcc < .2).sum()} | {(group.entmax_signflip > .5).sum()} | "
            f"{(group.top8_gain >= .1).sum()} |"
        )
    failure_counts = frame.groupby(["dataset", "failure_mode"]).size().unstack(fill_value=0)
    lines.extend(["", "## Failure-mode counts", "", markdown_table(failure_counts, include_index=True), ""])
    for dataset, group in frame.groupby("dataset", sort=False):
        worst = group.nsmallest(10, "entmax_pcc")
        lines.extend([f"## {dataset}: lowest retrieved-delta PCC", ""])
        lines.append(markdown_table(
            worst[[
                "perturbation", "fold", "entmax_pcc", "top8_pcc", "oracle_pcc",
                "entmax_signflip", "entmax_magnitude_ratio", "support_size",
                "response_disagreement", "failure_mode", "top1_condition", "oracle_condition",
            ]]
        ))
        lines.append("")
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run-root",
        type=Path,
        default=Path("benchmark_runs/entmax_retrieval_five_datasets/entmax_composed_delta_v1/runs"),
    )
    parser.add_argument("--data-root", type=Path, default=Path("datasets"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("benchmark_runs/entmax_retrieval_five_datasets/entmax_composed_delta_v1/reports/perturbation_failures"),
    )
    args = parser.parse_args()
    all_rows: list[dict[str, object]] = []
    for dataset in DATASETS:
        print(f"Analyzing {dataset}", flush=True)
        all_rows.extend(analyze_dataset(dataset, args.run_root, args.data_root))
    frame = pd.DataFrame(all_rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output_dir / "per_perturbation_retrieval.csv", index=False)
    write_markdown(frame, args.output_dir / "analysis.md")
    print(frame.groupby("dataset")[["entmax_pcc", "top8_pcc", "oracle_pcc"]].mean())


if __name__ == "__main__":
    main()
