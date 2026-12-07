#!/usr/bin/env python3
"""Compute the shared held-out metrics from a PT-RAG/STATE prediction pair.

This is intentionally independent of the repository's optional GenGeneEval
dependency.  It reads one perturbation at a time from the paired prediction
H5ADs, uses the full cell set for distribution distances by default, and
emits the same ``test/*`` metric names used by the scLAMBDA/TxPert fusion.
P-values are not computed.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


def _condition(value: str, single_gene: bool) -> str:
    parts = [part for part in str(value).split("+") if part and part.lower() != "ctrl"]
    if not parts:
        return "ctrl"
    return parts[0] if single_gene else "+".join(parts)


def _dense_rows(matrix, indices: np.ndarray) -> np.ndarray:
    rows = matrix[np.asarray(indices, dtype=np.int64)]
    if hasattr(rows, "toarray"):
        rows = rows.toarray()
    return np.asarray(rows, dtype=np.float32)


def _safe_pearson(left: np.ndarray, right: np.ndarray) -> float:
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    valid = np.isfinite(left) & np.isfinite(right)
    if valid.sum() < 2 or np.std(left[valid]) == 0 or np.std(right[valid]) == 0:
        return 0.0
    value = np.corrcoef(left[valid], right[valid])[0, 1]
    return float(value) if np.isfinite(value) else 0.0


def _normalized_log(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        result = np.log1p((values / (values.sum() + 1e-8)) * 1e4)
    return np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)


def _score_de(predicted: set[int], truth: set[int], total_genes: int) -> dict[str, float]:
    intersection = predicted & truth
    union = predicted | truth
    tp = len(intersection)
    fp = len(predicted - truth)
    fn = len(truth - predicted)
    tn = max(0, total_genes - len(union))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "test/deg_overlap": float(tp),
        "test/deg_accuracy": float((tp + tn) / total_genes) if total_genes else 0.0,
        "test/deg_precision": float(precision),
        "test/deg_recall": float(recall),
        "test/deg_f1": float(f1),
        "test/deg_jaccard": float(tp / len(union)) if union else 0.0,
        "test/deg_true_count": float(len(truth)),
        "test/deg_predicted_count": float(len(predicted)),
    }


def _top_effect_genes(predicted: np.ndarray, control: np.ndarray, count: int) -> set[int]:
    effect = np.abs(np.nan_to_num(predicted.mean(axis=0)) - np.nan_to_num(control.mean(axis=0)))
    count = min(max(int(count), 0), effect.shape[0])
    if count == 0:
        return set()
    return {int(index) for index in np.argpartition(effect, -count)[-count:]}


def _distribution(predicted: np.ndarray, truth: np.ndarray, sample_size: int, seed: int) -> dict[str, float]:
    # Reuse the validated benchmark implementation.  sample_size=0 is its
    # full-set path; no bounded approximation is used by default.
    # The scLAMBDA checkout is a sibling of this repository in the benchmark
    # bundle; SCLAMBDA_SCRIPTS overrides it for other layouts.
    import os

    sclambda_scripts = Path(
        os.environ.get("SCLAMBDA_SCRIPTS", Path(__file__).resolve().parents[2] / "scLAMBDA" / "scripts")
    )
    if str(sclambda_scripts) not in sys.path:
        sys.path.insert(0, str(sclambda_scripts))
    from evaluate_sclambda_fixed_split_test_lowmem import approximate_distribution_metrics

    result = approximate_distribution_metrics(predicted, truth, sample_size, seed)
    return {key: float(value) for key, value in result.items() if np.isfinite(value)}


def _true_de_sets(source, *, single_gene: bool) -> dict[str, set[int]]:
    identifier_to_index = {str(gene): i for i, gene in enumerate(source.var_names)}
    for column in ("gene_name", "ensembl_id"):
        if column in source.var:
            for i, gene in enumerate(source.var[column].astype(str)):
                if gene not in {"nan", "None"}:
                    identifier_to_index[gene] = i
    return _label_sets(identifier_to_index, source.uns.get("top_non_dropout_de_20", {}), single_gene=single_gene)


def _label_sets(identifier_to_index, labels, *, single_gene: bool, top_n: int | None = None) -> dict[str, set[int]]:
    """Map DE label dictionaries (celltype_condition_dose_dose keys) to column sets.

    Labels are taken in ranked order and truncated to ``top_n``.  When both the
    ``X+ctrl`` and ``ctrl+X`` spelling exist for a condition (Norman), the
    ``X+ctrl`` entry wins, matching deg_mean.py, relabel_mapping.json and main.py.
    """
    output: dict[str, set[int]] = {}
    preferred: set[str] = set()
    if not hasattr(labels, "items"):
        return output
    for key, genes in labels.items():
        key_parts = str(key).split("_")
        condition = key_parts[1] if len(key_parts) >= 3 else str(key)
        normalized = _condition(condition, single_gene)
        is_preferred = condition.lower().endswith("+ctrl")
        if normalized in preferred and not is_preferred:
            continue
        ranked = [
            identifier_to_index[str(gene)]
            for gene in np.asarray(genes).reshape(-1)
            if str(gene) in identifier_to_index
        ]
        indices = set(ranked[:top_n] if top_n is not None else ranked)
        if indices:
            output[normalized] = indices
            if is_preferred:
                preferred.add(normalized)
    return output


def _de_sets_for_key(source, key: str, *, single_gene: bool, top_n: int | None = None) -> dict[str, set[int]]:
    """Read a benchmark DE label dictionary and map identifiers to columns."""
    identifier_to_index = {str(gene): i for i, gene in enumerate(source.var_names)}
    for column in ("gene_name", "ensembl_id"):
        if column in source.var:
            for i, gene in enumerate(source.var[column].astype(str)):
                if gene not in {"nan", "None"}:
                    identifier_to_index[gene] = i
    return _label_sets(identifier_to_index, source.uns.get(key, {}), single_gene=single_gene, top_n=top_n)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--source-h5ad", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--distribution-sample-size", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--de-top-n", type=int, default=20)
    parser.add_argument(
        "--deg-control",
        choices=("real", "pred"),
        default="real",
        help="Control mean for DEG ranking: real control cells (deg_mean.py definition) or predicted control rows.",
    )
    args = parser.parse_args()
    if args.distribution_sample_size < 0:
        raise ValueError("--distribution-sample-size cannot be negative")

    import anndata

    pair_dir = args.run_dir / "eval_last.ckpt"
    pred_path = pair_dir / "adata_pred.h5ad"
    real_path = pair_dir / "adata_real.h5ad"
    if not pred_path.exists() or not real_path.exists():
        raise FileNotFoundError(f"Expected paired prediction files under {pair_dir}")

    dataset = args.run_dir.parents[1].name
    model = args.run_dir.name
    fold_name = args.run_dir.parents[0].name
    fold = int(fold_name.removeprefix("fold_"))
    single_gene = dataset in {"replogle_k562_essential", "replogle_rpe1_essential"}

    pred = anndata.read_h5ad(pred_path, backed="r")
    real = anndata.read_h5ad(real_path, backed="r")
    source = anndata.read_h5ad(args.source_h5ad, backed="r")
    try:
        pert_col = "condition"
        if pert_col not in pred.obs or pert_col not in real.obs:
            raise ValueError(f"Prediction pair must contain obs[{pert_col!r}]")
        pred_labels = np.asarray([_condition(v, single_gene) for v in pred.obs[pert_col].astype(str)], dtype=str)
        real_labels = np.asarray([_condition(v, single_gene) for v in real.obs[pert_col].astype(str)], dtype=str)
        if len(pred_labels) != len(real_labels) or not np.array_equal(pred_labels, real_labels):
            raise ValueError("Predicted and real condition rows do not match")

        control_pred = np.flatnonzero(pred_labels == "ctrl")
        control_real = np.flatnonzero(real_labels == "ctrl")
        if len(control_pred) == 0 or len(control_real) == 0:
            raise ValueError("Prediction pair has no control rows")
        ctrl_pred = _dense_rows(pred.X, control_pred)
        ctrl_real = _dense_rows(real.X, control_real)
        truth_de = _true_de_sets(source, single_gene=single_gene)
        # rank_genes_groups_cov_all ranks every gene; the shared *_de metrics use
        # the top 20, as in the TxPert/scLAMBDA/OTGenePert evaluators.
        benchmark_de = (
            _de_sets_for_key(source, "rank_genes_groups_cov_all", single_gene=single_gene, top_n=args.de_top_n)
            or truth_de
        )
        per_condition: list[dict[str, Any]] = []
        per_de: list[dict[str, float]] = []
        conditions = sorted(set(pred_labels) - {"ctrl"})
        for number, condition in enumerate(conditions):
            pred_idx = np.flatnonzero(pred_labels == condition)
            real_idx = np.flatnonzero(real_labels == condition)
            pred_rows = _dense_rows(pred.X, pred_idx)
            real_rows = _dense_rows(real.X, real_idx)
            pred_mean = pred_rows.mean(axis=0)
            real_mean = real_rows.mean(axis=0)
            real_ctrl_mean = ctrl_real.mean(axis=0)
            pred_log = _normalized_log(pred_rows.sum(axis=0))
            real_log = _normalized_log(real_rows.sum(axis=0))
            ctrl_log = _normalized_log(ctrl_real.sum(axis=0))
            row: dict[str, Any] = {
                "condition": condition,
                "n_pred": int(len(pred_idx)),
                "n_real": int(len(real_idx)),
                "mse": float(np.mean((pred_mean - real_mean) ** 2)),
                "pcc": _safe_pearson(pred_mean, real_mean),
                "delta_pcc": _safe_pearson(pred_log - ctrl_log, real_log - ctrl_log),
                "sampled": args.distribution_sample_size > 0,
                "signflip": float(np.mean(np.sign(real_mean - real_ctrl_mean) != np.sign(pred_mean - real_ctrl_mean))),
            }
            de_indices = np.asarray(sorted(benchmark_de.get(condition, set())), dtype=np.int64)
            if de_indices.size:
                row.update(
                    {
                        "de_mse": float(np.mean((pred_mean[de_indices] - real_mean[de_indices]) ** 2)),
                        "pcc_de": _safe_pearson(pred_mean[de_indices], real_mean[de_indices]),
                        "delta_pcc_de": _safe_pearson(
                            (pred_log - ctrl_log)[de_indices], (real_log - ctrl_log)[de_indices]
                        ),
                        "signflip_de": float(
                            np.mean(
                                (np.sign(real_mean - real_ctrl_mean) != np.sign(pred_mean - real_ctrl_mean))[de_indices]
                            )
                        ),
                    }
                )
            else:
                # Leave DE fields absent so mean_field() skips the condition
                # instead of averaging in zeros; counted in test/n_de_missing_conditions.
                row["de_missing"] = True
            row.update(_distribution(pred_rows, real_rows, args.distribution_sample_size, args.seed + number))
            truth = truth_de.get(condition, set())
            if truth:
                deg_ctrl = ctrl_real if args.deg_control == "real" else ctrl_pred
                scores = _score_de(_top_effect_genes(pred_rows, deg_ctrl, len(truth)), truth, pred_rows.shape[1])
                scores["condition"] = condition
                per_de.append(scores)
            per_condition.append(row)

        def mean_field(name: str) -> float:
            values = [float(row[name]) for row in per_condition if name in row and np.isfinite(row[name])]
            return float(np.mean(values)) if values else float("nan")

        metrics: dict[str, Any] = {
            "dataset": dataset,
            "model": model,
            "fold": fold,
            "test/mse": mean_field("mse"),
            "test/de_mse": mean_field("de_mse"),
            "test/pseudo_bulked_pcc": mean_field("pcc"),
            "test/pseudo_bulked_pcc_de": mean_field("pcc_de"),
            "test/pseudo_bulked_delta_pcc": mean_field("delta_pcc"),
            "test/pseudo_bulked_delta_pcc_de": mean_field("delta_pcc_de"),
            "test/signflip_percentage": mean_field("signflip"),
            "test/singflip_percentage_de": mean_field("signflip_de"),
            "test/n_test_conditions": len(per_condition),
            "test/n_de_missing_conditions": sum(1 for row in per_condition if row.get("de_missing")),
            "test/n_test_cells": int(len(pred_labels)),
            "test/n_control_cells": int(len(control_real)),
            "test/pvalue_skipped": True,
            "test/deg_method": (
                f"mean-based: top-|truth| |pred mean - {args.deg_control} ctrl mean| vs top_non_dropout_de_20"
            ),
            "test/de_gene_source": f"rank_genes_groups_cov_all top {args.de_top_n}",
            "test/distribution_metrics_approximate": args.distribution_sample_size > 0,
            "test/distribution_sample_size": args.distribution_sample_size,
            "test/deg_scored_conditions": len(per_de),
            "prediction_path": str(pred_path),
            "ground_truth_path": str(real_path),
            "source_h5ad": str(args.source_h5ad),
        }
        for metric in ("test/wass2_dist", "test/emd_dist", "test/sinkhorn_dist", "test/sliced_wasserstein_dist", "test/mmd"):
            # approximate_distribution_metrics() returns "test/"-prefixed keys,
            # which _distribution() stores on each per-condition row as-is.
            values = [row[metric] for row in per_condition if metric in row and np.isfinite(row[metric])]
            if values:
                metrics[metric] = float(np.mean(values))
        for metric in ("test/deg_overlap", "test/deg_accuracy", "test/deg_precision", "test/deg_recall", "test/deg_f1", "test/deg_jaccard", "test/deg_true_count", "test/deg_predicted_count"):
            values = [row[metric] for row in per_de]
            if values:
                metrics[metric] = float(np.mean(values))

        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=True) + "\n")
        with (args.output_dir / "per_condition.csv").open("w", newline="") as handle:
            fields = sorted({key for row in per_condition for key in row})
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(per_condition)
        de_fields = sorted({key for row in per_de for key in row})
        with (args.output_dir / "per_de.csv").open("w", newline="") as handle:
            if de_fields:
                writer = csv.DictWriter(handle, fieldnames=de_fields)
                writer.writeheader()
                writer.writerows(per_de)
        print(json.dumps(metrics, indent=2, allow_nan=True))
        return 0
    finally:
        for adata in (pred, real, source):
            if getattr(adata, "file", None) is not None:
                adata.file.close()


if __name__ == "__main__":
    raise SystemExit(main())
