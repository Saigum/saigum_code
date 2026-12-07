#!/usr/bin/env python3
"""Low-memory evaluator for a saved TxPert prediction artifact.

The prediction pickle still has to be unpickled once because standard pickle
does not support random access into NumPy arrays. After loading, this evaluator
never builds a condition-to-tensor dictionary or a full test AnnData copy:
rows are grouped by integer index, one perturbation is scored at a time, and
only bounded row chunks and the current perturbation's rows are materialized.

P-values are intentionally omitted. DEG ranking uses absolute predicted mean
effect. Distribution metrics use all rows by default; a positive sample size
can still be supplied explicitly when a bounded approximation is desired.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--split-path", type=Path, required=True)
    parser.add_argument("--results-pkl", type=Path, required=True)
    parser.add_argument("--output-path", type=Path, required=True)
    parser.add_argument("--row-chunk-size", type=int, default=256)
    parser.add_argument("--max-control-cells", type=int, default=0, help="Controls used for DEG ranking; 0 uses all controls.")
    parser.add_argument("--distribution-sample-size", type=int, default=0, help="Rows per distribution comparison; 0 uses the full set.")
    return parser.parse_args()


def load_json(path: Path):
    with path.open() as handle:
        return json.load(handle)


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(payload, handle, indent=2, allow_nan=True)
        handle.write("\n")


def inspect_prediction_pickle(path: Path) -> tuple[list[str], list[tuple[int, int]]]:
    """Read condition names and raw NumPy payload offsets without loading arrays."""
    import pickletools

    binbytes = pickletools.code2op["B"]
    original_reader = binbytes.arg.reader
    names: list[str] = []
    arrays: list[tuple[int, int]] = []
    memo: dict[int, object] = {}
    next_memo = 0
    last_value: object = None
    collecting_names = False

    def skip_binbytes(handle):
        size = int.from_bytes(handle.read(4), byteorder="little", signed=False)
        payload_offset = handle.tell()
        handle.seek(size, 1)
        return (size, payload_offset)

    binbytes.arg.reader = skip_binbytes
    try:
        with path.open("rb") as handle:
            for opcode, argument, _position in pickletools.genops(handle):
                if opcode.name == "BINBYTES":
                    arrays.append(argument)
                if opcode.name.endswith("UNICODE"):
                    if argument == "pert_cond_names":
                        collecting_names = True
                    elif argument == "cell_types":
                        collecting_names = False
                    elif collecting_names:
                        names.append(str(argument))
                    last_value = argument
                elif opcode.name in {"BINGET", "LONG_BINGET"}:
                    last_value = memo.get(int(argument))
                    if collecting_names and isinstance(last_value, str):
                        names.append(last_value)
                elif opcode.name == "MEMOIZE":
                    memo[next_memo] = last_value
                    next_memo += 1
                elif opcode.name in {"BINPUT", "LONG_BINPUT", "PUT"}:
                    memo[int(argument)] = last_value
    finally:
        binbytes.arg.reader = original_reader
    if len(arrays) < 3:
        raise ValueError(f"Expected base_state, output, and ground_truth arrays in {path}; found {len(arrays)}")
    return names, arrays


def load_split(path: Path) -> dict[str, list[str]]:
    if path.suffix == ".pkl":
        with path.open("rb") as handle:
            payload = pickle.load(handle)
    else:
        payload = load_json(path)
    if {"train", "val", "test"}.issubset(payload):
        return {key: [str(value) for value in payload[key]] for key in ("train", "val", "test")}
    if {"train_conds", "val_conds", "test_conds"}.issubset(payload):
        return {
            "train": [str(value) for value in payload["train_conds"]],
            "val": [str(value) for value in payload["val_conds"]],
            "test": [str(value) for value in payload["test_conds"]],
        }
    raise ValueError(f"Unsupported split format: {path}")


def dense_rows(x, indices: np.ndarray) -> np.ndarray:
    block = x[np.asarray(indices, dtype=np.int64)]
    if hasattr(block, "toarray"):
        block = block.toarray()
    return np.asarray(block, dtype=np.float32)


def mean_and_sum_rows(x, indices: np.ndarray, chunk_size: int) -> tuple[np.ndarray, np.ndarray]:
    total = np.zeros(x.shape[1], dtype=np.float64)
    count = 0
    for start in range(0, len(indices), chunk_size):
        block = dense_rows(x, indices[start : start + chunk_size])
        total += block.sum(axis=0, dtype=np.float64)
        count += block.shape[0]
    if count == 0:
        return np.zeros(x.shape[1], dtype=np.float32), total.astype(np.float32)
    return (total / count).astype(np.float32), total.astype(np.float32)


def sample_indices(indices: np.ndarray, limit: int, rng: np.random.Generator) -> np.ndarray:
    if limit <= 0 or len(indices) <= limit:
        return indices.copy()
    selected = np.asarray(rng.choice(indices, size=limit, replace=False), dtype=np.int64)
    selected.sort()
    return selected


def safe_pearson(left: np.ndarray, right: np.ndarray) -> float:
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    mask = np.isfinite(left) & np.isfinite(right)
    left = left[mask]
    right = right[mask]
    if left.size < 2 or np.std(left) == 0.0 or np.std(right) == 0.0:
        return 0.0
    value = np.corrcoef(left, right)[0, 1]
    return float(value) if np.isfinite(value) else 0.0


def normalized_log(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        result = np.log1p((values / (values.sum() + 1e-8)) * 1e4)
    return np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)


def score_de(predicted: set[int], truth: set[int], total_genes: int) -> dict[str, float]:
    intersection = predicted & truth
    union = predicted | truth
    tp = len(intersection)
    fp = len(predicted - truth)
    fn = len(truth - predicted)
    tn = max(0, int(total_genes) - len(union))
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


def effect_rank_de(predicted: np.ndarray, control: np.ndarray, n_genes: int) -> set[int]:
    effect = np.abs(np.nan_to_num(predicted.mean(axis=0), nan=0.0) - np.nan_to_num(control.mean(axis=0), nan=0.0))
    count = max(0, min(int(n_genes), effect.shape[0]))
    if count == 0:
        return set()
    return {int(index) for index in np.argpartition(effect, -count)[-count:]}


def evaluate_distribution(predicted: np.ndarray, truth: np.ndarray, sample_size: int, seed: int) -> dict[str, float]:
    if len(predicted) == 0 or len(truth) == 0:
        return {}
    from evaluate_sclambda_fixed_split_test_lowmem import approximate_distribution_metrics

    return approximate_distribution_metrics(predicted, truth, sample_size, seed)


def main() -> int:
    args = parse_args()
    if args.row_chunk_size < 1 or args.max_control_cells < 0 or args.distribution_sample_size < 0:
        raise ValueError("row-chunk-size must be positive; cell limits cannot be negative")
    output_root = args.output_path.parent.parent.parent.parent
    os.environ.setdefault("MPLCONFIGDIR", str(output_root / "matplotlib"))
    os.environ.setdefault("NUMBA_CACHE_DIR", str(output_root / "numba_cache"))
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

    sclambda_repo = Path("/scratch/saigum/scLAMBDA").resolve()
    distributed_repo = Path("/scratch/saigum/DistributedscNOT").resolve()
    for path in (sclambda_repo, distributed_repo, sclambda_repo / "scripts"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))

    import anndata as ad
    from benchmark_runs.evaluate_saved_txpert_checkpoints import (
        parse_condition_from_condition_name,
        valid_de_gene_indices,
    )

    split = load_split(args.split_path)
    single_gene = args.dataset in {"replogle_k562_essential", "replogle_rpe1_essential", "replogle_62"}
    def normalize_condition(condition: str) -> str:
        parts = [part for part in str(condition).split("+") if part and part.lower() != "ctrl"]
        if not parts:
            return "ctrl"
        return parts[0] if single_gene else "+".join(parts)

    test_conditions = {normalize_condition(condition) for condition in split["test"]}

    adata = ad.read_h5ad(args.data_path, backed="r")
    raw_conditions = np.asarray(adata.obs["condition"].astype(str).to_numpy())
    data_conditions = np.asarray([normalize_condition(value) for value in raw_conditions], dtype=str)
    control_idx = np.flatnonzero(data_conditions == "ctrl").astype(np.int64)
    if len(control_idx) == 0:
        raise ValueError("No control cells found in data")
    ctrl_mean, ctrl_sum = mean_and_sum_rows(adata.X, control_idx, args.row_chunk_size)
    rng = np.random.default_rng(args.fold)
    ctrl_sample_idx = sample_indices(control_idx, args.max_control_cells, rng)
    ctrl_sample = dense_rows(adata.X, ctrl_sample_idx)
    identifier_to_index = {str(gene): index for index, gene in enumerate(adata.var_names)}
    if "ensembl_id" in adata.var:
        identifier_to_index.update(
            {
                str(gene): index
                for index, gene in enumerate(adata.var["ensembl_id"].astype(str))
                if str(gene) not in {"nan", "None"}
            }
        )

    def de_index_sets(uns_key: str) -> dict[str, set[int]]:
        labels = adata.uns.get(uns_key, {})
        result = {}
        if hasattr(labels, "items"):
            for key, genes in labels.items():
                condition = normalize_condition(parse_condition_from_condition_name(str(key)))
                result[condition] = {
                    identifier_to_index[str(gene)]
                    for gene in np.asarray(genes).reshape(-1)
                    if str(gene) in identifier_to_index
                }
        return result

    cond2de = de_index_sets("rank_genes_groups_cov_all")
    truth_de = de_index_sets("top_non_dropout_de_20")

    # Standard pickle cannot random-access NumPy arrays. The artifact format
    # stores each array as a BINBYTES payload, so memory-map the output and
    # ground-truth payloads directly and only read row chunks as needed.
    names, array_payloads = inspect_prediction_pickle(args.results_pkl)
    output_size, output_offset = array_payloads[1]
    truth_size, truth_offset = array_payloads[2]
    n_genes = int(adata.n_vars)
    if output_size % (4 * n_genes) or truth_size % (4 * n_genes):
        raise ValueError(f"Prediction payloads are not float32 matrices with {n_genes} genes")
    outputs = np.memmap(args.results_pkl, mode="r", dtype="<f4", offset=output_offset, shape=(output_size // (4 * n_genes), n_genes))
    ground_truth = np.memmap(args.results_pkl, mode="r", dtype="<f4", offset=truth_offset, shape=(truth_size // (4 * n_genes), n_genes))
    row_count = min(len(names), outputs.shape[0], ground_truth.shape[0])
    groups: dict[str, list[int]] = defaultdict(list)
    for row_index, name in enumerate(names[:row_count]):
        condition = normalize_condition(parse_condition_from_condition_name(str(name)))
        if condition in test_conditions and condition != "ctrl":
            groups[condition].append(row_index)
    if not groups:
        raise ValueError(f"No test prediction rows matched split conditions in {args.results_pkl}")

    per_condition: list[dict[str, float]] = []
    per_de: list[dict[str, float]] = []
    for condition_number, (condition, row_list) in enumerate(sorted(groups.items())):
        rows = np.asarray(row_list, dtype=np.int64)
        print(f"[lowmem] {args.dataset} fold {args.fold}: {condition} ({condition_number + 1}/{len(groups)})", flush=True)
        pred_sum = np.zeros(outputs.shape[1], dtype=np.float64)
        truth_sum = np.zeros(ground_truth.shape[1], dtype=np.float64)
        count = 0
        for start in range(0, len(rows), args.row_chunk_size):
            chunk_rows = rows[start : start + args.row_chunk_size]
            pred_block = outputs[chunk_rows]
            truth_block = ground_truth[chunk_rows]
            pred_sum += pred_block.sum(axis=0, dtype=np.float64)
            truth_sum += truth_block.sum(axis=0, dtype=np.float64)
            count += len(chunk_rows)
            del pred_block, truth_block
        pred_mean = (pred_sum / count).astype(np.float32)
        truth_mean = (truth_sum / count).astype(np.float32)
        # de_index_sets stores identifiers as sets; the shared helper expects
        # an array-like collection of integer indices.
        de_idx = valid_de_gene_indices(sorted(cond2de.get(condition, set())), len(pred_mean))
        result = {
            "mse": float(np.mean((pred_mean - truth_mean) ** 2)),
            "de_mse": float(np.mean((pred_mean[de_idx] - truth_mean[de_idx]) ** 2)) if len(de_idx) else 0.0,
            "pcc": safe_pearson(truth_mean, pred_mean),
            "pcc_de": safe_pearson(truth_mean[de_idx], pred_mean[de_idx]) if len(de_idx) else 0.0,
        }
        pred_log = normalized_log(pred_sum)
        truth_log = normalized_log(truth_sum)
        ctrl_log = normalized_log(ctrl_sum)
        result["delta_pcc"] = safe_pearson(truth_log - ctrl_log, pred_log - ctrl_log)
        result["delta_pcc_de"] = safe_pearson((truth_log - ctrl_log)[de_idx], (pred_log - ctrl_log)[de_idx]) if len(de_idx) else 0.0
        flips = np.sign(truth_mean - ctrl_mean) != np.sign(pred_mean - ctrl_mean)
        result["signflip"] = float(np.mean(flips))
        result["signflip_de"] = float(np.mean(flips[de_idx])) if len(de_idx) else 0.0

        sample_rows = sample_indices(rows, args.distribution_sample_size, rng)
        pred_sample = outputs[sample_rows]
        truth_sample = ground_truth[sample_rows]
        truth = truth_de.get(condition, set())
        if truth:
            predicted = effect_rank_de(pred_sample, ctrl_sample, len(truth))
            per_de.append(score_de(predicted, truth, adata.n_vars))
        if len(pred_sample) and len(truth_sample):
            result.update({key.removeprefix("test/"): value for key, value in evaluate_distribution(pred_sample, truth_sample, args.distribution_sample_size, args.fold + condition_number).items()})
        per_condition.append(result)
        del pred_sample, truth_sample, pred_sum, truth_sum, pred_mean, truth_mean
        gc.collect()

    metrics = {
        "dataset": args.dataset,
        "model": args.model,
        "fold": args.fold,
        "test/mse": float(np.mean([row["mse"] for row in per_condition])),
        "test/de_mse": float(np.mean([row["de_mse"] for row in per_condition])),
        "test/pseudo_bulked_pcc": float(np.mean([row["pcc"] for row in per_condition])),
        "test/pseudo_bulked_pcc_de": float(np.mean([row["pcc_de"] for row in per_condition])),
        "test/pseudo_bulked_delta_pcc": float(np.mean([row["delta_pcc"] for row in per_condition])),
        "test/pseudo_bulked_delta_pcc_de": float(np.mean([row["delta_pcc_de"] for row in per_condition])),
        "test/signflip_percentage": float(np.mean([row["signflip"] for row in per_condition])),
        "test/singflip_percentage_de": float(np.mean([row["signflip_de"] for row in per_condition])),
        "test/n_test_conditions": len(per_condition),
        "test/n_test_cells": int(sum(len(rows) for rows in groups.values())),
        "test/n_control_cells": int(len(control_idx)),
        "test/n_de_conditions": len(cond2de),
        "test/pvalue_skipped": True,
        "test/deg_method": "top absolute predicted mean effect; p-values skipped",
        "test/distribution_metrics_approximate": args.distribution_sample_size > 0,
        "test/distribution_sample_size": args.distribution_sample_size,
        "prediction_path": str(args.results_pkl),
        "split_path": str(args.split_path),
    }
    for metric in ("test/wass2_dist", "test/emd_dist", "test/sinkhorn_dist", "test/sliced_wasserstein_dist", "test/mmd"):
        short = metric.removeprefix("test/")
        values = [row[short] for row in per_condition if short in row]
        if values:
            metrics[metric] = float(np.mean(values))
    for metric in ("test/deg_overlap", "test/deg_accuracy", "test/deg_precision", "test/deg_recall", "test/deg_f1", "test/deg_jaccard", "test/deg_true_count", "test/deg_predicted_count"):
        values = [row[metric] for row in per_de]
        if values:
            metrics[metric] = float(np.mean(values))
    metrics["test/deg_scored_conditions"] = len(per_de)
    write_json(args.output_path, metrics)
    print(json.dumps(metrics, indent=2, allow_nan=True), flush=True)
    del outputs, ground_truth
    adata.file.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
