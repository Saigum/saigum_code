#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import pickle
import subprocess
import sys
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import ot as pot
import pandas as pd
import scipy
import torch
import yaml
from ignite.engine import Engine
from ignite.metrics import MaximumMeanDiscrepancy
from scipy.stats import pearsonr
from sklearn.metrics import pairwise_distances


DEFAULT_RUN_NAME = "adamson_norman_dixit_rerun_20260630"
SUPPORTED_DATASETS = (
    "adamson",
    "dixit",
    "norman",
    "replogle_rpe1_essential",
    "replogle_k562_essential",
)
DEFAULT_DATASETS = ("adamson", "dixit", "norman")
DEFAULT_FOLDS = (0, 1, 2, 3, 4)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run TxPert predict mode from saved fold checkpoints and score with OTGenePert-style metrics."
    )
    parser.add_argument(
        "--txpert-root",
        type=Path,
        default=Path("/scratch/saigum/TxPert"),
    )
    parser.add_argument(
        "--distributedscnot-root",
        type=Path,
        default=Path("/scratch/saigum/DistributedscNOT"),
    )
    parser.add_argument(
        "--run-name",
        default=DEFAULT_RUN_NAME,
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=list(DEFAULT_DATASETS),
        choices=list(SUPPORTED_DATASETS),
    )
    parser.add_argument(
        "--folds",
        nargs="+",
        type=int,
        default=list(DEFAULT_FOLDS),
    )
    parser.add_argument(
        "--python-bin",
        default="/home2/saigum/envs/gts/bin/python",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("/scratch/saigum/DistributedscNOT/benchmark_runs/txpert_otgenepert_metrics_eval"),
    )
    parser.add_argument(
        "--skip-predict",
        action="store_true",
        help="Assume prediction artifacts already exist and only run evaluation.",
    )
    parser.add_argument(
        "--split-root",
        type=Path,
        default=None,
        help="Directory containing <dataset>/fold_<fold>.json canonical split files.",
    )
    parser.add_argument(
        "--prediction-archive",
        type=Path,
        default=None,
        help="Reproducibility zip containing saved TxPert test_results.pkl artifacts.",
    )
    parser.add_argument(
        "--pvalue-reference-size",
        type=int,
        default=2048,
        help="Deterministic reference-cell sample used for scalable avg-pvalue scoring.",
    )
    return parser.parse_args()


def dense_1d(x) -> np.ndarray:
    if hasattr(x, "toarray"):
        x = x.toarray()
    return np.asarray(x, dtype=np.float32).reshape(-1)


def dense_2d(x) -> np.ndarray:
    if hasattr(x, "toarray"):
        x = x.toarray()
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = x.reshape(1, -1)
    return x


def safe_pearsonr(x, y) -> float:
    x = dense_1d(x)
    y = dense_1d(y)
    if x.shape != y.shape or x.size == 0:
        return 0.0
    x = x - x.mean()
    y = y - y.mean()
    denom = np.linalg.norm(x) * np.linalg.norm(y)
    if not np.isfinite(denom) or denom <= 1e-12:
        return 0.0
    value = float(np.dot(x, y) / denom)
    if not np.isfinite(value):
        return 0.0
    return value


def valid_de_gene_indices(de_idx, upper_bound: int) -> np.ndarray:
    indices = np.asarray(de_idx, dtype=np.int64).reshape(-1)
    return indices[(indices >= 0) & (indices < upper_bound)]


def parse_condition_from_condition_name(condition_name: str) -> str:
    parts = str(condition_name).split("_")
    if len(parts) < 3:
        raise ValueError(f"Unexpected condition_name format: {condition_name}")
    return parts[1]


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open() as handle:
        return yaml.safe_load(handle)


def load_json(path: Path) -> Any:
    with path.open() as handle:
        return json.load(handle)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(payload, handle, indent=2)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if fieldnames:
            writer.writeheader()
            writer.writerows(rows)


def canonical_condition_label(condition: str) -> str:
    """Return the condition label used by both H5AD obs and TxPert outputs."""
    return str(condition)


def condition_set_from_split(split_json_path: Path) -> set[str]:
    payload = load_json(split_json_path)
    return {
        canonical_condition_label(condition)
        for condition in map(str, payload["test_conds"])
        if canonical_condition_label(condition) != "ctrl"
    }


def build_test_adata(full_adata: ad.AnnData, split_json_path: Path) -> ad.AnnData:
    split_payload = load_json(split_json_path)
    test_conds = {
        canonical_condition_label(condition)
        for condition in map(str, split_payload["test_conds"])
    }
    mask = full_adata.obs["condition"].astype(str).isin(test_conds | {"ctrl"}).to_numpy()
    return full_adata[mask].copy()


def nonzero_counts(matrix, axis: int) -> np.ndarray:
    if hasattr(matrix, "getnnz"):
        return np.asarray(matrix.getnnz(axis=axis)).reshape(-1)
    return np.count_nonzero(np.asarray(matrix), axis=axis)


def qc_filter_for_prediction_space(adata: ad.AnnData) -> ad.AnnData:
    """Reproduce the TxPert/OTGenePert QC order for older Norman predictions."""
    gene_mask = nonzero_counts(adata.X, axis=0) >= 3
    filtered = adata[:, gene_mask].copy()
    cell_mask = nonzero_counts(filtered.X, axis=1) >= 200
    return filtered[cell_mask].copy()


def align_feature_space(
    full_adata: ad.AnnData,
    prediction_n_vars: int,
    dataset: str,
) -> tuple[ad.AnnData, dict[str, Any]]:
    if full_adata.n_vars == prediction_n_vars:
        return full_adata, {
            "source_n_vars": int(full_adata.n_vars),
            "evaluated_n_vars": int(full_adata.n_vars),
            "prediction_n_vars": int(prediction_n_vars),
            "qc_filtered": False,
        }

    filtered = qc_filter_for_prediction_space(full_adata)
    if filtered.n_vars != prediction_n_vars:
        raise ValueError(
            f"Prediction/H5AD feature mismatch for {dataset}: prediction has "
            f"{prediction_n_vars}, source has {full_adata.n_vars}, QC result has {filtered.n_vars}"
        )
    return filtered, {
        "source_n_vars": int(full_adata.n_vars),
        "evaluated_n_vars": int(filtered.n_vars),
        "prediction_n_vars": int(prediction_n_vars),
        "qc_filtered": True,
        "qc_rule": "filter_genes(min_cells=3), then filter_cells(min_genes=200)",
    }


def build_condition_to_de_idx(
    adata: ad.AnnData,
    n_genes: int = 20,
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
        ranked = np.asarray(rank_groups[key]).reshape(-1)[:n_genes]
        indices = []
        for gene in ranked:
            gene_index = identifier_to_idx.get(str(gene))
            if gene_index is not None and gene_index not in indices:
                indices.append(gene_index)
        if indices:
            out[condition] = np.asarray(indices, dtype=np.int64)
    return out


def build_prediction_dict(payload: dict[str, Any]) -> tuple[dict[int, list[torch.Tensor]], dict[int, str], dict[str, int]]:
    outputs = np.asarray(payload["output"], dtype=np.float32)
    condition_names = list(map(str, payload["pert_cond_names"]))
    pert_predictions: dict[int, list[torch.Tensor]] = defaultdict(list)
    idx2pert: dict[int, str] = {}
    pert2idx: dict[str, int] = {}
    condition_counts: dict[str, int] = defaultdict(int)
    for row_idx, condition_name in enumerate(condition_names):
        condition = canonical_condition_label(parse_condition_from_condition_name(condition_name))
        if condition == "ctrl":
            continue
        condition_counts[condition] += 1
        if condition not in pert2idx:
            pert2idx[condition] = len(pert2idx)
            idx2pert[pert2idx[condition]] = condition
        pert_predictions[pert2idx[condition]].append(torch.from_numpy(outputs[row_idx]))
    return pert_predictions, idx2pert, dict(condition_counts)


def collect_pvalues_sampled(
    pert_predictions: dict[int, list[torch.Tensor]],
    test_adata: ad.AnnData,
    idx2pert: dict[int, str],
    reference_size: int,
    seed: int,
) -> dict[int, np.ndarray]:
    conds = test_adata.obs["condition"].astype(str).to_numpy()
    all_samples = dense_2d(test_adata.X)
    if all_samples.shape[0] < 2:
        return {}
    rng = np.random.default_rng(seed)
    n_reference = min(max(int(reference_size), 2), all_samples.shape[0])
    reference_idx = rng.choice(all_samples.shape[0], size=n_reference, replace=False)
    reference = all_samples[reference_idx]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        reference_tensor = torch.from_numpy(reference).to(device)
        reference_distances = torch.cdist(reference_tensor, reference_tensor, p=2)
        reference_distances.fill_diagonal_(float("inf"))
        ref_scores = torch.min(reference_distances, dim=1).values
    else:
        from sklearn.neighbors import NearestNeighbors

        nbrs = NearestNeighbors(n_neighbors=2, n_jobs=-1).fit(reference)
        ref_distances, _ = nbrs.kneighbors(reference)
        ref_scores = ref_distances[:, 1]

    pvalue_dict: dict[int, np.ndarray] = {}
    for pertnum, preds in pert_predictions.items():
        _ = idx2pert[pertnum]
        pred_array = np.array([pred.numpy() for pred in preds], dtype=np.float32)
        if device.type == "cuda":
            pred_tensor = torch.from_numpy(pred_array).to(device)
            batch_scores = torch.min(torch.cdist(pred_tensor, reference_tensor, p=2), dim=1).values
            n_stranger = torch.sum(ref_scores[None, :] >= batch_scores[:, None], dim=1)
            pvalue_dict[pertnum] = ((n_stranger + 1) / (n_reference + 1)).detach().cpu().numpy()
        else:
            batch_distances, _ = nbrs.kneighbors(pred_array, n_neighbors=1)
            batch_scores = batch_distances.flatten()
            n_stranger = np.sum(ref_scores[None, :] >= batch_scores[:, None], axis=1)
            pvalue_dict[pertnum] = (n_stranger + 1) / (n_reference + 1)
    return pvalue_dict


def mean_aggregated_pseudobulk_mse_exact(
    pert_predictions: dict[int, list[torch.Tensor]],
    adata: ad.AnnData,
    cond2de: dict[str, np.ndarray],
    idx2pert: dict[int, str],
) -> dict[str, float]:
    metrics = []
    deg_metrics = []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    conds = adata.obs["condition"].astype(str).to_numpy()
    for pertnum, pred_samples in pert_predictions.items():
        condition = idx2pert[pertnum]
        gt_mask = conds == condition
        if not np.any(gt_mask):
            continue
        gt_mean = torch.tensor(np.array(adata[gt_mask].X.mean(axis=0)).flatten(), device=device, dtype=torch.float32)
        pred_mean = torch.stack(pred_samples).to(device).mean(dim=0)
        metrics.append(F_mse(pred_mean, gt_mean))
        de_idx = valid_de_gene_indices(cond2de.get(condition, []), gt_mean.shape[0])
        if len(de_idx) > 0:
            deg_metrics.append(F_mse(pred_mean[de_idx], gt_mean[de_idx]))
    return {
        "pertwide_mse": float(np.mean(metrics) if metrics else 0.0),
        "pertwide_demse": float(np.mean(deg_metrics) if deg_metrics else 0.0),
    }


def sign_flip_exact(
    pert_predictions: dict[int, list[torch.Tensor]],
    adata: ad.AnnData,
    cond2de: dict[str, np.ndarray],
    idx2pert: dict[int, str],
) -> dict[str, float]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    conds = adata.obs["condition"].astype(str).to_numpy()
    ctrl_mean = torch.tensor(np.array(adata[conds == "ctrl"].X.mean(axis=0)).flatten(), device=device, dtype=torch.float32)
    metrics_all = []
    metrics_de = []
    for pertnum, pred_samples in pert_predictions.items():
        condition = idx2pert[pertnum]
        gt_mask = conds == condition
        if not np.any(gt_mask):
            continue
        gt_mean = torch.tensor(np.array(adata[gt_mask].X.mean(axis=0)).flatten(), device=device, dtype=torch.float32)
        pred_mean = torch.stack(pred_samples).to(device).mean(dim=0)
        true_diff = gt_mean - ctrl_mean
        pred_diff = pred_mean - ctrl_mean
        flip_mask = (torch.sign(true_diff) != torch.sign(pred_diff)).float()
        metrics_all.append(float(flip_mask.mean().item()))
        de_idx = valid_de_gene_indices(cond2de.get(condition, []), flip_mask.shape[0])
        if len(de_idx) > 0:
            metrics_de.append(float(flip_mask[de_idx].mean().item()))
    return {
        "pertwide_flip_all": float(np.mean(metrics_all) if metrics_all else 0.0),
        "pertwide_flip_de": float(np.mean(metrics_de) if metrics_de else 0.0),
    }


def pseudobulk_pearson_exact(
    pert_predictions: dict[int, list[torch.Tensor]],
    adata: ad.AnnData,
    idx2pert: dict[int, str],
    cond2de: dict[str, np.ndarray],
) -> dict[str, float]:
    conds = adata.obs["condition"].astype(str).to_numpy()
    metrics_mean = []
    metrics_sum = []
    metrics_mean_de = []
    metrics_sum_de = []
    for pertnum, pred_samples in pert_predictions.items():
        condition = idx2pert[pertnum]
        gt_mask = conds == condition
        if not np.any(gt_mask):
            continue
        gt_matrix = dense_2d(adata[gt_mask].X)
        pred_matrix = torch.stack(pred_samples).detach().cpu().numpy()

        gt_mean = gt_matrix.mean(axis=0)
        pred_mean = pred_matrix.mean(axis=0)
        metrics_mean.append(safe_pearsonr(gt_mean, pred_mean))

        gt_sum = gt_matrix.sum(axis=0)
        pred_sum = pred_matrix.sum(axis=0)
        gt_log = np.log1p((gt_sum / (gt_sum.sum() + 1e-8)) * 1e4)
        pred_log = np.log1p((pred_sum / (pred_sum.sum() + 1e-8)) * 1e4)
        metrics_sum.append(safe_pearsonr(gt_log, pred_log))

        de_idx = valid_de_gene_indices(cond2de.get(condition, []), gt_mean.shape[0])
        if len(de_idx) > 0:
            metrics_mean_de.append(safe_pearsonr(gt_mean[de_idx], pred_mean[de_idx]))
            metrics_sum_de.append(safe_pearsonr(gt_log[de_idx], pred_log[de_idx]))
    return {
        "pcc_mean_gears": float(np.mean(metrics_mean) if metrics_mean else 0.0),
        "pcc_sum_prob": float(np.mean(metrics_sum) if metrics_sum else 0.0),
        "pcc_mean_gears_de": float(np.mean(metrics_mean_de) if metrics_mean_de else 0.0),
        "pcc_sum_prob_de": float(np.mean(metrics_sum_de) if metrics_sum_de else 0.0),
    }


def pseudobulk_delta_pearson_exact(
    pert_predictions: dict[int, list[torch.Tensor]],
    adata: ad.AnnData,
    idx2pert: dict[int, str],
    cond2de: dict[str, np.ndarray],
) -> dict[str, float]:
    conds = adata.obs["condition"].astype(str).to_numpy()
    ctrl_matrix = dense_2d(adata[conds == "ctrl"].X)
    ctrl_mean = ctrl_matrix.mean(axis=0)
    ctrl_sum = ctrl_matrix.sum(axis=0)
    ctrl_log = np.log1p((ctrl_sum / (ctrl_sum.sum() + 1e-8)) * 1e4)

    metrics_mean = []
    metrics_sum = []
    metrics_mean_de = []
    metrics_sum_de = []

    for pertnum, pred_samples in pert_predictions.items():
        condition = idx2pert[pertnum]
        gt_mask = conds == condition
        if not np.any(gt_mask):
            continue
        gt_matrix = dense_2d(adata[gt_mask].X)
        pred_matrix = torch.stack(pred_samples).detach().cpu().numpy()

        gt_mean = gt_matrix.mean(axis=0)
        pred_mean = pred_matrix.mean(axis=0)
        gt_delta_mean = gt_mean - ctrl_mean
        pred_delta_mean = pred_mean - ctrl_mean
        metrics_mean.append(safe_pearsonr(gt_delta_mean, pred_delta_mean))

        gt_sum = gt_matrix.sum(axis=0)
        pred_sum = pred_matrix.sum(axis=0)
        gt_log = np.log1p((gt_sum / (gt_sum.sum() + 1e-8)) * 1e4)
        pred_log = np.log1p((pred_sum / (pred_sum.sum() + 1e-8)) * 1e4)
        gt_delta_sum = gt_log - ctrl_log
        pred_delta_sum = pred_log - ctrl_log
        metrics_sum.append(safe_pearsonr(gt_delta_sum, pred_delta_sum))

        de_idx = valid_de_gene_indices(cond2de.get(condition, []), gt_delta_mean.shape[0])
        if len(de_idx) > 0:
            metrics_mean_de.append(safe_pearsonr(gt_delta_mean[de_idx], pred_delta_mean[de_idx]))
            metrics_sum_de.append(safe_pearsonr(gt_delta_sum[de_idx], pred_delta_sum[de_idx]))
    return {
        "pcc_delta_mean": float(np.mean(metrics_mean) if metrics_mean else 0.0),
        "pcc_delta_sum": float(np.mean(metrics_sum) if metrics_sum else 0.0),
        "pcc_delta_mean_de": float(np.mean(metrics_mean_de) if metrics_mean_de else 0.0),
        "pcc_delta_sum_de": float(np.mean(metrics_sum_de) if metrics_sum_de else 0.0),
    }


def F_mse(x: torch.Tensor, y: torch.Tensor) -> float:
    return float(torch.nn.functional.mse_loss(x, y).item())


def exact_condition_iter(
    pert_predictions: dict[int, list[torch.Tensor]],
    adata: ad.AnnData,
    idx2pert: dict[int, str],
):
    conds = adata.obs["condition"].astype(str).to_numpy()
    for pertnum, pred_samples in pert_predictions.items():
        condition = idx2pert[pertnum]
        gt_mask = conds == condition
        if not np.any(gt_mask):
            continue
        pred_matrix = dense_2d(torch.stack(pred_samples).detach().cpu().numpy())
        gt_matrix = dense_2d(adata[gt_mask].X)
        if pred_matrix.shape[1] != gt_matrix.shape[1]:
            continue
        yield condition, pred_matrix, gt_matrix


def standardize_ot_matrices(pred_matrix: np.ndarray, gt_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pred_matrix = np.nan_to_num(pred_matrix.astype(np.float32), nan=0.0, posinf=1e4, neginf=-1e4)
    gt_matrix = np.nan_to_num(gt_matrix.astype(np.float32), nan=0.0, posinf=1e4, neginf=-1e4)
    pooled = np.concatenate([pred_matrix, gt_matrix], axis=0)
    center = pooled.mean(axis=0, keepdims=True)
    scale = np.clip(pooled.std(axis=0, keepdims=True), 1e-4, None)
    pred_matrix = np.clip((pred_matrix - center) / scale, -20.0, 20.0)
    gt_matrix = np.clip((gt_matrix - center) / scale, -20.0, 20.0)
    return pred_matrix, gt_matrix


def pairwise_euclidean_matrices(
    pred_matrix: np.ndarray,
    gt_matrix: np.ndarray,
    *,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Euclidean and squared-Euclidean costs, using GPU 1 when bound."""
    if device.type == "cuda":
        pred_tensor = torch.from_numpy(pred_matrix).to(device)
        gt_tensor = torch.from_numpy(gt_matrix).to(device)
        euclidean = torch.cdist(pred_tensor, gt_tensor, p=2)
        squared = euclidean.square()
        return squared.detach().cpu().numpy(), euclidean.detach().cpu().numpy()
    squared = pairwise_distances(pred_matrix, gt_matrix, metric="sqeuclidean", n_jobs=-1)
    euclidean = pairwise_distances(pred_matrix, gt_matrix, metric="euclidean", n_jobs=-1)
    return squared, euclidean


def distribution_metrics_exact(
    pert_predictions: dict[int, list[torch.Tensor]],
    adata: ad.AnnData,
    idx2pert: dict[int, str],
    seed: int = 0,
) -> dict[str, float]:
    wass2_metrics = []
    emd_metrics = []
    sinkhorn_metrics = []
    sw_metrics = []
    mmd_metrics = []
    rng = np.random.default_rng(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for _, pred_matrix, gt_matrix in exact_condition_iter(pert_predictions, adata, idx2pert):
        n_pred = pred_matrix.shape[0]
        n_gt = gt_matrix.shape[0]
        if n_pred == 0 or n_gt == 0:
            continue

        M_sq, M_euc = pairwise_euclidean_matrices(pred_matrix, gt_matrix, device=device)
        w_pred = np.ones(n_pred, dtype=np.float64) / n_pred
        w_gt = np.ones(n_gt, dtype=np.float64) / n_gt
        try:
            wass2_metrics.append(float(np.sqrt(pot.emd2(w_pred, w_gt, M_sq, numItermax=1000000))))
        except Exception:
            pass

        try:
            emd_cost = pot.emd2(w_pred, w_gt, M_euc, numItermax=1000000)
            if np.isfinite(emd_cost):
                emd_metrics.append(float(emd_cost))
        except Exception:
            pass

        try:
            pred_std, gt_std = standardize_ot_matrices(pred_matrix, gt_matrix)
            M_sink = pairwise_distances(pred_std, gt_std, metric="sqeuclidean", n_jobs=-1)
            sink = pot.sinkhorn2(
                w_pred,
                w_gt,
                M_sink,
                reg=1.0,
                numIterMax=5000,
                stopThr=1e-7,
                method="sinkhorn_log",
                warn=False,
            )
            if np.isfinite(sink):
                sinkhorn_metrics.append(float(sink))
        except Exception:
            pass

        try:
            sw = pot.sliced_wasserstein_distance(
                torch.from_numpy(pred_matrix).to(device),
                torch.from_numpy(gt_matrix).to(device),
                n_projections=50,
                seed=seed,
            )
            sw_value = float(sw.detach().cpu().item())
            if np.isfinite(sw_value):
                sw_metrics.append(sw_value)
        except Exception:
            pass

        min_n = min(n_pred, n_gt)
        if min_n >= 2:
            pred_idx = np.arange(n_pred) if n_pred == min_n else rng.choice(n_pred, size=min_n, replace=False)
            gt_idx = np.arange(n_gt) if n_gt == min_n else rng.choice(n_gt, size=min_n, replace=False)
            pred_t = torch.from_numpy(pred_matrix[pred_idx]).float()
            gt_t = torch.from_numpy(gt_matrix[gt_idx]).float()
            engine = Engine(lambda engine, batch: batch)
            metric = MaximumMeanDiscrepancy(var=1.0)
            metric.attach(engine, "mmd")
            try:
                state = engine.run([(pred_t, gt_t)], max_epochs=1)
                mmd = float(state.metrics["mmd"])
                if np.isfinite(mmd):
                    mmd_metrics.append(mmd)
            except Exception:
                pass

    return {
        "wass2_mean": float(np.mean(wass2_metrics) if wass2_metrics else 0.0),
        "emd_mean": float(np.mean(emd_metrics) if emd_metrics else 0.0),
        "sinkhorn_mean": float(np.mean(sinkhorn_metrics) if sinkhorn_metrics else 0.0),
        "sliced_wasserstein_mean": float(np.mean(sw_metrics) if sw_metrics else 0.0),
        "mmd_mean": float(np.mean(mmd_metrics) if mmd_metrics else 0.0),
    }


def resolve_split_json(
    *,
    args: argparse.Namespace,
    dataset: str,
    fold: int,
) -> Path:
    candidates = []
    if args.split_root is not None:
        candidates.append(args.split_root / dataset / f"fold_{fold}.json")
    candidates.extend(
        [
            args.txpert_root / "fixed_split_artifacts_20260708" / "canonical_json" / dataset / f"fold_{fold}.json",
            args.distributedscnot_root
            / "benchmark_runs"
            / "fivefold_retrieval_prior_ablations"
            / "od_rsr_canonical_fivefold"
            / "splits"
            / dataset
            / f"fold_{fold}.json",
            args.distributedscnot_root
            / "benchmark_runs"
            / "retrieval_otgenepert_task_benchmark"
            / "splits"
            / dataset
            / f"fold_{fold}.json",
        ]
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"No canonical split JSON found for {dataset} fold {fold}; checked: "
        + ", ".join(str(path) for path in candidates)
    )


def archive_prediction_entry(dataset: str, fold: int) -> str:
    if dataset in {"adamson", "norman", "dixit"}:
        return f"txpert/otgenepert_metrics_eval_20260711/predictions/{dataset}/fold_{fold}/test_results.pkl"
    return (
        "txpert/regular_replogle_fixed_splits_20260726/"
        f"inference_predictions/{dataset}/gat/fold_{fold}/test_results.pkl"
    )


def load_prediction_payload(
    *,
    results_pkl_path: Path,
    prediction_archive: Path | None,
    dataset: str,
    fold: int,
) -> tuple[dict[str, Any], str]:
    if prediction_archive is not None:
        entry = archive_prediction_entry(dataset, fold)
        with zipfile.ZipFile(prediction_archive) as archive:
            try:
                with archive.open(entry) as handle:
                    return pickle.load(handle), f"{prediction_archive}!{entry}"
            except KeyError as exc:
                raise FileNotFoundError(f"Prediction archive entry not found: {entry}") from exc
    if not results_pkl_path.exists():
        raise FileNotFoundError(f"Missing TxPert prediction artifact: {results_pkl_path}")
    with results_pkl_path.open("rb") as handle:
        return pickle.load(handle), str(results_pkl_path)


def run_txpert_predict(
    *,
    python_bin: str,
    txpert_root: Path,
    dataset: str,
    fold: int,
    run_name: str,
    save_dir: Path,
) -> None:
    inner_root = txpert_root / "TxPert"
    config_path = txpert_root / "runs" / "fivefold_fixed_splits" / run_name / "generated_configs" / dataset / "gat"
    checkpoint_path = txpert_root / "runs" / "fivefold_fixed_splits" / run_name / "runs" / dataset / "gat" / f"fold_{fold}" / "checkpoints" / "last.ckpt"
    save_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        python_bin,
        str(inner_root / "main.py"),
        "--config-path",
        str(config_path),
        "--config-name",
        f"fold_{fold}",
        "mode=predict",
        f"checkpoint_name={checkpoint_path}",
        f"save_dir={save_dir}",
        "download_zenodo=false",
        f"hydra.run.dir={save_dir / 'hydra_run'}",
        "hydra.output_subdir=null",
    ]
    env = os.environ.copy()
    env.setdefault("WANDB_MODE", "disabled")
    env.setdefault("NUMBA_CACHE_DIR", str(save_dir / "numba_cache"))
    env.setdefault("MPLCONFIGDIR", str(save_dir / "matplotlib"))
    subprocess.run(cmd, cwd=save_dir, env=env, check=True)


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["dataset"]), str(row["model"]))].append(row)
    out = []
    for (dataset, model), group_rows in sorted(grouped.items()):
        summary = {"dataset": dataset, "model": model, "num_completed_folds": len(group_rows)}
        metric_keys = [k for k in group_rows[0].keys() if k not in {"dataset", "model", "fold", "metrics_path", "prediction_dir"}]
        for key in metric_keys:
            vals = [float(r[key]) for r in group_rows if r.get(key) not in (None, "")]
            if vals:
                summary[f"{key}_mean"] = float(np.mean(vals))
                summary[f"{key}_std"] = float(np.std(vals))
        out.append(summary)
    return out


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    if args.prediction_archive is not None and not args.prediction_archive.exists():
        raise FileNotFoundError(f"Prediction archive not found: {args.prediction_archive}")

    dataset_cache: dict[str, ad.AnnData] = {}
    fold_rows: list[dict[str, Any]] = []

    for dataset in args.datasets:
        if dataset not in dataset_cache:
            h5ad_path = args.distributedscnot_root / "datasets" / dataset / dataset / "perturb_processed_embeddings.h5ad"
            dataset_cache[dataset] = ad.read_h5ad(h5ad_path)
        full_adata = dataset_cache[dataset]

        for fold in args.folds:
            print(f"[txpert-eval] dataset={dataset} fold={fold}", flush=True)
            prediction_dir = args.output_root / "predictions" / dataset / f"fold_{fold}"
            results_pkl = prediction_dir / "test_results.pkl"
            if args.prediction_archive is None and not args.skip_predict and not results_pkl.exists():
                run_txpert_predict(
                    python_bin=args.python_bin,
                    txpert_root=args.txpert_root,
                    dataset=dataset,
                    fold=fold,
                    run_name=args.run_name,
                    save_dir=prediction_dir,
                )
            payload, prediction_source = load_prediction_payload(
                results_pkl_path=results_pkl,
                prediction_archive=args.prediction_archive,
                dataset=dataset,
                fold=fold,
            )
            outputs = np.asarray(payload["output"], dtype=np.float32)
            if outputs.ndim != 2:
                raise ValueError(f"Unexpected TxPert output shape for {dataset} fold {fold}: {outputs.shape}")
            eval_adata, feature_diagnostics = align_feature_space(full_adata, outputs.shape[1], dataset)
            split_json_path = resolve_split_json(args=args, dataset=dataset, fold=fold)
            test_adata = build_test_adata(eval_adata, split_json_path)
            cond2de = build_condition_to_de_idx(test_adata)
            pert_predictions, idx2pert, prediction_counts = build_prediction_dict(payload)
            held_conditions = condition_set_from_split(split_json_path)
            predicted_conditions = set(idx2pert.values())
            missing_predictions = sorted(held_conditions - predicted_conditions)
            unmatched_predictions = sorted(predicted_conditions - held_conditions)
            test_conditions_present = {
                canonical_condition_label(condition)
                for condition in test_adata.obs["condition"].astype(str).unique()
                if canonical_condition_label(condition) != "ctrl"
            }
            missing_test_conditions = sorted(held_conditions - test_conditions_present)
            test_condition_counts = test_adata.obs["condition"].astype(str).value_counts().to_dict()
            cell_count_mismatches = []
            for condition in sorted(predicted_conditions & test_conditions_present):
                expected_count = int(test_condition_counts.get(condition, 0))
                observed_count = int(prediction_counts.get(condition, 0))
                if expected_count != observed_count:
                    cell_count_mismatches.append(
                        {
                            "condition": condition,
                            "test_adata_cells": expected_count,
                            "predicted_cells": observed_count,
                        }
                    )
            missing_de = [
                condition
                for condition in idx2pert.values()
                if valid_de_gene_indices(cond2de.get(condition, []), test_adata.n_vars).size != 20
            ]
            if missing_de:
                raise ValueError(
                    "Predicted held-out conditions do not have exactly 20 resolved DE genes; "
                    "refusing to emit invalid DE metrics: "
                    f"{missing_de[:10]}"
                )
            if unmatched_predictions:
                raise ValueError(
                    f"Predicted conditions are outside the held-out split for {dataset} fold {fold}: "
                    f"{unmatched_predictions[:10]}"
                )
            if missing_test_conditions:
                raise ValueError(
                    f"Canonical split conditions are absent from the evaluated H5AD for {dataset} fold {fold}: "
                    f"{missing_test_conditions[:10]}"
                )
            if cell_count_mismatches:
                raise ValueError(
                    f"Prediction/test cell-count mismatch for {dataset} fold {fold}: "
                    f"{cell_count_mismatches[:5]}"
                )
            pvalues = collect_pvalues_sampled(
                pert_predictions,
                test_adata,
                idx2pert,
                reference_size=args.pvalue_reference_size,
                seed=fold,
            )
            avg_pvalue = float(np.mean([np.mean(v) for v in pvalues.values()])) if pvalues else float("nan")
            mse_metrics = mean_aggregated_pseudobulk_mse_exact(pert_predictions, test_adata, cond2de, idx2pert)
            signflip_metrics = sign_flip_exact(pert_predictions, test_adata, cond2de, idx2pert)
            pearson_metrics = pseudobulk_pearson_exact(pert_predictions, test_adata, idx2pert, cond2de)
            delta_metrics = pseudobulk_delta_pearson_exact(pert_predictions, test_adata, idx2pert, cond2de)
            dist_metrics = distribution_metrics_exact(pert_predictions, test_adata, idx2pert, seed=fold)

            resolved_de_counts = {
                condition: int(valid_de_gene_indices(cond2de.get(condition, []), test_adata.n_vars).size)
                for condition in sorted(predicted_conditions)
            }
            validation = {
                "dataset": dataset,
                "fold": fold,
                "split_path": str(split_json_path),
                "split_sha256": sha256_file(split_json_path),
                "prediction_source": prediction_source,
                "prediction_output_shape": list(outputs.shape),
                "feature_space": feature_diagnostics,
                "n_test_cells_including_control": int(test_adata.n_obs),
                "n_control_cells": int(np.sum(test_adata.obs["condition"].astype(str).to_numpy() == "ctrl")),
                "n_heldout_test_conditions": len(held_conditions),
                "n_test_conditions_present": len(test_conditions_present),
                "n_predicted_conditions": len(predicted_conditions),
                "n_matched_predicted_conditions": len(predicted_conditions & held_conditions),
                "n_conditions_with_de_mapping": sum(count == 20 for count in resolved_de_counts.values()),
                "resolved_de_genes_per_predicted_condition": resolved_de_counts,
                "missing_predictions": missing_predictions,
                "unmatched_predictions": unmatched_predictions,
                "missing_test_conditions": missing_test_conditions,
                "cell_count_mismatches": cell_count_mismatches,
                "pvalue_reference_size": min(args.pvalue_reference_size, int(test_adata.n_obs)),
                "pvalue_method": "deterministic_common_reference_sample",
                "pcc_equals_pcc_de": math.isclose(
                    pearson_metrics["pcc_mean_gears"],
                    pearson_metrics["pcc_mean_gears_de"],
                    rel_tol=0.0,
                    abs_tol=1e-12,
                ),
                "delta_pcc_equals_delta_pcc_de": math.isclose(
                    delta_metrics["pcc_delta_mean"],
                    delta_metrics["pcc_delta_mean_de"],
                    rel_tol=0.0,
                    abs_tol=1e-12,
                ),
            }

            metrics = {
                "dataset": dataset,
                "model": "txpert",
                "fold": fold,
                "prediction_dir": prediction_source,
                "metrics_path": str(args.output_root / "runs" / dataset / "txpert" / f"fold_{fold}" / "ot_gene_pert_metrics.json"),
                "test/mse": mse_metrics["pertwide_mse"],
                "test/de_mse": mse_metrics["pertwide_demse"],
                "test/avg_pvalue": avg_pvalue,
                "test/pseudo_bulked_pcc": pearson_metrics["pcc_mean_gears"],
                "test/pseudo_bulked_pcc_de": pearson_metrics["pcc_mean_gears_de"],
                "test/pseudo_bulked_delta_pcc": delta_metrics["pcc_delta_mean"],
                "test/pseudo_bulked_delta_pcc_de": delta_metrics["pcc_delta_mean_de"],
                "test/signflip_percentage": signflip_metrics["pertwide_flip_all"],
                "test/singflip_percentage_de": signflip_metrics["pertwide_flip_de"],
                "test/wass2_dist": dist_metrics["wass2_mean"],
                "test/emd_dist": dist_metrics["emd_mean"],
                "test/sinkhorn_dist": dist_metrics["sinkhorn_mean"],
                "test/sliced_wasserstein_dist": dist_metrics["sliced_wasserstein_mean"],
                "test/mmd": dist_metrics["mmd_mean"],
                "test/n_test_conditions": len(held_conditions),
                "test/n_predicted_conditions": len(predicted_conditions),
                "test/n_de_conditions": validation["n_conditions_with_de_mapping"],
                "test/pvalue_reference_size": validation["pvalue_reference_size"],
                "test/pvalue_approximate": True,
            }
            metrics_path = Path(metrics["metrics_path"])
            write_json(metrics_path, {k: v for k, v in metrics.items() if k not in {"dataset", "model", "fold", "prediction_dir", "metrics_path"}})
            write_json(metrics_path.with_name("validation.json"), validation)
            fold_rows.append(metrics)

    summary_rows = summarize(fold_rows)
    write_csv(args.output_root / "fold_metrics.csv", fold_rows)
    write_json(args.output_root / "fold_metrics.json", fold_rows)
    write_csv(args.output_root / "summary_metrics.csv", summary_rows)
    write_json(args.output_root / "summary_metrics.json", summary_rows)
    print(f"Wrote results to {args.output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
