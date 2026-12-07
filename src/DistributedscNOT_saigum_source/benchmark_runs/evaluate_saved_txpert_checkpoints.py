#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import pickle
import subprocess
import sys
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
        choices=list(DEFAULT_DATASETS),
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


def build_test_adata(full_adata: ad.AnnData, split_json_path: Path) -> ad.AnnData:
    split_payload = load_json(split_json_path)
    test_conds = set(map(str, split_payload["test_conds"]))
    mask = full_adata.obs["condition"].astype(str).isin(test_conds | {"ctrl"}).to_numpy()
    return full_adata[mask].copy()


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
        indices = [
            identifier_to_idx[str(gene)]
            for gene in ranked
            if str(gene) in identifier_to_idx
        ]
        if indices:
            out[condition] = np.asarray(indices, dtype=np.int64)
    # Norman obs labels were normalized from GENE+ctrl to ctrl+GENE while the
    # DE keys kept the original spelling.  Match datasets.py: the exact key
    # wins, otherwise fall back to the reversed single-gene spelling.
    for condition in list(out):
        parts = condition.split("+")
        if len(parts) == 2 and parts[1].lower() == "ctrl" and parts[0].lower() != "ctrl":
            out.setdefault(f"{parts[1]}+{parts[0]}", out[condition])
    return out


def build_prediction_dict(results_pkl_path: Path) -> tuple[dict[int, list[torch.Tensor]], dict[int, str]]:
    with results_pkl_path.open("rb") as handle:
        payload = pickle.load(handle)
    outputs = np.asarray(payload["output"], dtype=np.float32)
    condition_names = list(map(str, payload["pert_cond_names"]))
    pert_predictions: dict[int, list[torch.Tensor]] = defaultdict(list)
    idx2pert: dict[int, str] = {}
    pert2idx: dict[str, int] = {}
    for row_idx, condition_name in enumerate(condition_names):
        condition = parse_condition_from_condition_name(condition_name)
        if condition == "ctrl":
            continue
        if condition not in pert2idx:
            pert2idx[condition] = len(pert2idx)
            idx2pert[pert2idx[condition]] = condition
        pert_predictions[pert2idx[condition]].append(torch.from_numpy(outputs[row_idx]))
    return pert_predictions, idx2pert


def collect_pvalues_exact(
    pert_predictions: dict[int, list[torch.Tensor]],
    test_adata: ad.AnnData,
    idx2pert: dict[int, str],
) -> dict[int, np.ndarray]:
    from sklearn.neighbors import NearestNeighbors

    def get_p_values_batch(sample_set, batch_samples):
        n = len(sample_set)
        nbrs = NearestNeighbors(n_neighbors=2).fit(sample_set)
        ref_distances, _ = nbrs.kneighbors(sample_set)
        ref_scores = ref_distances[:, 1]
        batch_distances, _ = nbrs.kneighbors(batch_samples, n_neighbors=1)
        batch_scores = batch_distances.flatten()
        is_stranger = ref_scores[None, :] >= batch_scores[:, None]
        n_stranger = np.sum(is_stranger, axis=1)
        return (n_stranger + 1) / (n + 1)

    pvalue_dict = {}
    conds = test_adata.obs["condition"].astype(str).to_numpy()
    for pertnum, preds in pert_predictions.items():
        condition = idx2pert[pertnum]
        sample_set = test_adata.X[conds != condition]
        sample_set = dense_2d(sample_set)
        pred_array = np.array([pred.numpy() for pred in preds], dtype=np.float32)
        pvalue_dict[pertnum] = get_p_values_batch(sample_set, pred_array)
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

    for _, pred_matrix, gt_matrix in exact_condition_iter(pert_predictions, adata, idx2pert):
        n_pred = pred_matrix.shape[0]
        n_gt = gt_matrix.shape[0]
        if n_pred == 0 or n_gt == 0:
            continue

        M_sq = pairwise_distances(pred_matrix, gt_matrix, metric="sqeuclidean", n_jobs=-1)
        w_pred = np.ones(n_pred, dtype=np.float64) / n_pred
        w_gt = np.ones(n_gt, dtype=np.float64) / n_gt
        try:
            wass2_metrics.append(float(np.sqrt(pot.emd2(w_pred, w_gt, M_sq, numItermax=1000000))))
        except Exception:
            pass

        M_euc = pairwise_distances(pred_matrix, gt_matrix, metric="euclidean", n_jobs=-1)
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
                torch.from_numpy(pred_matrix),
                torch.from_numpy(gt_matrix),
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
            if not args.skip_predict and not results_pkl.exists():
                run_txpert_predict(
                    python_bin=args.python_bin,
                    txpert_root=args.txpert_root,
                    dataset=dataset,
                    fold=fold,
                    run_name=args.run_name,
                    save_dir=prediction_dir,
                )
            if not results_pkl.exists():
                raise FileNotFoundError(f"Missing TxPert prediction artifact: {results_pkl}")

            split_json_path = args.txpert_root / "fixed_split_artifacts_20260708" / "canonical_json" / dataset / f"fold_{fold}.json"
            test_adata = build_test_adata(full_adata, split_json_path)
            cond2de = build_condition_to_de_idx(test_adata)
            pert_predictions, idx2pert = build_prediction_dict(results_pkl)
            missing_de = [
                condition
                for condition in idx2pert.values()
                if not valid_de_gene_indices(cond2de.get(condition, []), test_adata.n_vars).size
            ]
            if missing_de:
                raise ValueError(
                    "No resolved DE genes for predicted held-out conditions; refusing to emit zero DE metrics: "
                    f"{missing_de[:10]}"
                )
            pvalues = collect_pvalues_exact(pert_predictions, test_adata, idx2pert)
            avg_pvalue = float(np.mean([np.mean(v) for v in pvalues.values()])) if pvalues else float("nan")
            mse_metrics = mean_aggregated_pseudobulk_mse_exact(pert_predictions, test_adata, cond2de, idx2pert)
            signflip_metrics = sign_flip_exact(pert_predictions, test_adata, cond2de, idx2pert)
            pearson_metrics = pseudobulk_pearson_exact(pert_predictions, test_adata, idx2pert, cond2de)
            delta_metrics = pseudobulk_delta_pearson_exact(pert_predictions, test_adata, idx2pert, cond2de)
            dist_metrics = distribution_metrics_exact(pert_predictions, test_adata, idx2pert, seed=fold)

            metrics = {
                "dataset": dataset,
                "model": "txpert",
                "fold": fold,
                "prediction_dir": str(prediction_dir),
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
            }
            metrics_path = Path(metrics["metrics_path"])
            write_json(metrics_path, {k: v for k, v in metrics.items() if k not in {"dataset", "model", "fold", "prediction_dir", "metrics_path"}})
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
