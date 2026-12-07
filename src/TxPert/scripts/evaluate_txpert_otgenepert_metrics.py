#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import ot as pot
import pandas as pd
import torch
from ignite.engine import Engine
from ignite.metrics import MaximumMeanDiscrepancy
from sklearn.metrics import pairwise_distances
from sklearn.neighbors import NearestNeighbors


DEFAULT_RUN_NAME = "replogle_txpert_fixed_splits_20260726"
DEFAULT_DATASETS = ("replogle_k562_essential", "replogle_rpe1_essential")
DEFAULT_FOLDS = (0, 1, 2, 3, 4)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run TxPert predict mode from saved checkpoints and score with the same "
            "OTGenePert-style metrics used for retrieval model reports."
        )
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
        default=Path("runs") / "txpert_otgenepert_metrics_eval",
    )
    parser.add_argument(
        "--split-root",
        type=Path,
        default=Path(
            "/scratch/saigum/DistributedscNOT/benchmark_runs/fivefold_retrieval_prior_ablations/replogle_retrieval_family_v1/splits"
        ),
    )
    parser.add_argument(
        "--skip-predict",
        action="store_true",
        help="Assume prediction artifacts already exist and only run evaluation.",
    )
    return parser.parse_args()


def dense_1d(x: Any) -> np.ndarray:
    if hasattr(x, "toarray"):
        x = x.toarray()
    return np.asarray(x, dtype=np.float32).reshape(-1)


def dense_2d(x: Any) -> np.ndarray:
    if hasattr(x, "toarray"):
        x = x.toarray()
    out = np.asarray(x, dtype=np.float32)
    if out.ndim == 1:
        out = out.reshape(1, -1)
    return out


def safe_pearsonr(x: Any, y: Any) -> float:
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


def valid_de_gene_indices(de_idx: Any, upper_bound: int) -> np.ndarray:
    indices = np.asarray(de_idx, dtype=np.int64).reshape(-1)
    return indices[(indices >= 0) & (indices < upper_bound)]


def parse_condition_from_condition_name(condition_name: str) -> str:
    parts = str(condition_name).split("_")
    if len(parts) < 3:
        raise ValueError(f"Unexpected condition_name format: {condition_name}")
    return parts[1]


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


def build_condition_to_de_idx(adata: ad.AnnData) -> dict[str, np.ndarray]:
    rank_groups = adata.uns.get("rank_genes_groups_cov_all", {})
    gene_to_idx = {str(gene): idx for idx, gene in enumerate(adata.var_names)}
    out: dict[str, np.ndarray] = {}
    if not hasattr(rank_groups, "keys"):
        return out
    for key in rank_groups.keys():
        condition = parse_condition_from_condition_name(str(key))
        out[condition] = np.array(
            [gene_to_idx[gene] for gene in rank_groups[key] if gene in gene_to_idx],
            dtype=np.int64,
        )
    return out


def build_prediction_dict(
    results_pkl_path: Path,
) -> tuple[dict[int, list[torch.Tensor]], dict[int, str]]:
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
    def get_p_values_batch(sample_set: np.ndarray, batch_samples: np.ndarray) -> np.ndarray:
        n = len(sample_set)
        nbrs = NearestNeighbors(n_neighbors=2).fit(sample_set)
        ref_distances, _ = nbrs.kneighbors(sample_set)
        ref_scores = ref_distances[:, 1]
        batch_distances, _ = nbrs.kneighbors(batch_samples, n_neighbors=1)
        batch_scores = batch_distances.flatten()
        is_stranger = ref_scores[None, :] >= batch_scores[:, None]
        n_stranger = np.sum(is_stranger, axis=1)
        return (n_stranger + 1) / (n + 1)

    pvalue_dict: dict[int, np.ndarray] = {}
    conds = test_adata.obs["condition"].astype(str).to_numpy()
    for pertnum, preds in pert_predictions.items():
        condition = idx2pert[pertnum]
        sample_set = dense_2d(test_adata.X[conds != condition])
        pred_array = np.array([pred.numpy() for pred in preds], dtype=np.float32)
        pvalue_dict[pertnum] = get_p_values_batch(sample_set, pred_array)
    return pvalue_dict


def f_mse(x: torch.Tensor, y: torch.Tensor) -> float:
    return float(torch.nn.functional.mse_loss(x, y).item())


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
        gt_mean = torch.tensor(
            np.array(adata[gt_mask].X.mean(axis=0)).flatten(),
            device=device,
            dtype=torch.float32,
        )
        pred_mean = torch.stack(pred_samples).to(device).mean(dim=0)
        metrics.append(f_mse(pred_mean, gt_mean))
        de_idx = valid_de_gene_indices(cond2de.get(condition, []), gt_mean.shape[0])
        if len(de_idx) > 0:
            deg_metrics.append(f_mse(pred_mean[de_idx], gt_mean[de_idx]))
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
    ctrl_mean = torch.tensor(
        np.array(adata[conds == "ctrl"].X.mean(axis=0)).flatten(),
        device=device,
        dtype=torch.float32,
    )
    metrics_all = []
    metrics_de = []
    for pertnum, pred_samples in pert_predictions.items():
        condition = idx2pert[pertnum]
        gt_mask = conds == condition
        if not np.any(gt_mask):
            continue
        gt_mean = torch.tensor(
            np.array(adata[gt_mask].X.mean(axis=0)).flatten(),
            device=device,
            dtype=torch.float32,
        )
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
            metrics_mean_de.append(
                safe_pearsonr(gt_delta_mean[de_idx], pred_delta_mean[de_idx])
            )
            metrics_sum_de.append(
                safe_pearsonr(gt_delta_sum[de_idx], pred_delta_sum[de_idx])
            )
    return {
        "pcc_delta_mean": float(np.mean(metrics_mean) if metrics_mean else 0.0),
        "pcc_delta_sum": float(np.mean(metrics_sum) if metrics_sum else 0.0),
        "pcc_delta_mean_de": float(np.mean(metrics_mean_de) if metrics_mean_de else 0.0),
        "pcc_delta_sum_de": float(np.mean(metrics_sum_de) if metrics_sum_de else 0.0),
    }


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


def standardize_ot_matrices(
    pred_matrix: np.ndarray,
    gt_matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    pred_matrix = np.nan_to_num(
        pred_matrix.astype(np.float32),
        nan=0.0,
        posinf=1e4,
        neginf=-1e4,
    )
    gt_matrix = np.nan_to_num(
        gt_matrix.astype(np.float32),
        nan=0.0,
        posinf=1e4,
        neginf=-1e4,
    )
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

        m_sq = pairwise_distances(pred_matrix, gt_matrix, metric="sqeuclidean", n_jobs=-1)
        w_pred = np.ones(n_pred, dtype=np.float64) / n_pred
        w_gt = np.ones(n_gt, dtype=np.float64) / n_gt
        try:
            wass2_metrics.append(float(np.sqrt(pot.emd2(w_pred, w_gt, m_sq, numItermax=1000000))))
        except Exception:
            pass

        m_euc = pairwise_distances(pred_matrix, gt_matrix, metric="euclidean", n_jobs=-1)
        try:
            emd_cost = pot.emd2(w_pred, w_gt, m_euc, numItermax=1000000)
            if np.isfinite(emd_cost):
                emd_metrics.append(float(emd_cost))
        except Exception:
            pass

        try:
            pred_std, gt_std = standardize_ot_matrices(pred_matrix, gt_matrix)
            m_sink = pairwise_distances(pred_std, gt_std, metric="sqeuclidean", n_jobs=-1)
            sink = pot.sinkhorn2(
                w_pred,
                w_gt,
                m_sink,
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
            pred_idx = np.arange(n_pred) if n_pred == min_n else rng.choice(
                n_pred, size=min_n, replace=False
            )
            gt_idx = np.arange(n_gt) if n_gt == min_n else rng.choice(
                n_gt, size=min_n, replace=False
            )
            pred_t = torch.from_numpy(pred_matrix[pred_idx]).float()
            gt_t = torch.from_numpy(gt_matrix[gt_idx]).float()
            engine = Engine(lambda engine, batch: batch)
            metric = MaximumMeanDiscrepancy(var=1.0)
            metric.attach(engine, "mmd")
            try:
                state = engine.run([(pred_t, gt_t)], max_epochs=1)
                mmd_value = float(state.metrics["mmd"])
                if np.isfinite(mmd_value):
                    mmd_metrics.append(mmd_value)
            except Exception:
                pass

    return {
        "wass2_mean": float(np.mean(wass2_metrics) if wass2_metrics else 0.0),
        "emd_mean": float(np.mean(emd_metrics) if emd_metrics else 0.0),
        "sinkhorn_mean": float(np.mean(sinkhorn_metrics) if sinkhorn_metrics else 0.0),
        "sliced_wasserstein_mean": float(np.mean(sw_metrics) if sw_metrics else 0.0),
        "mmd_mean": float(np.mean(mmd_metrics) if mmd_metrics else 0.0),
    }


def read_best_checkpoint(metrics_csv_path: Path, checkpoint_dir: Path) -> Path:
    rows = pd.read_csv(metrics_csv_path)
    if "val_pearson_delta" not in rows.columns:
        raise ValueError(f"Missing val_pearson_delta in {metrics_csv_path}")
    best_row = rows.loc[rows["val_pearson_delta"].astype(float).idxmax()]
    epoch_value = int(best_row["epoch"])
    matches = sorted(checkpoint_dir.glob(f"epoch={epoch_value}-step=*.ckpt"))
    valid_matches = [
        match for match in matches if match.exists() and not match.is_symlink()
    ]
    if valid_matches:
        return valid_matches[0]
    last_ckpt = checkpoint_dir / "last.ckpt"
    if last_ckpt.exists():
        return last_ckpt
    any_valid = [
        path
        for path in sorted(checkpoint_dir.glob("*.ckpt"))
        if path.exists() and not path.is_symlink()
    ]
    if any_valid:
        return any_valid[0]
    raise FileNotFoundError(f"No checkpoint found in {checkpoint_dir}")


def run_txpert_predict(
    *,
    python_bin: str,
    txpert_root: Path,
    run_name: str,
    dataset: str,
    fold: int,
    save_dir: Path,
) -> None:
    config_dir = (
        txpert_root
        / "runs"
        / "fivefold_fixed_splits"
        / run_name
        / "generated_configs"
        / dataset
        / "gat"
    )
    run_dir = (
        txpert_root
        / "runs"
        / "fivefold_fixed_splits"
        / run_name
        / "runs"
        / dataset
        / "gat"
        / f"fold_{fold}"
    )
    checkpoint_dir = run_dir / "checkpoints"
    metrics_csv_path = run_dir / "lightning_logs" / "version_0" / "metrics.csv"
    checkpoint_path = read_best_checkpoint(metrics_csv_path, checkpoint_dir)

    save_dir.mkdir(parents=True, exist_ok=True)
    save_dir = save_dir.resolve()
    checkpoint_alias = save_dir / "selected.ckpt"
    if checkpoint_alias.exists() or checkpoint_alias.is_symlink():
        checkpoint_alias.unlink()
    shutil.copy2(checkpoint_path, checkpoint_alias)
    cmd = [
        python_bin,
        str(txpert_root / "main.py"),
        "--config-path",
        str(config_dir),
        "--config-name",
        f"fold_{fold}",
        "mode=predict",
        f"+checkpoint_name={checkpoint_alias}",
        f"+save_dir={save_dir}",
        "download_zenodo=false",
        f"hydra.run.dir={save_dir / 'hydra_run'}",
        "hydra.output_subdir=null",
    ]
    env = os.environ.copy()
    env.setdefault("WANDB_MODE", "disabled")
    env.setdefault("NUMBA_CACHE_DIR", str(save_dir / "numba_cache"))
    env.setdefault("MPLCONFIGDIR", str(save_dir / "matplotlib"))
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    env.setdefault("TXPERT_SKIP_H5AD_EXPORT", "1")
    subprocess.run(cmd, cwd=txpert_root, env=env, check=True)


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["dataset"])].append(row)

    out = []
    for dataset, group_rows in sorted(grouped.items()):
        summary: dict[str, Any] = {
            "dataset": dataset,
            "model": "txpert",
            "num_completed_folds": len(group_rows),
        }
        metric_keys = [
            key
            for key in group_rows[0].keys()
            if key not in {"dataset", "model", "fold", "metrics_path", "prediction_dir"}
        ]
        for key in metric_keys:
            vals = [float(row[key]) for row in group_rows if row.get(key) not in (None, "")]
            if vals:
                summary[f"{key}_mean"] = float(np.mean(vals))
                summary[f"{key}_std"] = float(np.std(vals))
        out.append(summary)
    return out


def load_dataset_h5ad(distributedscnot_root: Path, dataset: str) -> ad.AnnData:
    h5ad_path = (
        distributedscnot_root
        / "datasets"
        / dataset
        / dataset
        / "perturb_processed_embeddings.h5ad"
    )
    return ad.read_h5ad(h5ad_path)


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)

    dataset_cache: dict[str, ad.AnnData] = {}
    fold_rows: list[dict[str, Any]] = []

    for dataset in args.datasets:
        if dataset not in dataset_cache:
            dataset_cache[dataset] = load_dataset_h5ad(args.distributedscnot_root, dataset)
        full_adata = dataset_cache[dataset]

        for fold in args.folds:
            print(f"[txpert-eval] dataset={dataset} fold={fold}", flush=True)
            prediction_dir = args.output_root / "predictions" / dataset / f"fold_{fold}"
            results_pkl = prediction_dir / "test_results.pkl"
            if not args.skip_predict and not results_pkl.exists():
                run_txpert_predict(
                    python_bin=args.python_bin,
                    txpert_root=args.txpert_root,
                    run_name=args.run_name,
                    dataset=dataset,
                    fold=fold,
                    save_dir=prediction_dir,
                )
            if not results_pkl.exists():
                raise FileNotFoundError(f"Missing TxPert prediction artifact: {results_pkl}")

            split_json_path = args.split_root / dataset / f"fold_{fold}.json"
            test_adata = build_test_adata(full_adata, split_json_path)
            cond2de = build_condition_to_de_idx(test_adata)
            pert_predictions, idx2pert = build_prediction_dict(results_pkl)
            pvalues = collect_pvalues_exact(pert_predictions, test_adata, idx2pert)
            avg_pvalue = float(np.mean([np.mean(v) for v in pvalues.values()])) if pvalues else 0.0
            mse_metrics = mean_aggregated_pseudobulk_mse_exact(
                pert_predictions, test_adata, cond2de, idx2pert
            )
            signflip_metrics = sign_flip_exact(
                pert_predictions, test_adata, cond2de, idx2pert
            )
            pearson_metrics = pseudobulk_pearson_exact(
                pert_predictions, test_adata, idx2pert, cond2de
            )
            delta_metrics = pseudobulk_delta_pearson_exact(
                pert_predictions, test_adata, idx2pert, cond2de
            )
            dist_metrics = distribution_metrics_exact(
                pert_predictions, test_adata, idx2pert, seed=fold
            )

            metrics = {
                "dataset": dataset,
                "model": "txpert",
                "fold": fold,
                "prediction_dir": str(prediction_dir),
                "metrics_path": str(
                    args.output_root
                    / "runs"
                    / dataset
                    / "txpert"
                    / f"fold_{fold}"
                    / "ot_gene_pert_metrics.json"
                ),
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
            write_json(
                metrics_path,
                {
                    key: value
                    for key, value in metrics.items()
                    if key not in {"dataset", "model", "fold", "prediction_dir", "metrics_path"}
                },
            )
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
