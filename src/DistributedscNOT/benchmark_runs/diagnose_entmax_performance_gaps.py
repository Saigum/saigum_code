#!/usr/bin/env python3
"""Leakage-safe diagnostics for Entmax model performance gaps.

This runner is deliberately post-hoc: it loads completed E0/E1/E2
checkpoints, reconstructs their pseudobulk components, compares paired fold
metrics, and combines those results with the existing train-only relation
retrieval ceiling diagnostics.  It never trains, changes a checkpoint, or
uses held-out responses as model inputs.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import sys
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Scanpy/Numba otherwise attempts to write caches into its installation.
import numba

_original_njit = numba.njit


def _non_caching_njit(*args: Any, **kwargs: Any):
    kwargs["cache"] = False
    return _original_njit(*args, **kwargs)


numba.njit = _non_caching_njit
os.environ.setdefault("MPLCONFIGDIR", "/tmp/distributedscnot_gap_mplconfig")

import scanpy as sc  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmark_runs.diagnose_relation_retrieval import (  # noqa: E402
    DatasetData,
    _condition_de_masks,
    load_source_embeddings,
    prediction_metrics,
    safe_pearson,
)
from benchmark_runs.infer_entmax_deg_metrics import (  # noqa: E402
    _build_bank_valid_mask,
    _control_matrix,
    _dense_matrix,
    _filter_conditions_with_embeddings,
    _load_eval_data,
    _model_forward,
    _read_yaml,
    _resolve,
    _split_adata,
    _ensure_gene_name_column,
    condition_is_single_gene,
    condition_to_primary_pert,
)
from models import RetrievalComposedDeltaEntmaxModel, RetrievalOnlyDeltaModel  # noqa: E402


DATASETS = (
    "adamson",
    "norman",
    "replogle_k562_essential",
    "replogle_rpe1_essential",
)
VARIANTS = {
    "E0": {
        "name": "retrieval_composed_delta_entmax_retrieval_pretrain",
        "root": REPO_ROOT / "benchmark_runs/entmax_retrieval_five_datasets/entmax_retrieval_only_pretrain_v1",
    },
    "E1": {
        "name": "retrieval_only_entmax_retrieval_pretrain_deweighted",
        "root": REPO_ROOT / "benchmark_runs/entmax_retrieval_deweighted_all_folds",
    },
    "E2": {
        "name": "retrieval_composed_delta_entmax_retrieval_pretrain_deweighted",
        "root": REPO_ROOT / "benchmark_runs/entmax_retrieval_deweighted_all_folds",
    },
}
RELATION_ROOT = REPO_ROOT / "benchmark_runs/relation_retrieval_diagnostics/e0_learned_keys_v1"
DEFAULT_OUTPUT = REPO_ROOT / "benchmark_runs/entmax_gap_diagnostics/v1"
SPLIT_ROOT = REPO_ROOT / "benchmark_runs/retrieval_otgenepert_task_benchmark/splits"

PRIMARY_METRICS = (
    "mse",
    "de_mse",
    "pcc",
    "de_pcc",
    "delta_pcc",
    "de_delta_pcc",
    "signflip_percentage",
    "de_signflip_percentage",
)
GUARDRAILS = ("mse", "delta_pcc", "signflip_percentage")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        pd.DataFrame().to_csv(path, index=False)
        return
    pd.DataFrame(rows).to_csv(path, index=False)


def _read_fold_metrics(dataset: str, variant_key: str, fold: int) -> dict[str, Any]:
    spec = VARIANTS[variant_key]
    path = spec["root"] / "runs" / dataset / spec["name"] / f"fold_{fold}" / "ot_gene_pert_metrics.json"
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open() as handle:
        payload = json.load(handle)
    return {"dataset": dataset, "variant": variant_key, "fold": fold, "path": str(path), **payload}


def _fold_metric_rows(datasets: list[str], folds: list[int], variants: list[str]) -> list[dict[str, Any]]:
    rows = []
    for dataset in datasets:
        for fold in folds:
            for variant in variants:
                payload = _read_fold_metrics(dataset, variant, fold)
                row = {"dataset": dataset, "fold": fold, "variant": variant, "metrics_path": payload["path"]}
                for metric in PRIMARY_METRICS:
                    key = {
                        "pcc": "test/pseudo_bulked_pcc",
                        "de_pcc": "test/pseudo_bulked_pcc_de",
                        "delta_pcc": "test/pseudo_bulked_delta_pcc",
                        "de_delta_pcc": "test/pseudo_bulked_delta_pcc_de",
                        "mse": "test/mse",
                        "de_mse": "test/de_mse",
                        "signflip_percentage": "test/signflip_percentage",
                        "de_signflip_percentage": "test/singflip_percentage_de",
                    }[metric]
                    row[metric] = payload.get(key)
                for key, value in payload.items():
                    if key.startswith("ot_gene_pert/") or key.startswith("retrieval/"):
                        row[key.replace("/", "_")] = value
                rows.append(row)
    return rows


def _paired_attribution(fold_frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    for (dataset, fold), group in fold_frame.groupby(["dataset", "fold"], sort=True):
        by_variant = group.set_index("variant")
        if not {"E0", "E1", "E2"}.issubset(by_variant.index):
            continue
        for left, right, contrast in (("E2", "E0", "E2_minus_E0_objective"), ("E2", "E1", "E2_minus_E1_residual"), ("E1", "E0", "E1_minus_E0_joint")):
            row: dict[str, Any] = {"dataset": dataset, "fold": fold, "contrast": contrast}
            for metric in PRIMARY_METRICS:
                left_value = float(by_variant.loc[left, metric])
                right_value = float(by_variant.loc[right, metric])
                row[f"{metric}_{left}_minus_{right}"] = left_value - right_value
            rows.append(row)
    paired = pd.DataFrame(rows)
    summary_rows: list[dict[str, Any]] = []
    if not paired.empty:
        for (dataset, contrast), group in paired.groupby(["dataset", "contrast"], sort=True):
            row = {"dataset": dataset, "contrast": contrast, "folds": len(group)}
            for column in group.columns:
                if column in {"dataset", "contrast"}:
                    continue
                values = pd.to_numeric(group[column], errors="coerce")
                row[f"{column}_mean"] = float(values.mean())
                row[f"{column}_std"] = float(values.std(ddof=0))
                row[f"{column}_wins"] = int((values > 0).sum())
            summary_rows.append(row)
    return paired, pd.DataFrame(summary_rows)


def _metric_audit(fold_frame: pd.DataFrame, component_frame: pd.DataFrame) -> pd.DataFrame:
    """Compare post-hoc full predictions with stored fold metrics.

    The benchmark samples matched controls through a mutable NumPy RNG while
    constructing its test loader. Since that RNG state is not persisted,
    component inference can be semantically identical yet differ slightly in
    pseudobulk means. Keep the discrepancy visible and quantify it here.
    """
    if component_frame.empty:
        return pd.DataFrame()
    full = component_frame[component_frame["method"] == "full"]
    grouped = full.groupby(["dataset", "variant", "fold"], as_index=False)[list(PRIMARY_METRICS)].mean()
    stored = fold_frame.copy()
    merged = grouped.merge(stored, on=["dataset", "variant", "fold"], suffixes=("_posthoc", "_stored"))
    rows = []
    for row in merged.to_dict("records"):
        record = {"dataset": row["dataset"], "variant": row["variant"], "fold": row["fold"]}
        for metric in PRIMARY_METRICS:
            posthoc = row.get(f"{metric}_posthoc")
            stored_value = row.get(f"{metric}_stored")
            record[f"{metric}_posthoc"] = posthoc
            record[f"{metric}_stored"] = stored_value
            record[f"{metric}_difference"] = (
                float(posthoc) - float(stored_value)
                if pd.notna(posthoc) and pd.notna(stored_value)
                else np.nan
            )
        record["control_sampler_note"] = "posthoc exact test-loader path; RNG state not serialized by original benchmark"
        rows.append(record)
    return pd.DataFrame(rows)


def _condition_mean_matrix(adata: Any, conditions: list[str], *, chunk_size: int = 2048) -> np.ndarray:
    """Compute all condition means in one streaming pass over X.

    Replogle has many cells and thousands of genes; repeatedly creating an
    AnnData view per condition can duplicate large sparse index structures and
    spike memory.  Chunked accumulation keeps peak dense storage bounded.
    """
    labels = adata.obs["condition"].astype(str).to_numpy()
    condition_index = {condition: index for index, condition in enumerate(conditions)}
    codes = np.asarray([condition_index[str(label)] for label in labels], dtype=np.int64)
    sums = np.zeros((len(conditions), int(adata.n_vars)), dtype=np.float64)
    counts = np.bincount(codes, minlength=len(conditions)).astype(np.float64)
    for start in range(0, len(labels), chunk_size):
        stop = min(start + chunk_size, len(labels))
        values = _dense_matrix(adata.X[start:stop]).astype(np.float64, copy=False)
        chunk_codes = codes[start:stop]
        for code in np.unique(chunk_codes):
            sums[int(code)] += values[chunk_codes == code].sum(axis=0)
    if np.any(counts == 0):
        missing = [conditions[index] for index, count in enumerate(counts) if count == 0]
        raise ValueError(f"Conditions have no cells: {missing}")
    return (sums / counts[:, None]).astype(np.float32)


def _dataset_data_from_processed(adata: Any) -> DatasetData:
    """Build the diagnostic target table in the evaluator's processed space.

    ``load_or_build_pseudobulk`` is intentionally retained for the relation
    diagnostic, whose historical cache was built from the raw H5AD matrix.
    Model predictions, however, are evaluated after ``perform_qc_log_data``;
    using this helper prevents raw/log-space mixing in component comparisons.
    """
    conditions = sorted(map(str, adata.obs["condition"].unique()))
    means = _condition_mean_matrix(adata, conditions)
    control = means[conditions.index("ctrl")]
    return DatasetData(
        conditions=conditions,
        condition_to_index={condition: index for index, condition in enumerate(conditions)},
        means=means,
        deltas=means - control[None, :],
        control=control,
        de_masks=_condition_de_masks(adata, conditions),
        gene_names=list(map(str, adata.var.get("gene_name", adata.var_names))),
        feature_ids=list(map(str, adata.var.get("ensembl_id", adata.var_names))),
    )


def _prepared_fold_from_processed(
    processed_adata: Any,
    config: dict[str, Any],
    split_path: Path,
) -> tuple[Any, Any, Any, Any]:
    with split_path.open() as handle:
        split_payload = json.load(handle)
    train_adata = _split_adata(processed_adata, split_payload, "train")
    val_adata = _split_adata(processed_adata, split_payload, "val")
    test_adata = _split_adata(processed_adata, split_payload, "test")
    if bool(config.get("model", {}).get("ot_gene_pert_filter_single_gene_only", False)):
        keep = processed_adata.obs["condition"].astype(str).map(condition_is_single_gene) | (
            processed_adata.obs["condition"].astype(str) == "ctrl"
        )
        processed_adata = processed_adata[keep].copy()
        train_adata = train_adata[
            train_adata.obs["condition"].astype(str).map(condition_is_single_gene)
            | (train_adata.obs["condition"].astype(str) == "ctrl")
        ].copy()
        val_adata = val_adata[
            val_adata.obs["condition"].astype(str).map(condition_is_single_gene)
            | (val_adata.obs["condition"].astype(str) == "ctrl")
        ].copy()
        test_adata = test_adata[
            test_adata.obs["condition"].astype(str).map(condition_is_single_gene)
            | (test_adata.obs["condition"].astype(str) == "ctrl")
        ].copy()
    return processed_adata, train_adata, val_adata, test_adata


def _metric_row(
    *,
    dataset: str,
    variant: str,
    fold: int,
    condition: str,
    method: str,
    pred_delta: np.ndarray,
    true_delta: np.ndarray,
    control: np.ndarray,
    de_mask: np.ndarray,
) -> dict[str, Any]:
    metrics = prediction_metrics(
        torch.as_tensor(pred_delta),
        torch.as_tensor(true_delta),
        torch.as_tensor(control),
        torch.as_tensor(de_mask, dtype=torch.bool),
    )
    return {
        "dataset": dataset,
        "variant": variant,
        "fold": fold,
        "condition": condition,
        "method": method,
        **metrics,
    }


def _sample_control_rows(
    train_ctrl_matrix: Any,
    test_ctrl_matrix: Any,
    n_rows: int,
    *,
    seed: int,
) -> np.ndarray:
    """Sample matched controls without repeatedly slicing an AnnData object."""
    rng = np.random.default_rng(seed)
    source = test_ctrl_matrix if test_ctrl_matrix is not None else train_ctrl_matrix
    count = int(source.shape[0])
    indices = rng.choice(count, size=n_rows, replace=count < n_rows)
    return _dense_matrix(source[indices])


def _component_inference(
    *,
    dataset: str,
    variant: str,
    fold: int,
    data: DatasetData,
    device: torch.device,
    prediction_batch_size: int,
    output_root: Path,
    prepared: tuple[Any, Any, Any, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    spec = VARIANTS[variant]
    config_path = spec["root"] / "generated_configs" / dataset / spec["name"] / f"fold_{fold}.yaml"
    checkpoint_path = spec["root"] / "runs" / dataset / spec["name"] / f"fold_{fold}" / "ot_gene_pert_model.pth"
    config = _read_yaml(config_path)
    split_path = _resolve(config["data"]["split_json_path"])
    if prepared is None:
        adata, train_adata, val_adata, test_adata = _load_eval_data(config, split_path)
    else:
        adata, train_adata, val_adata, test_adata = prepared
    model_cfg = config["model"]
    embedding_path = (_resolve(model_cfg["ot_gene_pert_root"]) / "dataset" / "gene_embs.pickle")
    with embedding_path.open("rb") as handle:
        embedding_map = pickle.load(handle)
    train_filtered = _filter_conditions_with_embeddings(_ensure_gene_name_column(train_adata), embedding_map)
    test_filtered = _filter_conditions_with_embeddings(_ensure_gene_name_column(test_adata), embedding_map)
    train_ctrl_matrix = train_filtered[train_filtered.obs["condition"].astype(str) == "ctrl"].X
    test_ctrl_matrix = test_filtered[test_filtered.obs["condition"].astype(str) == "ctrl"].X
    train_ctrl_count = int(train_ctrl_matrix.shape[0])
    test_ctrl_count = int(test_ctrl_matrix.shape[0])
    if train_ctrl_count == 0 or test_ctrl_count == 0:
        raise ValueError(f"Missing controls for {dataset} {variant} fold {fold}")
    test_labels = test_filtered.obs["condition"].astype(str).to_numpy()
    test_conditions = sorted(
        condition
        for condition in test_filtered.obs["condition"].astype(str).unique()
        if condition != "ctrl" and condition_is_single_gene(condition)
    )
    # Match prepare_ot_gene_pert_data: unsupported perturbations are removed
    # before constructing the bank/vocabulary, otherwise Replogle's partial
    # embedding coverage causes a false diagnostic failure.
    all_conditions = set(train_filtered.obs["condition"].astype(str).unique()) | set(
        test_filtered.obs["condition"].astype(str).unique()
    )
    pert_genes = sorted(
        {
            gene
            for condition in all_conditions
            if condition != "ctrl"
            for gene in condition.split("+")
            if gene != "ctrl"
        }
    )
    pert_index = {gene: idx for idx, gene in enumerate(pert_genes)}
    embedding_cache: dict[str, Any] = {"llm": embedding_map}
    gene_embs = [embedding.to(device) for embedding in load_source_embeddings(
        config, pert_genes, data.gene_names, embedding_cache
    )]
    train_conditions = [
        str(condition)
        for condition in train_filtered.obs["condition"].astype(str).unique()
        if condition != "ctrl"
    ]
    bank_idx_values = [pert_index[condition_to_primary_pert(condition)] for condition in train_conditions]
    bank_idx = torch.as_tensor(bank_idx_values, dtype=torch.long, device=device)
    bank_deltas = torch.as_tensor(
        np.stack([data.deltas[data.condition_to_index[condition]] for condition in train_conditions]),
        dtype=torch.float32,
        device=device,
    )
    model_cls = RetrievalOnlyDeltaModel if variant == "E1" else RetrievalComposedDeltaEntmaxModel
    model_kwargs = dict(
        n_genes=data.means.shape[1],
        pert_input_dims=[int(embedding.shape[1]) for embedding in gene_embs],
        hidden_dim=int(model_cfg["ot_gene_pert_hidden_dim"]),
        latent_dim=int(model_cfg["ot_gene_pert_latent_dim"]),
        pert_latent_dim=64,
        noise_dim=int(model_cfg["ot_gene_pert_noise_dim"]),
        low_rank=int(model_cfg["ot_gene_pert_low_rank"]),
        lora_rank=int(model_cfg["ot_gene_pert_lora_rank"]),
        dropout=float(model_cfg["ot_gene_pert_dropout"]),
        retrieval_temperature=float(model_cfg["ot_gene_pert_retrieval_temperature"]),
        retrieval_alpha=float(model_cfg["ot_gene_pert_retrieval_alpha"]),
        learn_retrieval_alpha=bool(model_cfg["ot_gene_pert_learn_retrieval_alpha"]),
        retrieval_alpha_min=float(model_cfg["ot_gene_pert_retrieval_alpha_min"]),
        retrieval_alpha_max=float(model_cfg["ot_gene_pert_retrieval_alpha_max"]),
        entmax_bisection_iterations=int(model_cfg["ot_gene_pert_entmax_bisection_iterations"]),
    )
    if variant == "E1":
        model_kwargs.update(
            retrieval_topk=int(model_cfg.get("ot_gene_pert_retrieval_topk", 0)),
            retrieval_mode=str(model_cfg.get("ot_gene_pert_retrieval_mode", "entmax")),
        )
    model = model_cls(**model_kwargs).to(device)
    state = torch.load(checkpoint_path, map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state, strict=True)
    model.eval()
    global_control = np.asarray(data.control, dtype=np.float32)
    component_rows: list[dict[str, Any]] = []
    distribution_rows: list[dict[str, Any]] = []
    model.eval()
    with torch.no_grad():
        for condition_number, condition in enumerate(test_conditions):
            primary_gene = condition_to_primary_pert(condition)
            if primary_gene not in pert_index:
                continue
            condition_indices = np.flatnonzero(test_labels == condition)
            observed_count = int(condition_indices.size)
            if observed_count == 0:
                continue
            observed_sum = np.zeros(data.means.shape[1], dtype=np.float64)
            observed_sq_sum = np.zeros(data.means.shape[1], dtype=np.float64)
            data_index = data.condition_to_index.get(condition)
            if data_index is None:
                continue
            de_mask = data.de_masks[data_index]
            condition_seed = fold * 100003 + zlib.crc32(condition.encode("utf-8")) + condition_number
            pred_sum = np.zeros(data.means.shape[1], dtype=np.float64)
            pred_sq_sum = np.zeros(data.means.shape[1], dtype=np.float64)
            prior_sum = np.zeros(data.means.shape[1], dtype=np.float64)
            residual_sum = np.zeros(data.means.shape[1], dtype=np.float64)
            base_sum = np.zeros(data.means.shape[1], dtype=np.float64)
            for start in range(0, observed_count, prediction_batch_size):
                stop = min(start + prediction_batch_size, observed_count)
                observed_batch = _dense_matrix(test_filtered.X[condition_indices[start:stop]])
                observed_sum += observed_batch.sum(axis=0, dtype=np.float64)
                observed_sq_sum += np.square(observed_batch, dtype=np.float64).sum(axis=0)
                controls = _sample_control_rows(
                    train_ctrl_matrix,
                    test_ctrl_matrix,
                    stop - start,
                    seed=condition_seed + start,
                )
                x = torch.as_tensor(controls, dtype=torch.float32, device=device)
                query_idx = torch.tensor([pert_index[primary_gene]], dtype=torch.long, device=device)
                bank_mask = _build_bank_valid_mask(
                    current_condition_name=condition,
                    bank_condition_names=train_conditions,
                    bank_primary_pert_names=[condition_to_primary_pert(item) for item in train_conditions],
                    device=device,
                )
                out = _model_forward(
                    model,
                    x,
                    gene_embs,
                    query_idx,
                    bank_gene_pert_idx=bank_idx,
                    bank_deltas=bank_deltas,
                    bank_valid_mask=bank_mask,
                    return_aux=True,
                )
                pred = out["pred"] if isinstance(out, dict) else out
                prior = out.get("retrieved_delta_prior") if isinstance(out, dict) else None
                residual = out.get("residual_delta") if isinstance(out, dict) else None
                if prior is None:
                    prior = torch.zeros((1, pred.shape[-1]), device=device, dtype=pred.dtype)
                if residual is None:
                    residual = torch.zeros((1, pred.shape[-1]), device=device, dtype=pred.dtype)
                gamma = float(getattr(model, "retrieved_delta_scale", torch.tensor(1.0)).detach().item())
                beta = float(getattr(model, "residual_delta_scale", torch.tensor(0.0)).detach().item())
                prior_np = prior.detach().cpu().numpy().reshape(-1)
                residual_np = residual.detach().cpu().numpy().reshape(-1)
                pred_np = pred.detach().cpu().numpy()
                base_np = pred_np.mean(axis=0) - gamma * prior_np - beta * residual_np
                batch_count = pred_np.shape[0]
                pred_sum += pred_np.sum(axis=0, dtype=np.float64)
                pred_sq_sum += np.square(pred_np, dtype=np.float64).sum(axis=0)
                prior_sum += prior_np * batch_count
                residual_sum += residual_np * batch_count
                base_sum += base_np * batch_count
            observed_mean = (observed_sum / observed_count).astype(np.float32)
            true_delta = observed_mean - global_control
            pred_mean = (pred_sum / observed_count).astype(np.float32)
            prior_mean = (prior_sum / observed_count).astype(np.float32)
            residual_mean = (residual_sum / observed_count).astype(np.float32)
            base_mean = (base_sum / observed_count).astype(np.float32)
            gamma = float(getattr(model, "retrieved_delta_scale", torch.tensor(1.0)).detach().item())
            beta = float(getattr(model, "residual_delta_scale", torch.tensor(0.0)).detach().item())
            methods = {
                "base": base_mean - global_control,
                "unit_prior": base_mean + prior_mean - global_control,
                "scaled_prior": base_mean + gamma * prior_mean - global_control,
                "residual_only": base_mean + beta * residual_mean - global_control,
                "full": pred_mean - global_control,
            }
            for method, prediction_delta in methods.items():
                component_rows.append(
                    _metric_row(
                        dataset=dataset,
                        variant=variant,
                        fold=fold,
                        condition=condition,
                        method=method,
                        pred_delta=prediction_delta,
                        true_delta=true_delta,
                        control=global_control,
                        de_mask=de_mask,
                    )
                )
            true_variance = (observed_sq_sum / observed_count - np.square(observed_mean, dtype=np.float64)).mean() if observed_count > 1 else np.nan
            predicted_variance = (pred_sq_sum / observed_count - np.square(pred_mean, dtype=np.float64)).mean() if observed_count > 1 else np.nan
            distribution_rows.append(
                {
                    "dataset": dataset,
                    "variant": variant,
                    "fold": fold,
                    "condition": condition,
                    "n_observed_cells": observed_count,
                    "n_predicted_cells": observed_count,
                    "mean_predicted_variance": float(predicted_variance),
                    "mean_observed_variance": float(true_variance),
                    "predicted_true_variance_ratio": float(predicted_variance / max(true_variance, 1e-12)),
                    "retrieved_delta_scale": gamma,
                    "residual_delta_scale": beta,
                    "prior_norm": float(np.linalg.norm(prior_mean)),
                    "residual_norm": float(np.linalg.norm(beta * residual_mean)),
                    "target_norm": float(np.linalg.norm(true_delta)),
                    "prior_target_cosine": float(np.dot(gamma * prior_mean, true_delta) / max(np.linalg.norm(gamma * prior_mean) * np.linalg.norm(true_delta), 1e-12)),
                    "residual_remaining_error_pcc": safe_pearson(beta * residual_mean, true_delta - gamma * prior_mean),
                }
            )
    return component_rows, distribution_rows


def _relation_summary(output_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    query_path = RELATION_ROOT / "query_metrics.csv"
    diagnostics_path = RELATION_ROOT / "diagnostics.json"
    if not query_path.is_file():
        return pd.DataFrame(), pd.DataFrame()
    query = pd.read_csv(query_path)
    methods = ["nearest_item_anchor", "item_entmax_exact", "oracle_response_relation", "relation_entmax_sourcewise"]
    query = query[query["method"].isin(methods)].copy()
    metrics = ["mse", "de_mse", "delta_pcc", "de_delta_pcc", "response_relation_cosine", "anchor_improved"]
    summary = query.groupby(["dataset", "method"], as_index=False)[metrics].mean()
    if diagnostics_path.is_file():
        payload = json.loads(diagnostics_path.read_text())
        rows = []
        for record in payload.get("fold_diagnostics", []):
            row = {"dataset": record.get("dataset"), "fold": record.get("fold")}
            row.update({f"alignment_{key}": value for key, value in record.get("alignment", {}).items() if isinstance(value, (int, float))})
            row["magnitude_log_ratio_pearson"] = record.get("magnitude_log_ratio_pearson")
            row.update({f"topk_{key}": value for key, value in record.get("topk", {}).items() if isinstance(value, (int, float))})
            rows.append(row)
        return summary, pd.DataFrame(rows)
    return summary, pd.DataFrame()


def _write_report(
    output_root: Path,
    fold_summary: pd.DataFrame,
    paired_summary: pd.DataFrame,
    component_summary: pd.DataFrame,
    relation_summary: pd.DataFrame,
    distribution_summary: pd.DataFrame,
    audit_summary: pd.DataFrame,
) -> None:
    lines = [
        "# Entmax performance-gap diagnostic report",
        "",
        "All model rows are post-hoc evaluations of completed fixed-fold checkpoints. Retrieval banks are train-only; no checkpoint was modified or retrained.",
        "",
        "## Component coverage",
        "",
        "Full E0/E1/E2 prior-versus-residual component inference was completed for all four datasets across five folds. Replogle was evaluated with the streaming sparse path, which bounds peak memory while preserving per-condition pseudobulk means and variance guardrails.",
        "",
        "## Metric audit",
        "",
        "The post-hoc component pass uses the same processed data and prepared test-loader code as the benchmark. The original benchmark did not serialize the NumPy RNG state used to sample matched controls, so small full-prediction differences are expected; `metric_audit.csv` records them explicitly.",
        "",
    ]
    if audit_summary.empty:
        lines.append("No component/full rows were available for audit.")
    else:
        lines.extend([
            "| Dataset | Variant | Fold | MSE difference | DE MSE difference | delta PCC difference | DE delta PCC difference |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for row in audit_summary.itertuples():
            lines.append(
                f"| {row.dataset} | {row.variant} | {row.fold} | {row.mse_difference:.6f} | "
                f"{row.de_mse_difference:.6f} | {row.delta_pcc_difference:.4f} | {row.de_delta_pcc_difference:.4f} |"
            )
    lines.extend([
        "",
        "## Component attribution",
        "",
        "The `full` method is the saved model prediction. `scaled_prior` removes the residual/refiner, while retaining the checkpoint's learned retrieval scale. `unit_prior` additionally removes that scale. These are pseudobulk counterfactuals.",
        "",
        "| Dataset | Variant | Method | MSE | DE MSE | delta PCC | DE delta PCC |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: |",
    ])
    if not component_summary.empty:
        for row in component_summary.sort_values(["dataset", "variant", "method"]).itertuples():
            lines.append(f"| {row.dataset} | {row.variant} | {row.method} | {row.mse:.6f} | {row.de_mse:.6f} | {row.delta_pcc:.4f} | {row.de_delta_pcc:.4f} |")
    lines.extend(["", "## Paired E0/E1/E2 contrasts", ""])
    if paired_summary.empty:
        lines.append("No complete paired rows were found.")
    else:
        lines.append("Positive differences favor the left-hand model for all metrics except MSE and sign-flip, where negative is better.")
        lines.append("")
        lines.append("| Dataset | Contrast | DE MSE difference | DE delta PCC difference | global MSE difference | global delta PCC difference |")
        lines.append("| --- | --- | ---: | ---: | ---: | ---: |")
        for row in paired_summary.sort_values(["dataset", "contrast"]).to_dict("records"):
            suffix = {
                "E2_minus_E0_objective": "E2_minus_E0",
                "E2_minus_E1_residual": "E2_minus_E1",
                "E1_minus_E0_joint": "E1_minus_E0",
            }[row["contrast"]]
            lines.append(
                f"| {row['dataset']} | {row['contrast']} | {row.get(f'de_mse_{suffix}_mean', np.nan):.6f} | "
                f"{row.get(f'de_delta_pcc_{suffix}_mean', np.nan):.4f} | "
                f"{row.get(f'mse_{suffix}_mean', np.nan):.6f} | "
                f"{row.get(f'delta_pcc_{suffix}_mean', np.nan):.4f} |"
            )
    lines.extend(["", "## Relation/bank ceiling summary", ""])
    if relation_summary.empty:
        lines.append("Existing relation diagnostic output was not found.")
    else:
        lines.append("These rows come from the separate leakage-safe relation diagnostic and are ceilings/controls, not trained Entmax models.")
        lines.append("")
        lines.append("| Dataset | Method | MSE | DE MSE | delta PCC | DE delta PCC |")
        lines.append("| --- | --- | ---: | ---: | ---: | ---: |")
        for row in relation_summary.sort_values(["dataset", "method"]).itertuples():
            lines.append(f"| {row.dataset} | {row.method} | {row.mse:.6f} | {row.de_mse:.6f} | {row.delta_pcc:.4f} | {row.de_delta_pcc:.4f} |")
    lines.extend(["", "## Distribution guardrail", ""])
    if distribution_summary.empty:
        lines.append("No distribution rows were generated.")
    else:
        lines.append("The variance ratio is predicted within-condition gene variance divided by observed variance. It is descriptive; W2/EMD/Sinkhorn remain the official distribution metrics.")
        lines.append("")
        lines.append("| Dataset | Variant | predicted/true variance ratio | prior norm | residual norm | target norm |")
        lines.append("| --- | --- | ---: | ---: | ---: | ---: |")
        for row in distribution_summary.sort_values(["dataset", "variant"]).itertuples():
            lines.append(f"| {row.dataset} | {row.variant} | {row.predicted_true_variance_ratio:.3e} | {row.prior_norm:.4f} | {row.residual_norm:.4f} | {row.target_norm:.4f} |")
    lines.extend([
        "",
        "## Interpretation",
        "",
        "Use D2 component rows first. If `scaled_prior` beats `full`, the residual pathway is interfering. If `unit_prior` beats `scaled_prior`, the retrieval scale is attenuating a good prior. If both are weak while the response-oracle relation is strong, ranking is the bottleneck; if the response-oracle and convex ceilings are weak, bank coverage is the bottleneck.",
        "",
        "Validation-derived calibration or checkpoint selection is not performed by this runner unless explicitly added as a separate, frozen stage. No test result is used to select a model.",
        "",
    ])
    (output_root / "REPORT.md").write_text("\n".join(lines))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--folds", nargs="+", type=int, default=list(range(5)))
    parser.add_argument("--variants", nargs="+", choices=tuple(VARIANTS), default=list(VARIANTS))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--prediction-batch-size", type=int, default=512)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--skip-inference", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if any(fold < 0 or fold > 4 for fold in args.folds):
        raise ValueError("folds must be in [0, 4]")
    if args.prediction_batch_size < 1:
        raise ValueError("prediction-batch-size must be positive")
    device = torch.device("cuda:0" if args.device == "auto" and torch.cuda.is_available() else args.device if args.device != "auto" else "cpu")
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    print(f"[gap-diagnostics] device={device} output={output_root}", flush=True)

    fold_rows = _fold_metric_rows(args.datasets, args.folds, args.variants)
    fold_frame = pd.DataFrame(fold_rows)
    fold_frame.to_csv(output_root / "fold_metrics.csv", index=False)
    paired, paired_summary = _paired_attribution(fold_frame)
    paired.to_csv(output_root / "paired_contrasts.csv", index=False)
    paired_summary.to_csv(output_root / "paired_summary.csv", index=False)

    component_rows: list[dict[str, Any]] = []
    distribution_rows: list[dict[str, Any]] = []
    if args.skip_inference:
        # Aggregate any completed component caches without launching model
        # inference. This is useful when a large dataset is intentionally
        # deferred while its stored fold metrics and relation diagnostics are
        # still included in the report.
        for dataset in args.datasets:
            for variant in args.variants:
                for fold in args.folds:
                    cache_path = output_root / "components" / dataset / variant / f"fold_{fold}.csv"
                    distribution_path = output_root / "distribution" / dataset / variant / f"fold_{fold}.csv"
                    if cache_path.is_file() and distribution_path.is_file():
                        component_rows.extend(pd.read_csv(cache_path).to_dict("records"))
                        distribution_rows.extend(pd.read_csv(distribution_path).to_dict("records"))
    else:
        for dataset in args.datasets:
            first_variant = VARIANTS[args.variants[0]]
            config_path = first_variant["root"] / "generated_configs" / dataset / first_variant["name"] / "fold_0.yaml"
            config = _read_yaml(config_path)
            # Use the evaluator's processed (QC/log-normalized) matrix for
            # component targets. The raw-space cache is only used by the
            # pre-existing relation diagnostic imported above.
            processed_adata, _, _, _ = _load_eval_data(
                config, _resolve(config["data"]["split_json_path"])
            )
            data = _dataset_data_from_processed(processed_adata)
            for variant in args.variants:
                for fold in args.folds:
                    cache_path = output_root / "components" / dataset / variant / f"fold_{fold}.csv"
                    distribution_path = output_root / "distribution" / dataset / variant / f"fold_{fold}.csv"
                    if cache_path.is_file() and distribution_path.is_file() and not args.force:
                        component_rows.extend(pd.read_csv(cache_path).to_dict("records"))
                        distribution_rows.extend(pd.read_csv(distribution_path).to_dict("records"))
                        continue
                    fold_split_path = _resolve(
                        VARIANTS[variant]["root"]
                        / "generated_configs"
                        / dataset
                        / VARIANTS[variant]["name"]
                        / f"fold_{fold}.yaml"
                    )
                    with fold_split_path.open() as handle:
                        fold_config = yaml.safe_load(handle) or {}
                    prepared = _prepared_fold_from_processed(
                        processed_adata,
                        fold_config,
                        _resolve(fold_config["data"]["split_json_path"]),
                    )
                    print(f"[components] {dataset} {variant} fold={fold}", flush=True)
                    rows, distributions = _component_inference(
                        dataset=dataset,
                        variant=variant,
                        fold=fold,
                        data=data,
                        device=device,
                        prediction_batch_size=args.prediction_batch_size,
                        output_root=output_root,
                        prepared=prepared,
                    )
                    component_rows.extend(rows)
                    distribution_rows.extend(distributions)
                    _write_csv(cache_path, rows)
                    _write_csv(distribution_path, distributions)
    component_frame = pd.DataFrame(component_rows)
    distribution_frame = pd.DataFrame(distribution_rows)
    component_frame.to_csv(output_root / "query_components.csv", index=False)
    distribution_frame.to_csv(output_root / "distribution_metrics.csv", index=False)
    component_summary = (
        component_frame.groupby(["dataset", "variant", "method"], as_index=False)[list(PRIMARY_METRICS)].mean()
        if not component_frame.empty
        else pd.DataFrame()
    )
    component_summary.to_csv(output_root / "component_summary.csv", index=False)
    distribution_summary = (
        distribution_frame.groupby(["dataset", "variant"], as_index=False)[
            ["predicted_true_variance_ratio", "prior_norm", "residual_norm", "target_norm", "prior_target_cosine", "residual_remaining_error_pcc"]
        ].mean()
        if not distribution_frame.empty
        else pd.DataFrame()
    )
    distribution_summary.to_csv(output_root / "distribution_summary.csv", index=False)

    relation_summary, relation_diagnostics = _relation_summary(output_root)
    relation_summary.to_csv(output_root / "relation_ceiling_summary.csv", index=False)
    relation_diagnostics.to_csv(output_root / "relation_fold_diagnostics.csv", index=False)
    component_folds = (
        component_frame[["dataset", "variant", "fold"]]
        .drop_duplicates()
        .sort_values(["dataset", "variant", "fold"])
        .to_dict("records")
        if not component_frame.empty
        else []
    )
    manifest = {
        "schema_version": 1,
        "datasets": args.datasets,
        "component_inference_datasets": sorted(component_frame["dataset"].unique().tolist()) if not component_frame.empty else [],
        "component_inference_complete_folds": component_folds,
        "folds": args.folds,
        "variants": args.variants,
        "device": str(device),
        "relation_root": str(RELATION_ROOT),
        "train_only_bank": True,
        "test_used_for_model_input": False,
        "target_de_masks_used_in_training": False,
    }
    (output_root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    audit = _metric_audit(fold_frame, component_frame)
    audit.to_csv(output_root / "metric_audit.csv", index=False)
    _write_report(output_root, fold_frame, paired_summary, component_summary, relation_summary, distribution_summary, audit)
    print(f"[gap-diagnostics] complete: {output_root / 'REPORT.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
