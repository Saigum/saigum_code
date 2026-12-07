#!/usr/bin/env python3
"""Leakage-safe diagnostics for analogy/relation retrieval.

The script reuses completed E0 checkpoints.  It never trains on, or adds to a
bank, validation/test responses.  Observed held-out responses and DE labels are
used only after prediction for diagnostic scoring.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import pickle
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn.functional as F
import yaml
from scipy.stats import pearsonr, spearmanr


os.environ.setdefault("MPLCONFIGDIR", "/tmp/distributedscnot-relation-matplotlib")
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/distributedscnot-relation-numba")

# Scanpy requests caches inside its read-only installation.  Match the main
# benchmark's non-caching workaround before models.py imports scanpy.
import numba

_ORIGINAL_NUMBA_NJIT = numba.njit


def _non_caching_njit(*args: Any, **kwargs: Any):
    kwargs["cache"] = False
    return _ORIGINAL_NUMBA_NJIT(*args, **kwargs)


numba.njit = _non_caching_njit


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models import RetrievalComposedDeltaEntmaxModel


DATASETS = (
    "adamson",
    "norman",
    "replogle_k562_essential",
    "replogle_rpe1_essential",
)
E0_ROOT = (
    REPO_ROOT
    / "benchmark_runs"
    / "entmax_retrieval_five_datasets"
    / "entmax_retrieval_only_pretrain_v1"
)
SPLIT_ROOT = REPO_ROOT / "benchmark_runs" / "retrieval_otgenepert_task_benchmark" / "splits"
DEFAULT_OUTPUT = REPO_ROOT / "benchmark_runs" / "relation_retrieval_diagnostics" / "e0_learned_keys_v1"


@dataclass
class DatasetData:
    conditions: list[str]
    condition_to_index: dict[str, int]
    means: np.ndarray
    deltas: np.ndarray
    control: np.ndarray
    de_masks: np.ndarray
    gene_names: list[str]
    feature_ids: list[str]


@dataclass
class FoldGeometry:
    pooled_keys: torch.Tensor
    source_keys: list[torch.Tensor]
    source_weights: torch.Tensor
    alpha: float
    temperature: float


def condition_gene(condition: str) -> str:
    genes = [part for part in str(condition).split("+") if part.lower() != "ctrl"]
    if len(genes) != 1:
        raise ValueError(f"Relation diagnostics require single-gene conditions, got {condition!r}")
    return genes[0]


def safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if x.size < 2 or x.shape != y.shape:
        return float("nan")
    x = x - x.mean()
    y = y - y.mean()
    denom = np.linalg.norm(x) * np.linalg.norm(y)
    if not np.isfinite(denom) or denom <= 1e-12:
        return 0.0
    return float(np.dot(x, y) / denom)


def cosine(x: torch.Tensor, y: torch.Tensor) -> float:
    denom = x.norm() * y.norm()
    if not bool(torch.isfinite(denom).item()) or float(denom.item()) <= 1e-12:
        return 0.0
    return float(torch.dot(x, y).div(denom).item())


def entmax15(logits: torch.Tensor) -> torch.Tensor:
    """Exact alpha=1.5 Entmax for a one-dimensional finite logit vector."""
    if logits.ndim != 1 or logits.numel() == 0:
        raise ValueError("entmax15 expects a non-empty one-dimensional tensor")
    x = logits / 2.0
    xs, _ = torch.sort(x, descending=True)
    rho = torch.arange(1, xs.numel() + 1, device=x.device, dtype=x.dtype)
    mean = xs.cumsum(0) / rho
    mean_sq = xs.square().cumsum(0) / rho
    ss = rho * (mean_sq - mean.square())
    delta = (1.0 - ss) / rho
    taus = mean - torch.sqrt(torch.clamp(delta, min=0.0))
    support = taus <= xs
    support_size = int(support.sum().item())
    tau = taus[max(support_size - 1, 0)]
    probabilities = torch.clamp(x - tau, min=0.0).square()
    return probabilities / probabilities.sum().clamp_min(torch.finfo(probabilities.dtype).tiny)


def sparse_entmax15(
    logits: torch.Tensor,
    *,
    initial_candidates: int = 4096,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return exact sparse Entmax-1.5 indices/weights without sorting all logits."""
    if logits.ndim != 1:
        raise ValueError("logits must be one-dimensional")
    finite = torch.isfinite(logits)
    finite_count = int(finite.sum().item())
    if finite_count == 0:
        return (
            torch.empty(0, dtype=torch.long, device=logits.device),
            torch.empty(0, dtype=logits.dtype, device=logits.device),
        )
    finite_indices = torch.nonzero(finite, as_tuple=False).flatten()
    finite_logits = logits[finite]
    candidate_count = min(max(int(initial_candidates), 1), finite_count)
    while True:
        values, local_indices = torch.topk(finite_logits, k=candidate_count, sorted=True)
        weights = entmax15(values)
        if candidate_count == finite_count or float(weights[-1].item()) == 0.0:
            support = weights > 0
            return finite_indices[local_indices[support]], weights[support]
        candidate_count = min(candidate_count * 2, finite_count)


def pairwise_difference_denominators(vectors: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    gram = vectors @ vectors.T
    norms = vectors.square().sum(dim=1)
    squared = norms[:, None] + norms[None, :] - (2.0 * gram)
    denom = torch.sqrt(torch.clamp(squared, min=0.0))
    denom.fill_diagonal_(float("inf"))
    return gram, denom


def relation_score_matrix(
    query_relation: torch.Tensor,
    bank_vectors: torch.Tensor,
    relation_denominators: torch.Tensor,
) -> torch.Tensor:
    query_norm = query_relation.norm().clamp_min(1e-12)
    projections = bank_vectors @ (query_relation / query_norm)
    numerator = projections[None, :] - projections[:, None]
    valid = torch.isfinite(relation_denominators) & (relation_denominators > 1e-12)
    scores = torch.full_like(relation_denominators, float("-inf"))
    scores[valid] = numerator[valid] / relation_denominators[valid]
    scores.fill_diagonal_(float("-inf"))
    return scores


def relation_from_sparse_weights(
    flat_indices: torch.Tensor,
    weights: torch.Tensor,
    bank_deltas: torch.Tensor,
) -> torch.Tensor:
    n = bank_deltas.shape[0]
    origins = torch.div(flat_indices, n, rounding_mode="floor")
    destinations = flat_indices.remainder(n)
    # Sum beta_ij (d_j - d_i) as per-item destination minus origin mass.
    # This is exact and avoids materializing support_size x n_genes relation
    # responses, which can exceed GPU memory for a dense relation support.
    coefficients = torch.zeros(n, dtype=weights.dtype, device=weights.device)
    coefficients.scatter_add_(0, destinations, weights)
    coefficients.scatter_add_(0, origins, -weights)
    return coefficients @ bank_deltas


def top_relation_indices(scores: torch.Tensor, k: int) -> torch.Tensor:
    finite_count = scores.numel() - scores.shape[0]
    return torch.topk(scores.flatten(), k=min(int(k), finite_count), sorted=True).indices


def response_relation_score_matrix(
    target_relation: torch.Tensor,
    bank_deltas: torch.Tensor,
    response_denominators: torch.Tensor,
) -> torch.Tensor:
    target_norm = target_relation.norm().clamp_min(1e-12)
    projections = bank_deltas @ (target_relation / target_norm)
    numerator = projections[None, :] - projections[:, None]
    valid = torch.isfinite(response_denominators) & (response_denominators > 1e-12)
    scores = torch.full_like(response_denominators, float("-inf"))
    scores[valid] = numerator[valid] / response_denominators[valid]
    scores.fill_diagonal_(float("-inf"))
    return scores


def prediction_metrics(
    pred_delta: torch.Tensor,
    true_delta: torch.Tensor,
    control: torch.Tensor,
    de_mask: torch.Tensor,
) -> dict[str, float]:
    pred = control + pred_delta
    truth = control + true_delta
    mse = float(F.mse_loss(pred, truth).item())
    pcc = safe_pearson(pred.detach().cpu().numpy(), truth.detach().cpu().numpy())
    delta_pcc = safe_pearson(pred_delta.detach().cpu().numpy(), true_delta.detach().cpu().numpy())
    signflip = float((torch.sign(pred_delta) != torch.sign(true_delta)).float().mean().item())
    result = {
        "mse": mse,
        "pcc": pcc,
        "delta_pcc": delta_pcc,
        "signflip_percentage": signflip,
        "de_mse": float("nan"),
        "de_pcc": float("nan"),
        "de_delta_pcc": float("nan"),
        "de_signflip_percentage": float("nan"),
    }
    if bool(de_mask.any().item()):
        result.update(
            {
                "de_mse": float(F.mse_loss(pred[de_mask], truth[de_mask]).item()),
                "de_pcc": safe_pearson(
                    pred[de_mask].detach().cpu().numpy(), truth[de_mask].detach().cpu().numpy()
                ),
                "de_delta_pcc": safe_pearson(
                    pred_delta[de_mask].detach().cpu().numpy(),
                    true_delta[de_mask].detach().cpu().numpy(),
                ),
                "de_signflip_percentage": float(
                    (torch.sign(pred_delta[de_mask]) != torch.sign(true_delta[de_mask]))
                    .float()
                    .mean()
                    .item()
                ),
            }
        )
    return result


def _condition_de_masks(adata: ad.AnnData, conditions: list[str]) -> np.ndarray:
    masks = np.zeros((len(conditions), adata.n_vars), dtype=bool)
    if "rank_genes_groups_cov_all" not in adata.uns:
        return masks
    feature_ids = (
        adata.var["ensembl_id"].astype(str).to_numpy()
        if "ensembl_id" in adata.var
        else adata.var_names.astype(str).to_numpy()
    )
    feature_to_index = {gene: idx for idx, gene in enumerate(feature_ids)}
    mapping = {
        str(row.condition): str(row.condition_name)
        for row in adata.obs[["condition", "condition_name"]].drop_duplicates().itertuples()
    }
    ranked = adata.uns["rank_genes_groups_cov_all"]
    for row, condition in enumerate(conditions):
        if condition == "ctrl":
            continue
        condition_name = mapping.get(condition)
        if condition_name not in ranked:
            continue
        for gene in list(ranked[condition_name])[:20]:
            idx = feature_to_index.get(str(gene))
            if idx is not None:
                masks[row, idx] = True
    return masks


def load_or_build_pseudobulk(h5ad_path: Path, cache_path: Path, *, force: bool = False) -> DatasetData:
    if cache_path.exists() and not force:
        cached = np.load(cache_path, allow_pickle=False)
        if "schema_version" in cached and int(cached["schema_version"]) == 2:
            conditions = cached["conditions"].astype(str).tolist()
            means = cached["means"].astype(np.float32, copy=False)
            control = means[conditions.index("ctrl")]
            return DatasetData(
                conditions=conditions,
                condition_to_index={condition: idx for idx, condition in enumerate(conditions)},
                means=means,
                deltas=means - control[None, :],
                control=control,
                de_masks=cached["de_masks"].astype(bool, copy=False),
                gene_names=cached["gene_names"].astype(str).tolist(),
                feature_ids=cached["feature_ids"].astype(str).tolist(),
            )

    print(f"[pseudobulk] reading {h5ad_path}", flush=True)
    adata = ad.read_h5ad(h5ad_path, backed="r")
    condition_values = adata.obs["condition"].astype(str).to_numpy()
    expression = adata.X[:]
    if not sp.issparse(expression):
        expression = sp.csr_matrix(expression)
    else:
        expression = expression.tocsr()

    # Match perform_qc_log_data: genes detected in >=3 cells, then cells with
    # >=200 detected genes.  The model checkpoints and interaction sources use
    # this post-QC feature space.
    gene_keep = np.asarray(expression.getnnz(axis=0)).reshape(-1) >= 3
    expression = expression[:, gene_keep]
    cell_keep = np.asarray(expression.getnnz(axis=1)).reshape(-1) >= 200
    expression = expression[cell_keep]
    condition_values = condition_values[cell_keep]
    conditions = sorted(set(condition_values.tolist()))
    condition_to_index = {condition: idx for idx, condition in enumerate(conditions)}
    codes = np.fromiter((condition_to_index[value] for value in condition_values), dtype=np.int64)
    assignment = sp.csr_matrix(
        (np.ones(len(codes), dtype=np.float32), (codes, np.arange(len(codes)))),
        shape=(len(conditions), len(codes)),
    )
    counts = np.bincount(codes, minlength=len(conditions)).astype(np.float32)
    means = np.asarray((assignment @ expression).toarray(), dtype=np.float32)
    means /= counts[:, None]
    de_masks = _condition_de_masks(adata, conditions)[:, gene_keep]
    gene_names = (
        adata.var["gene_name"].astype(str).to_numpy()[gene_keep]
        if "gene_name" in adata.var
        else adata.var_names.astype(str).to_numpy()[gene_keep]
    )
    feature_ids = (
        adata.var["ensembl_id"].astype(str).to_numpy()[gene_keep]
        if "ensembl_id" in adata.var
        else adata.var_names.astype(str).to_numpy()[gene_keep]
    )
    if getattr(adata, "file", None) is not None:
        adata.file.close()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_path,
        schema_version=np.asarray(2, dtype=np.int64),
        conditions=np.asarray(conditions),
        means=means,
        de_masks=de_masks,
        gene_names=np.asarray(gene_names, dtype=str),
        feature_ids=np.asarray(feature_ids, dtype=str),
    )
    control = means[condition_to_index["ctrl"]]
    return DatasetData(
        conditions=conditions,
        condition_to_index=condition_to_index,
        means=means,
        deltas=means - control[None, :],
        control=control,
        de_masks=de_masks,
        gene_names=gene_names.astype(str).tolist(),
        feature_ids=feature_ids.astype(str).tolist(),
    )


def _interaction_tensor(
    path: Path,
    *,
    perturbation_genes: list[str],
    output_genes: list[str],
    source_column: str,
    target_column: str,
    value_column: str,
) -> torch.Tensor:
    frame = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    pert_to_index = {gene: idx for idx, gene in enumerate(perturbation_genes)}
    gene_to_index = {gene: idx for idx, gene in enumerate(output_genes)}
    frame = frame[[source_column, target_column, value_column]].copy()
    source = frame[source_column].astype(str).map(pert_to_index)
    target = frame[target_column].astype(str).map(gene_to_index)
    keep = source.notna() & target.notna()
    # prepare_ot_gene_pert_data sizes interaction tensors from the de-duplicated
    # gene-name mapping rather than n_vars (K562 has one duplicate gene name).
    output = np.zeros((len(perturbation_genes), len(gene_to_index)), dtype=np.float32)
    output[
        source[keep].to_numpy(dtype=np.int64),
        target[keep].to_numpy(dtype=np.int64),
    ] = frame.loc[keep, value_column].to_numpy(dtype=np.float32)
    return torch.from_numpy(output)


def load_source_embeddings(
    config: dict[str, Any],
    perturbation_genes: list[str],
    output_genes: list[str],
    caches: dict[str, Any],
) -> list[torch.Tensor]:
    model_config = config["model"]
    ot_root = (REPO_ROOT / model_config["ot_gene_pert_root"]).resolve()
    if "llm" not in caches:
        with (ot_root / "dataset" / "gene_embs.pickle").open("rb") as handle:
            caches["llm"] = pickle.load(handle)
    llm = caches["llm"]
    missing = [gene for gene in perturbation_genes if gene not in llm]
    if missing:
        raise KeyError(f"Missing LLM embeddings for {len(missing)} perturbations: {missing[:5]}")
    sources = [
        torch.from_numpy(np.stack([np.asarray(llm[gene], dtype=np.float32) for gene in perturbation_genes]))
    ]

    if model_config.get("ot_gene_pert_use_hig2vec", False):
        path = Path(model_config["ot_gene_pert_hig2vec_path"]).resolve()
        cache_key = f"hig2vec:{path}"
        if cache_key not in caches:
            raw = torch.load(path, map_location="cpu")
            caches[cache_key] = {
                str(gene): np.asarray(raw["embeddings"][idx], dtype=np.float32)
                for idx, gene in enumerate(raw["objects"])
            }
        mapping = caches[cache_key]
        dim = len(next(iter(mapping.values())))
        values = np.zeros((len(perturbation_genes), dim), dtype=np.float32)
        for idx, gene in enumerate(perturbation_genes):
            if gene in mapping:
                values[idx] = mapping[gene]
        sources.append(torch.from_numpy(values))

    dataset_name = model_config["ot_gene_pert_dataset_name"]
    if model_config.get("ot_gene_pert_use_go", False):
        sources.append(
            _interaction_tensor(
                ot_root / "dataset" / f"go_{dataset_name}.csv",
                perturbation_genes=perturbation_genes,
                output_genes=output_genes,
                source_column="source",
                target_column="target",
                value_column="importance",
            )
        )
    if model_config.get("ot_gene_pert_use_string", False):
        string_tensor = _interaction_tensor(
            ot_root / "dataset" / "string_db.parquet",
            perturbation_genes=perturbation_genes,
            output_genes=output_genes,
            source_column="regulator",
            target_column="target",
            value_column="weight",
        )
        max_abs = string_tensor.abs().max()
        if float(max_abs.item()) > 0:
            string_tensor = string_tensor / max_abs
        sources.append(string_tensor)
    return sources


def build_fold_geometry(
    config: dict[str, Any],
    checkpoint_path: Path,
    source_embeddings: list[torch.Tensor],
    control: torch.Tensor,
    device: torch.device,
) -> FoldGeometry:
    cfg = config["model"]
    model = RetrievalComposedDeltaEntmaxModel(
        n_genes=control.numel(),
        pert_input_dims=[source.shape[1] for source in source_embeddings],
        hidden_dim=int(cfg["ot_gene_pert_hidden_dim"]),
        latent_dim=int(cfg["ot_gene_pert_latent_dim"]),
        pert_latent_dim=64,
        noise_dim=int(cfg["ot_gene_pert_noise_dim"]),
        low_rank=int(cfg["ot_gene_pert_low_rank"]),
        lora_rank=int(cfg["ot_gene_pert_lora_rank"]),
        dropout=float(cfg["ot_gene_pert_dropout"]),
        retrieval_temperature=float(cfg["ot_gene_pert_retrieval_temperature"]),
        retrieval_alpha=float(cfg["ot_gene_pert_retrieval_alpha"]),
        learn_retrieval_alpha=bool(cfg["ot_gene_pert_learn_retrieval_alpha"]),
        retrieval_alpha_min=float(cfg["ot_gene_pert_retrieval_alpha_min"]),
        retrieval_alpha_max=float(cfg["ot_gene_pert_retrieval_alpha_max"]),
        entmax_bisection_iterations=int(cfg["ot_gene_pert_entmax_bisection_iterations"]),
    ).to(device)
    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state, strict=True)
    model.eval()
    sources = [source.to(device) for source in source_embeddings]
    with torch.no_grad():
        cell_summary = model.cell_encoder(control[None, :].to(device)).repeat(sources[0].shape[0], 1)
        latents: list[torch.Tensor] = []
        normalized: list[torch.Tensor] = []
        score_logits: list[torch.Tensor] = []
        for adapter, score_net, source in zip(model.source_adapters, model.source_scores, sources):
            latent = adapter(source)
            latents.append(latent)
            normalized.append(F.normalize(latent, dim=-1))
            score_logits.append(score_net(torch.cat([latent, cell_summary], dim=-1)))
        source_weights = torch.softmax(torch.cat(score_logits, dim=1), dim=1)
        latent_stack = torch.stack(latents, dim=1)
        pooled = F.normalize(torch.sum(latent_stack * source_weights[:, :, None], dim=1), dim=-1)
    alpha = float(model.current_retrieval_alpha().detach().item())
    return FoldGeometry(
        pooled_keys=pooled,
        source_keys=normalized,
        source_weights=source_weights,
        alpha=alpha,
        temperature=float(model.retrieval_temperature),
    )


def exact_item_scores(geometry: FoldGeometry, query_idx: int, bank_indices: torch.Tensor) -> torch.Tensor:
    scores = torch.zeros(bank_indices.numel(), device=geometry.pooled_keys.device)
    for source_idx, source_keys in enumerate(geometry.source_keys):
        scores += geometry.source_weights[query_idx, source_idx] * (
            source_keys[bank_indices] @ source_keys[query_idx]
        )
    return scores


def sampled_alignment(
    keys: torch.Tensor,
    deltas: torch.Tensor,
    *,
    samples: int,
    seed: int,
) -> dict[str, Any]:
    key_gram, key_den = pairwise_difference_denominators(keys)
    response_gram, response_den = pairwise_difference_denominators(deltas)
    n = keys.shape[0]
    generator = torch.Generator(device="cpu").manual_seed(seed)
    endpoints = torch.randint(n, (samples, 4), generator=generator, device="cpu")
    # Shared endpoints create an easy algebraic correlation (for example,
    # i->j compared with i->k) that does not test whether a transformation is
    # reusable at a new origin.  Require four distinct perturbations.
    sorted_endpoints = torch.sort(endpoints, dim=1).values
    valid = torch.all(sorted_endpoints[:, 1:] != sorted_endpoints[:, :-1], dim=1)
    endpoints = endpoints[valid].to(keys.device)
    i, j, k, ell = endpoints.T
    semantic = (
        key_gram[j, ell] - key_gram[j, k] - key_gram[i, ell] + key_gram[i, k]
    ) / (key_den[i, j] * key_den[k, ell]).clamp_min(1e-12)
    response = (
        response_gram[j, ell]
        - response_gram[j, k]
        - response_gram[i, ell]
        + response_gram[i, k]
    ) / (response_den[i, j] * response_den[k, ell]).clamp_min(1e-12)
    origin_similarity = key_gram[i, k]
    semantic_np = semantic.detach().cpu().numpy()
    response_np = response.detach().cpu().numpy()
    origin_np = origin_similarity.detach().cpu().numpy()
    pearson = float(pearsonr(semantic_np, response_np).statistic)
    spearman = float(spearmanr(semantic_np, response_np).statistic)
    quantiles = np.quantile(semantic_np, [0.0, 0.5, 0.9, 0.95, 0.99, 1.0])
    bins = []
    for lower, upper in zip(quantiles[:-1], quantiles[1:]):
        mask = (semantic_np >= lower) & (semantic_np <= upper)
        bins.append(
            {
                "semantic_lower": float(lower),
                "semantic_upper": float(upper),
                "count": int(mask.sum()),
                "mean_response_similarity": float(np.mean(response_np[mask])),
            }
        )
    local_cut = np.quantile(origin_np, [0.33, 0.67])
    local_correlations = {}
    for label, mask in {
        "far": origin_np <= local_cut[0],
        "middle": (origin_np > local_cut[0]) & (origin_np <= local_cut[1]),
        "near": origin_np > local_cut[1],
    }.items():
        local_correlations[label] = float(pearsonr(semantic_np[mask], response_np[mask]).statistic)
    return {
        "samples": int(len(semantic_np)),
        "pearson": pearson,
        "spearman": spearman,
        "semantic_bins": bins,
        "origin_locality_pearson": local_correlations,
    }


def _add_method_row(
    rows: list[dict[str, Any]],
    *,
    dataset: str,
    fold: int,
    condition: str,
    method: str,
    prediction: torch.Tensor,
    truth: torch.Tensor,
    control: torch.Tensor,
    de_mask: torch.Tensor,
    anchor_delta: torch.Tensor,
    anchor_mse: float,
) -> None:
    metrics = prediction_metrics(prediction, truth, control, de_mask)
    target_transform = truth - anchor_delta
    predicted_transform = prediction - anchor_delta
    row = {
        "dataset": dataset,
        "fold": fold,
        "condition": condition,
        "method": method,
        **metrics,
        "anchor_mse_gain": anchor_mse - metrics["mse"],
        "anchor_improved": float(metrics["mse"] < anchor_mse),
        "response_relation_cosine": cosine(predicted_transform, target_transform),
        "response_relation_pcc": safe_pearson(
            predicted_transform.detach().cpu().numpy(), target_transform.detach().cpu().numpy()
        ),
        "response_relation_norm_ratio": float(
            predicted_transform.norm().div(target_transform.norm().clamp_min(1e-12)).item()
        ),
        "response_relation_mse": float(F.mse_loss(predicted_transform, target_transform).item()),
    }
    rows.append(row)


def run_fold(
    *,
    dataset: str,
    fold: int,
    data: DatasetData,
    perturbation_genes: list[str],
    gene_to_embedding_index: dict[str, int],
    source_embeddings: list[torch.Tensor],
    device: torch.device,
    output_root: Path,
    alignment_samples: int,
    entmax_candidates: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    config_path = (
        E0_ROOT
        / "generated_configs"
        / dataset
        / "retrieval_composed_delta_entmax_retrieval_pretrain"
        / f"fold_{fold}.yaml"
    )
    checkpoint_path = (
        E0_ROOT
        / "runs"
        / dataset
        / "retrieval_composed_delta_entmax_retrieval_pretrain"
        / f"fold_{fold}"
        / "ot_gene_pert_model.pth"
    )
    with config_path.open() as handle:
        config = yaml.safe_load(handle)
    split_path = Path(config["data"]["split_json_path"])
    with split_path.open() as handle:
        split = json.load(handle)
    raw_train_conditions = [condition for condition in split["train_conds"] if condition != "ctrl"]
    raw_test_conditions = [condition for condition in split["test_conds"] if condition != "ctrl"]
    train_conditions = [
        condition
        for condition in raw_train_conditions
        if condition_gene(condition) in gene_to_embedding_index
    ]
    test_conditions = [
        condition
        for condition in raw_test_conditions
        if condition_gene(condition) in gene_to_embedding_index
    ]
    overlap = set(train_conditions) & set(test_conditions)
    if overlap:
        raise RuntimeError(f"Train/test condition leakage: {sorted(overlap)[:5]}")

    control = torch.from_numpy(data.control).to(device)
    geometry = build_fold_geometry(config, checkpoint_path, source_embeddings, control, device)
    all_condition_embedding_indices = {
        condition: gene_to_embedding_index[condition_gene(condition)]
        for condition in train_conditions + test_conditions
    }
    train_embedding_indices = torch.tensor(
        [all_condition_embedding_indices[condition] for condition in train_conditions],
        device=device,
        dtype=torch.long,
    )
    train_data_indices = [data.condition_to_index[condition] for condition in train_conditions]
    train_deltas = torch.from_numpy(data.deltas[train_data_indices]).to(device)
    train_keys = geometry.pooled_keys[train_embedding_indices]
    _, semantic_denominators = pairwise_difference_denominators(train_keys)
    source_train_keys = [source[train_embedding_indices] for source in geometry.source_keys]
    source_denominators = [
        pairwise_difference_denominators(source)[1] for source in source_train_keys
    ]
    _, response_denominators = pairwise_difference_denominators(train_deltas)
    alignment = sampled_alignment(
        train_keys,
        train_deltas,
        samples=alignment_samples,
        seed=1000 + fold,
    )

    rng = np.random.default_rng(31000 + fold)
    permuted_all = torch.as_tensor(rng.permutation(len(perturbation_genes)), device=device)
    permuted_keys = geometry.pooled_keys[permuted_all]
    permuted_train_keys = permuted_keys[train_embedding_indices]
    _, permuted_denominators = pairwise_difference_denominators(permuted_train_keys)
    shuffled_train = torch.as_tensor(rng.permutation(len(train_conditions)), device=device)
    rows: list[dict[str, Any]] = []
    topk_records: list[dict[str, Any]] = []
    calibration_semantic: list[float] = []
    calibration_response: list[float] = []

    print(
        f"[fold] {dataset} fold={fold} train={len(train_conditions)} test={len(test_conditions)}",
        flush=True,
    )
    with torch.no_grad():
        for query_number, condition in enumerate(test_conditions):
            query_data_idx = data.condition_to_index[condition]
            query_embedding_idx = all_condition_embedding_indices[condition]
            true_delta = torch.from_numpy(data.deltas[query_data_idx]).to(device)
            de_mask = torch.from_numpy(data.de_masks[query_data_idx]).to(device)

            item_scores = exact_item_scores(geometry, query_embedding_idx, train_embedding_indices)
            anchor_local = int(torch.argmax(item_scores).item())
            anchor_delta = train_deltas[anchor_local]
            anchor_mse = prediction_metrics(anchor_delta, true_delta, control, de_mask)["mse"]
            _add_method_row(
                rows,
                dataset=dataset,
                fold=fold,
                condition=condition,
                method="nearest_item_anchor",
                prediction=anchor_delta,
                truth=true_delta,
                control=control,
                de_mask=de_mask,
                anchor_delta=anchor_delta,
                anchor_mse=anchor_mse,
            )

            item_weights = entmax15(item_scores / geometry.temperature)
            item_prediction = item_weights @ train_deltas
            _add_method_row(
                rows,
                dataset=dataset,
                fold=fold,
                condition=condition,
                method="item_entmax_exact",
                prediction=item_prediction,
                truth=true_delta,
                control=control,
                de_mask=de_mask,
                anchor_delta=anchor_delta,
                anchor_mse=anchor_mse,
            )

            query_key = geometry.pooled_keys[query_embedding_idx]
            query_relation = query_key - train_keys[anchor_local]
            semantic_scores = relation_score_matrix(
                query_relation, train_keys, semantic_denominators
            )
            pooled_top1 = top_relation_indices(semantic_scores, 1)
            top1_transform = relation_from_sparse_weights(
                pooled_top1, torch.ones(1, device=device), train_deltas
            )
            top1_prediction = anchor_delta + top1_transform
            _add_method_row(
                rows,
                dataset=dataset,
                fold=fold,
                condition=condition,
                method="relation_top1_pooled",
                prediction=top1_prediction,
                truth=true_delta,
                control=control,
                de_mask=de_mask,
                anchor_delta=anchor_delta,
                anchor_mse=anchor_mse,
            )

            relation_indices, relation_weights = sparse_entmax15(
                semantic_scores.flatten() / geometry.temperature,
                initial_candidates=entmax_candidates,
            )
            relation_transform = relation_from_sparse_weights(
                relation_indices, relation_weights, train_deltas
            )
            relation_prediction = anchor_delta + relation_transform
            _add_method_row(
                rows,
                dataset=dataset,
                fold=fold,
                condition=condition,
                method="relation_entmax_pooled",
                prediction=relation_prediction,
                truth=true_delta,
                control=control,
                de_mask=de_mask,
                anchor_delta=anchor_delta,
                anchor_mse=anchor_mse,
            )

            # The faithful extension of the current multi-source retriever:
            # relation cosine is computed independently in every learned
            # source adapter, then combined with the query's source weights.
            sourcewise_scores = torch.zeros_like(semantic_scores)
            sourcewise_valid = torch.zeros_like(semantic_scores, dtype=torch.bool)
            for source_idx, (source_keys, bank_source_keys, denominators) in enumerate(
                zip(geometry.source_keys, source_train_keys, source_denominators)
            ):
                source_query_relation = (
                    source_keys[query_embedding_idx] - bank_source_keys[anchor_local]
                )
                component_scores = relation_score_matrix(
                    source_query_relation,
                    bank_source_keys,
                    denominators,
                )
                component_valid = torch.isfinite(component_scores)
                sourcewise_valid |= component_valid
                sourcewise_scores += geometry.source_weights[query_embedding_idx, source_idx] * torch.where(
                    component_valid, component_scores, torch.zeros_like(component_scores)
                )
            sourcewise_scores[~sourcewise_valid] = float("-inf")
            sourcewise_scores.fill_diagonal_(float("-inf"))
            semantic_top50 = top_relation_indices(sourcewise_scores, 50)
            top1 = semantic_top50[:1]
            top1_transform = relation_from_sparse_weights(
                top1, torch.ones(1, device=device), train_deltas
            )
            top1_prediction = anchor_delta + top1_transform
            _add_method_row(
                rows,
                dataset=dataset,
                fold=fold,
                condition=condition,
                method="relation_top1_sourcewise",
                prediction=top1_prediction,
                truth=true_delta,
                control=control,
                de_mask=de_mask,
                anchor_delta=anchor_delta,
                anchor_mse=anchor_mse,
            )

            relation_indices, relation_weights = sparse_entmax15(
                sourcewise_scores.flatten() / geometry.temperature,
                initial_candidates=entmax_candidates,
            )
            relation_transform = relation_from_sparse_weights(
                relation_indices, relation_weights, train_deltas
            )
            relation_prediction = anchor_delta + relation_transform
            _add_method_row(
                rows,
                dataset=dataset,
                fold=fold,
                condition=condition,
                method="relation_entmax_sourcewise",
                prediction=relation_prediction,
                truth=true_delta,
                control=control,
                de_mask=de_mask,
                anchor_delta=anchor_delta,
                anchor_mse=anchor_mse,
            )

            target_transform = true_delta - anchor_delta
            oracle_scores = response_relation_score_matrix(
                target_transform, train_deltas, response_denominators
            )
            oracle_flat = int(torch.argmax(oracle_scores).item())
            oracle_idx = torch.tensor([oracle_flat], device=device)
            oracle_transform = relation_from_sparse_weights(
                oracle_idx, torch.ones(1, device=device), train_deltas
            )
            _add_method_row(
                rows,
                dataset=dataset,
                fold=fold,
                condition=condition,
                method="oracle_response_relation",
                prediction=anchor_delta + oracle_transform,
                truth=true_delta,
                control=control,
                de_mask=de_mask,
                anchor_delta=anchor_delta,
                anchor_mse=anchor_mse,
            )

            n_train = len(train_conditions)
            random_origin = int(rng.integers(n_train))
            random_destination = int(rng.integers(n_train - 1))
            if random_destination >= random_origin:
                random_destination += 1
            random_transform = train_deltas[random_destination] - train_deltas[random_origin]
            _add_method_row(
                rows,
                dataset=dataset,
                fold=fold,
                condition=condition,
                method="random_relation_control",
                prediction=anchor_delta + random_transform,
                truth=true_delta,
                control=control,
                de_mask=de_mask,
                anchor_delta=anchor_delta,
                anchor_mse=anchor_mse,
            )

            shuffled_origin = shuffled_train[torch.div(top1, n_train, rounding_mode="floor")]
            shuffled_destination = shuffled_train[top1.remainder(n_train)]
            shuffled_transform = train_deltas[shuffled_destination[0]] - train_deltas[shuffled_origin[0]]
            _add_method_row(
                rows,
                dataset=dataset,
                fold=fold,
                condition=condition,
                method="shuffled_response_control",
                prediction=anchor_delta + shuffled_transform,
                truth=true_delta,
                control=control,
                de_mask=de_mask,
                anchor_delta=anchor_delta,
                anchor_mse=anchor_mse,
            )

            perm_query = permuted_keys[query_embedding_idx]
            perm_item_scores = permuted_train_keys @ perm_query
            perm_anchor = int(torch.argmax(perm_item_scores).item())
            perm_scores = relation_score_matrix(
                perm_query - permuted_train_keys[perm_anchor],
                permuted_train_keys,
                permuted_denominators,
            )
            perm_top1 = top_relation_indices(perm_scores, 1)
            perm_transform = relation_from_sparse_weights(
                perm_top1, torch.ones(1, device=device), train_deltas
            )
            _add_method_row(
                rows,
                dataset=dataset,
                fold=fold,
                condition=condition,
                method="permuted_embedding_control",
                prediction=train_deltas[perm_anchor] + perm_transform,
                truth=true_delta,
                control=control,
                de_mask=de_mask,
                anchor_delta=anchor_delta,
                anchor_mse=anchor_mse,
            )

            top_response_scores = oracle_scores.flatten()[semantic_top50]
            top_response_scores = torch.where(
                torch.isfinite(top_response_scores),
                top_response_scores,
                torch.zeros_like(top_response_scores),
            )
            topk_record: dict[str, Any] = {
                "dataset": dataset,
                "fold": fold,
                "condition": condition,
                "oracle_response_similarity": float(oracle_scores.flatten()[oracle_flat].item()),
                "semantic_top1_response_similarity": float(top_response_scores[0].item()),
                "semantic_top1_is_oracle": bool(int(semantic_top50[0].item()) == oracle_flat),
                "relation_entmax_support": int(relation_weights.numel()),
            }
            for k in (1, 5, 10, 20, 50):
                candidate_slice = semantic_top50[:k]
                candidate_scores = top_response_scores[:k]
                topk_record[f"top{k}_best_response_similarity"] = float(candidate_scores.max().item())
                topk_record[f"top{k}_oracle_recall"] = bool(
                    torch.any(candidate_slice == oracle_flat).item()
                )
            topk_records.append(topk_record)

            top1_origin = int(torch.div(top1[0], n_train, rounding_mode="floor").item())
            top1_destination = int(top1[0].remainder(n_train).item())
            semantic_bank_norm = (train_keys[top1_destination] - train_keys[top1_origin]).norm()
            response_bank_norm = (train_deltas[top1_destination] - train_deltas[top1_origin]).norm()
            calibration_semantic.append(
                float(torch.log(query_relation.norm().clamp_min(1e-12) / semantic_bank_norm.clamp_min(1e-12)).item())
            )
            calibration_response.append(
                float(torch.log(target_transform.norm().clamp_min(1e-12) / response_bank_norm.clamp_min(1e-12)).item())
            )

            if (query_number + 1) % 50 == 0:
                print(f"[fold] {dataset} fold={fold} queries={query_number + 1}", flush=True)

    topk_path = output_root / "topk" / dataset / f"fold_{fold}.json"
    topk_path.parent.mkdir(parents=True, exist_ok=True)
    with topk_path.open("w") as handle:
        json.dump(topk_records, handle, indent=2)
        handle.write("\n")
    fold_diagnostics = {
        "dataset": dataset,
        "fold": fold,
        "train_conditions": len(train_conditions),
        "test_conditions": len(test_conditions),
        "embedding_filtered_train_conditions": len(raw_train_conditions) - len(train_conditions),
        "embedding_filtered_test_conditions": len(raw_test_conditions) - len(test_conditions),
        "checkpoint": str(checkpoint_path),
        "split": str(split_path),
        "relation_bank_size": len(train_conditions) * (len(train_conditions) - 1),
        "pooled_key_dimension": int(train_keys.shape[1]),
        "alpha": geometry.alpha,
        "temperature": geometry.temperature,
        "alignment": alignment,
        "magnitude_log_ratio_pearson": safe_pearson(
            np.asarray(calibration_semantic), np.asarray(calibration_response)
        ),
        "topk": {
            key: float(np.mean([float(record[key]) for record in topk_records]))
            for key in topk_records[0]
            if key.startswith("top") or key.endswith("similarity") or key == "relation_entmax_support"
        },
    }
    return rows, fold_diagnostics


METRIC_COLUMNS = (
    "mse",
    "de_mse",
    "pcc",
    "de_pcc",
    "delta_pcc",
    "de_delta_pcc",
    "signflip_percentage",
    "de_signflip_percentage",
    "anchor_mse_gain",
    "anchor_improved",
    "response_relation_cosine",
    "response_relation_pcc",
    "response_relation_norm_ratio",
    "response_relation_mse",
)


def summarize_rows(frame: pd.DataFrame, group_columns: list[str]) -> pd.DataFrame:
    records = []
    for group, group_frame in frame.groupby(group_columns, sort=True):
        group_values = group if isinstance(group, tuple) else (group,)
        record = dict(zip(group_columns, group_values))
        record["queries"] = int(group_frame["condition"].nunique())
        for metric in METRIC_COLUMNS:
            values = pd.to_numeric(group_frame[metric], errors="coerce")
            record[f"{metric}_mean"] = float(values.mean())
            record[f"{metric}_std"] = float(values.std(ddof=0))
        records.append(record)
    return pd.DataFrame(records)


def make_plots(summary: pd.DataFrame, output_root: Path) -> None:
    methods = [
        "nearest_item_anchor",
        "item_entmax_exact",
        "relation_top1_pooled",
        "relation_entmax_pooled",
        "relation_top1_sourcewise",
        "relation_entmax_sourcewise",
        "oracle_response_relation",
    ]
    metrics = ["mse_mean", "de_mse_mean", "delta_pcc_mean", "de_delta_pcc_mean"]
    fig, axes = plt.subplots(len(summary.dataset.unique()), len(metrics), figsize=(18, 14), squeeze=False)
    for row_idx, dataset in enumerate(sorted(summary.dataset.unique())):
        sub = summary[summary.dataset == dataset].set_index("method").reindex(methods)
        for col_idx, metric in enumerate(metrics):
            ax = axes[row_idx, col_idx]
            values = sub[metric]
            ax.bar(np.arange(len(methods)), values, color=plt.cm.tab10(np.arange(len(methods))))
            ax.set_xticks(np.arange(len(methods)), [m.replace("_", "\n") for m in methods], fontsize=6)
            ax.set_title(f"{dataset}: {metric.replace('_mean', '')}")
            ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    plot_dir = output_root / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_dir / "relation_retrieval_primary_metrics.png", dpi=180)
    plt.close(fig)


def write_report(
    summary: pd.DataFrame,
    fold_diagnostics: list[dict[str, Any]],
    output_root: Path,
) -> None:
    lines = [
        "# Relation-retrieval diagnostic results",
        "",
        "Predictions use only each fold's E0 training bank. Held-out responses and DE labels are used only for scoring.",
        "The zero-transformation baseline is identical to `nearest_item_anchor`, because adding the average of all directed training relations is exactly zero.",
        "",
        "## Primary query-level results",
        "",
        "| Dataset | Method | MSE | DE MSE | delta PCC | DE delta PCC | anchor win fraction |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    selected = summary[
        summary.method.isin(
            [
                "nearest_item_anchor",
                "item_entmax_exact",
                "relation_top1_pooled",
                "relation_entmax_pooled",
                "relation_top1_sourcewise",
                "relation_entmax_sourcewise",
                "oracle_response_relation",
                "random_relation_control",
                "permuted_embedding_control",
            ]
        )
    ]
    for row in selected.itertuples():
        lines.append(
            f"| {row.dataset} | {row.method} | {row.mse_mean:.5f} | {row.de_mse_mean:.5f} | "
            f"{row.delta_pcc_mean:.4f} | {row.de_delta_pcc_mean:.4f} | {row.anchor_improved_mean:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Geometry and oracle headroom",
            "",
            "| Dataset | alignment Pearson | alignment Spearman | semantic top-1 response cosine | semantic top-50 best | response oracle | magnitude calibration |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for dataset in sorted({record["dataset"] for record in fold_diagnostics}):
        records = [record for record in fold_diagnostics if record["dataset"] == dataset]
        mean = lambda getter: float(np.mean([getter(record) for record in records]))
        lines.append(
            f"| {dataset} | {mean(lambda r: r['alignment']['pearson']):.4f} | "
            f"{mean(lambda r: r['alignment']['spearman']):.4f} | "
            f"{mean(lambda r: r['topk']['semantic_top1_response_similarity']):.4f} | "
            f"{mean(lambda r: r['topk']['top50_best_response_similarity']):.4f} | "
            f"{mean(lambda r: r['topk']['oracle_response_similarity']):.4f} | "
            f"{mean(lambda r: r['magnitude_log_ratio_pearson']):.4f} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation guide",
            "",
            "- Compare `relation_entmax_sourcewise` with both `nearest_item_anchor` and `item_entmax_exact`; consistent MSE and PCC gains are the deployable signal.",
            "- A large `oracle_response_relation` gap with weak semantic retrieval means the relation bank has headroom but the pooled Entmax key geometry cannot find it.",
            "- Similar performance from the permuted/random controls means apparent gains are response-bank statistics, not semantic analogy.",
            "- These are pseudobulk-prior diagnostics, not full cell-distribution model results; they should gate, not replace, a fold-0 trained-model experiment.",
            "",
        ]
    )
    (output_root / "REPORT.md").write_text("\n".join(lines))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--folds", nargs="+", type=int, default=list(range(5)))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--alignment-samples", type=int, default=50000)
    parser.add_argument("--entmax-candidates", type=int, default=4096)
    parser.add_argument("--force-pseudobulk", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if any(fold < 0 or fold > 4 for fold in args.folds):
        raise ValueError("folds must be in [0, 4]")
    if args.device == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    print(f"[diagnostics] device={device} output={output_root}", flush=True)
    embedding_caches: dict[str, Any] = {}
    all_rows: list[dict[str, Any]] = []
    all_fold_diagnostics: list[dict[str, Any]] = []

    for dataset in args.datasets:
        config_path = (
            E0_ROOT
            / "generated_configs"
            / dataset
            / "retrieval_composed_delta_entmax_retrieval_pretrain"
            / "fold_0.yaml"
        )
        with config_path.open() as handle:
            config = yaml.safe_load(handle)
        h5ad_path = Path(config["data"]["h5ad_path"])
        data = load_or_build_pseudobulk(
            h5ad_path,
            output_root / "pseudobulk_cache" / f"{dataset}.npz",
            force=args.force_pseudobulk,
        )
        all_split_conditions: set[str] = set()
        for fold in args.folds:
            with (SPLIT_ROOT / dataset / f"fold_{fold}.json").open() as handle:
                split = json.load(handle)
            all_split_conditions.update(split["train_conds"])
            all_split_conditions.update(split["val_conds"])
            all_split_conditions.update(split["test_conds"])
        perturbation_genes = sorted(
            {condition_gene(condition) for condition in all_split_conditions if condition != "ctrl"}
        )
        model_config = config["model"]
        ot_root = (REPO_ROOT / model_config["ot_gene_pert_root"]).resolve()
        if "llm" not in embedding_caches:
            with (ot_root / "dataset" / "gene_embs.pickle").open("rb") as handle:
                embedding_caches["llm"] = pickle.load(handle)
        perturbation_genes = [
            gene for gene in perturbation_genes if gene in embedding_caches["llm"]
        ]
        gene_to_embedding_index = {gene: idx for idx, gene in enumerate(perturbation_genes)}
        source_embeddings = load_source_embeddings(
            config, perturbation_genes, data.gene_names, embedding_caches
        )
        for fold in args.folds:
            rows, diagnostics = run_fold(
                dataset=dataset,
                fold=fold,
                data=data,
                perturbation_genes=perturbation_genes,
                gene_to_embedding_index=gene_to_embedding_index,
                source_embeddings=source_embeddings,
                device=device,
                output_root=output_root,
                alignment_samples=args.alignment_samples,
                entmax_candidates=args.entmax_candidates,
            )
            all_rows.extend(rows)
            all_fold_diagnostics.append(diagnostics)
            pd.DataFrame(all_rows).to_csv(output_root / "query_metrics.partial.csv", index=False)

    query_frame = pd.DataFrame(all_rows)
    query_frame.to_csv(output_root / "query_metrics.csv", index=False)
    fold_summary = summarize_rows(query_frame, ["dataset", "fold", "method"])
    fold_summary.to_csv(output_root / "fold_summary.csv", index=False)
    dataset_summary = summarize_rows(query_frame, ["dataset", "method"])
    dataset_summary.to_csv(output_root / "dataset_summary.csv", index=False)
    with (output_root / "diagnostics.json").open("w") as handle:
        json.dump(
            {
                "schema_version": 1,
                "device": str(device),
                "datasets": args.datasets,
                "folds": args.folds,
                "e0_root": str(E0_ROOT),
                "fold_diagnostics": all_fold_diagnostics,
            },
            handle,
            indent=2,
        )
        handle.write("\n")
    make_plots(dataset_summary, output_root)
    write_report(dataset_summary, all_fold_diagnostics, output_root)
    partial = output_root / "query_metrics.partial.csv"
    if partial.exists():
        partial.unlink()
    print(f"[diagnostics] complete: {output_root / 'REPORT.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
