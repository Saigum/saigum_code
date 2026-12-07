from __future__ import annotations

import copy
import hashlib
import importlib.util
import math
import pickle
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import scanpy as sc
import torch
import torch.nn.functional as F
from tqdm import tqdm

from models import (
    MetricAlignedResidualPerturbationModel as RepoMetricAlignedResidualPerturbationModel,
    MultiSourceLoRAPerturbationModel,
    RetrievalComposedDeltaEntmaxModel,
    RetrievalComposedDeltaModel,
    RetrievalGraphMixedPriorSourcewiseLowRankModel,
    RetrievalNoPriorSourcewiseLowRankModel,
    RetrievalOnlyDeltaModel,
    RetrievalPriorSourcewiseLowRankModel,
    RetrievalUniformFusionSourcewiseLowRankModel,
    SourcewiseLowRankResidualModel,
    SourceAttentionHyperLoRAModel,
)
from od_rsr import RetrievalComposedODRSRModel, build_od_rsr_oracle_cache


def condition_to_primary_pert(condition: str) -> str:
    parts = [part for part in str(condition).split("+") if part.lower() != "ctrl"]
    if not parts:
        return "ctrl"
    return parts[0]


def condition_is_single_gene(condition: str) -> bool:
    parts = [part for part in str(condition).split("+") if part.lower() != "ctrl"]
    return len(parts) <= 1


def _load_module(module_name: str, module_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@dataclass
class OTGenePertArtifacts:
    modules: dict[str, Any]
    gene_embs_list: list[torch.Tensor]
    train_loader: Any
    val_loader: Any
    test_loader: Any
    use_go: bool
    use_string: bool
    train_ctrl_mean: Optional[torch.Tensor]
    bank_gene_pert_idx: Optional[torch.Tensor]
    bank_deltas: Optional[torch.Tensor]
    bank_condition_names: Optional[list[str]]
    bank_primary_pert_names: Optional[list[str]]
    bank_de_masks: Optional[torch.Tensor] = None
    # The row order used by every perturbation embedding source.  Keeping
    # this mapping with the prepared artifacts prevents evaluation code from
    # reconstructing a subtly different train/test-only index space.
    pert_gene_names: Optional[list[str]] = None


def _supports_retrieval_metric_pretraining(model: torch.nn.Module) -> bool:
    return (
        getattr(model, "uses_perturbation_bank", False)
        and hasattr(model, "metric_learning_parameters")
        and hasattr(model, "encode_bank_retrieval_keys")
    )


def _pretrain_retrieval_metric(
    *,
    model: torch.nn.Module,
    gene_embs: list[torch.Tensor],
    bank_gene_pert_idx: Optional[torch.Tensor],
    bank_deltas: Optional[torch.Tensor],
    global_ctrl_mean: Optional[torch.Tensor],
    device: torch.device,
    epochs: int,
    lr: float,
    weight_decay: float,
    ranking_coeff: float,
    ranking_margin: float,
    ranking_topk: int,
) -> dict[str, float]:
    if (
        epochs <= 0
        or not _supports_retrieval_metric_pretraining(model)
        or bank_gene_pert_idx is None
        or bank_deltas is None
        or bank_gene_pert_idx.numel() < 2
    ):
        return {}

    metric_params = list(model.metric_learning_parameters())
    if not metric_params:
        return {}

    control_x = None
    if global_ctrl_mean is not None:
        control_x = global_ctrl_mean.unsqueeze(0).to(device)
    elif hasattr(model, "n_genes"):
        control_x = torch.zeros((1, int(model.n_genes)), device=device)

    target_keys = F.normalize(bank_deltas, dim=-1)
    target_similarity = torch.matmul(target_keys, target_keys.T).detach()
    pair_mask = ~torch.eye(target_similarity.shape[0], device=device, dtype=torch.bool)
    optimizer = torch.optim.Adam(metric_params, lr=lr, weight_decay=weight_decay)
    history: list[float] = []
    gram_history: list[float] = []
    ranking_history: list[float] = []

    pbar = tqdm(range(epochs), desc="[ OTGenePert MetricPretrain ]")
    for _ in pbar:
        model.train()
        optimizer.zero_grad(set_to_none=True)
        if hasattr(model, "bank_retrieval_similarity_matrix"):
            predicted_similarity = model.bank_retrieval_similarity_matrix(
                gene_embs=gene_embs,
                bank_gene_pert_idx=bank_gene_pert_idx,
                control_x=control_x,
            )
        else:
            learned_keys = model.encode_bank_retrieval_keys(
                gene_embs=gene_embs,
                bank_gene_pert_idx=bank_gene_pert_idx,
                control_x=control_x,
            )
            predicted_similarity = torch.matmul(learned_keys, learned_keys.T)
        gram_loss = F.mse_loss(predicted_similarity[pair_mask], target_similarity[pair_mask])
        ranking_loss = predicted_similarity.new_tensor(0.0)
        num_bank_items = int(target_similarity.shape[0])
        effective_topk = min(max(int(ranking_topk), 1), max(num_bank_items - 2, 0))
        if ranking_coeff > 0 and effective_topk > 0:
            target_without_self = target_similarity.masked_fill(~pair_mask, float("-inf"))
            positive_indices = torch.topk(
                target_without_self,
                k=effective_topk,
                dim=1,
            ).indices
            positive_scores = predicted_similarity.gather(1, positive_indices).mean(dim=1)

            negative_mask = pair_mask.clone()
            negative_mask.scatter_(1, positive_indices, False)
            hard_negative_scores = predicted_similarity.masked_fill(
                ~negative_mask,
                float("-inf"),
            ).max(dim=1).values
            ranking_loss = F.relu(
                float(ranking_margin) - positive_scores + hard_negative_scores
            ).mean()

        loss = gram_loss + (float(ranking_coeff) * ranking_loss)
        loss.backward()
        optimizer.step()
        loss_value = float(loss.item())
        history.append(loss_value)
        gram_history.append(float(gram_loss.item()))
        ranking_history.append(float(ranking_loss.item()))
        pbar.set_postfix(
            {
                "loss": f"{loss_value:.4f}",
                "gram": f"{gram_history[-1]:.4f}",
                "rank": f"{ranking_history[-1]:.4f}",
            }
        )

    return {
        "metric_pretrain_loss_initial": history[0],
        "metric_pretrain_loss_final": history[-1],
        "metric_pretrain_gram_loss_initial": gram_history[0],
        "metric_pretrain_gram_loss_final": gram_history[-1],
        "metric_pretrain_ranking_loss_initial": ranking_history[0],
        "metric_pretrain_ranking_loss_final": ranking_history[-1],
    }


def _masked_smooth_l1_mean(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: Optional[torch.Tensor],
) -> torch.Tensor:
    """Mean Huber loss over the selected genes, with a safe empty-mask zero."""
    if mask is None or mask.numel() == 0 or not bool(mask.any().item()):
        return prediction.sum() * 0.0
    if mask.ndim != 1 or mask.shape[0] != prediction.shape[-1]:
        raise ValueError("DE mask must be one-dimensional and match the gene dimension")
    return F.smooth_l1_loss(prediction[..., mask], target[..., mask])


def _centered_pearson_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: Optional[torch.Tensor],
) -> torch.Tensor:
    """Return 1 - centered Pearson correlation over selected genes."""
    if mask is None or mask.numel() == 0 or int(mask.sum().item()) < 2:
        return prediction.sum() * 0.0
    if mask.ndim != 1 or mask.shape[0] != prediction.shape[-1]:
        raise ValueError("DE mask must be one-dimensional and match the gene dimension")
    prediction = prediction[..., mask]
    target = target[..., mask]
    prediction = prediction - prediction.mean(dim=-1, keepdim=True)
    target = target - target.mean(dim=-1, keepdim=True)
    numerator = (prediction * target).sum(dim=-1)
    denominator = prediction.norm(dim=-1) * target.norm(dim=-1)
    correlation = numerator / denominator.clamp_min(1e-8)
    return (1.0 - correlation).mean()


def _deweighted_final_loss_terms(
    mean_prediction: torch.Tensor,
    mean_target: torch.Tensor,
    de_mask: Optional[torch.Tensor],
    control_mean: Optional[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return averaged all-gene reconstruction, DE reconstruction, and DE-delta Pearson losses."""
    all_reconstruction = F.smooth_l1_loss(mean_prediction, mean_target)
    de_reconstruction = _masked_smooth_l1_mean(mean_prediction, mean_target, de_mask)
    if control_mean is None:
        de_delta_pearson = mean_prediction.sum() * 0.0
    else:
        control = control_mean.unsqueeze(0) if control_mean.ndim == 1 else control_mean
        de_delta_pearson = _centered_pearson_loss(
            mean_prediction - control,
            mean_target - control,
            de_mask,
        )
    return all_reconstruction, de_reconstruction, de_delta_pearson


def _pretrain_retrieval_prior(
    *,
    model: torch.nn.Module,
    gene_embs: list[torch.Tensor],
    bank_gene_pert_idx: Optional[torch.Tensor],
    bank_deltas: Optional[torch.Tensor],
    bank_de_masks: Optional[torch.Tensor] = None,
    bank_condition_names: Optional[list[str]],
    bank_primary_pert_names: Optional[list[str]],
    global_ctrl_mean: Optional[torch.Tensor],
    device: torch.device,
    epochs: int,
    lr: float,
    mse_coeff: float,
    cosine_coeff: float,
    magnitude_coeff: float,
    de_reconstruction_coeff: float = 0.0,
    de_delta_pearson_coeff: float = 0.0,
    signed_overlap_coeff: float = 0.0,
) -> dict[str, float]:
    """Pretrain only retrieval parameters with leave-one-bank-item-out episodes.

    Each training-bank condition is treated as a pseudo-unseen query. Its own
    donor (and duplicate primary perturbation) is excluded, the delta prior is
    composed from the remaining bank, and that composition is compared directly
    with the held-out bank delta. Reconstruction/decoder parameters are not
    optimized in this phase.
    """
    if (
        epochs <= 0
        or not _supports_retrieval_metric_pretraining(model)
        or bank_gene_pert_idx is None
        or bank_deltas is None
        or not bank_condition_names
        or global_ctrl_mean is None
    ):
        return {}

    metric_params = list(model.metric_learning_parameters())
    if not metric_params:
        return {}

    requires_grad_state = [(parameter, parameter.requires_grad) for parameter in model.parameters()]
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in metric_params:
        parameter.requires_grad_(True)

    optimizer = torch.optim.Adam(metric_params, lr=lr)
    history: list[float] = []
    mse_history: list[float] = []
    cosine_history: list[float] = []
    magnitude_history: list[float] = []
    all_loss_history: list[float] = []
    de_loss_history: list[float] = []
    de_reconstruction_history: list[float] = []
    de_delta_pearson_history: list[float] = []
    signed_overlap_history: list[float] = []
    control_x = global_ctrl_mean.unsqueeze(0).to(device)
    bank_deltas = bank_deltas.detach().to(device)
    bank_gene_pert_idx = bank_gene_pert_idx.to(device)
    if bank_de_masks is not None:
        bank_de_masks = bank_de_masks.to(device).bool()

    pbar = tqdm(range(epochs), desc="[ OTGenePert RetrievalPretrain ]")
    for _ in pbar:
        # Dropout in the frozen control path would add noise to the metric
        # target; metric adapters and score heads still receive gradients.
        model.eval()
        order = list(range(len(bank_condition_names)))
        random.shuffle(order)
        totals = [0.0] * 9
        processed = 0
        for bank_index in order:
            condition_name = bank_condition_names[bank_index]
            query_gene_pert_idx = [int(bank_gene_pert_idx[bank_index].item())]
            valid_mask = _build_bank_valid_mask(
                current_condition_name=condition_name,
                bank_condition_names=bank_condition_names,
                bank_primary_pert_names=bank_primary_pert_names,
                device=device,
            )
            if valid_mask is None or not bool(valid_mask.any().item()):
                continue

            optimizer.zero_grad(set_to_none=True)
            latent_stack, source_weights, _, _ = model._source_components(
                control_x, gene_embs, query_gene_pert_idx
            )
            retrieved_delta, _, retrieval_debug = model._retrieve_delta_prior(
                gene_embs=gene_embs,
                query_gene_pert_idx=query_gene_pert_idx,
                bank_gene_pert_idx=bank_gene_pert_idx,
                bank_deltas=bank_deltas,
                source_weights=source_weights,
                latent_stack=latent_stack,
                bank_valid_mask=valid_mask,
            )
            target_delta = bank_deltas[bank_index : bank_index + 1]
            all_reconstruction_loss = F.smooth_l1_loss(retrieved_delta, target_delta)
            de_mask = (
                bank_de_masks[bank_index]
                if bank_de_masks is not None and bank_de_masks.ndim == 2
                else None
            )
            de_reconstruction_loss = _masked_smooth_l1_mean(
                retrieved_delta, target_delta, de_mask
            )
            de_delta_pearson_loss = _centered_pearson_loss(
                retrieved_delta, target_delta, de_mask
            )
            signed_overlap_loss = retrieval_debug.get(
                "signed_overlap_penalty", retrieved_delta.sum() * 0.0
            )
            if not torch.is_tensor(signed_overlap_loss):
                signed_overlap_loss = retrieved_delta.sum() * 0.0
            cosine_loss = 1.0 - F.cosine_similarity(
                retrieved_delta, target_delta, dim=1, eps=1e-8
            ).mean()
            retrieved_norm = retrieved_delta.norm(dim=1).clamp_min(1e-6)
            target_norm = target_delta.norm(dim=1).clamp_min(1e-6)
            magnitude_loss = torch.abs(torch.log(retrieved_norm / target_norm)).mean()
            loss = (
                float(mse_coeff) * all_reconstruction_loss
                + float(cosine_coeff) * cosine_loss
                + float(magnitude_coeff) * magnitude_loss
                + float(de_reconstruction_coeff) * de_reconstruction_loss
                + float(de_delta_pearson_coeff) * de_delta_pearson_loss
                + float(signed_overlap_coeff) * signed_overlap_loss
            )
            loss.backward()
            optimizer.step()
            totals[0] += float(loss.item())
            totals[1] += float(all_reconstruction_loss.item())
            totals[2] += float(cosine_loss.item())
            totals[3] += float(magnitude_loss.item())
            totals[4] += float(de_reconstruction_loss.item())
            totals[5] += float(de_delta_pearson_loss.item())
            totals[6] += float(
                (
                    float(mse_coeff) * all_reconstruction_loss
                    + float(cosine_coeff) * cosine_loss
                    + float(magnitude_coeff) * magnitude_loss
                ).item()
            )
            totals[7] += float(
                (
                    float(de_reconstruction_coeff) * de_reconstruction_loss
                    + float(de_delta_pearson_coeff) * de_delta_pearson_loss
                ).item()
            )
            totals[8] += float(signed_overlap_loss.detach().item())
            processed += 1

        count = max(processed, 1)
        values = [value / count for value in totals]
        history.append(values[0])
        mse_history.append(values[1])
        cosine_history.append(values[2])
        magnitude_history.append(values[3])
        de_reconstruction_history.append(values[4])
        de_delta_pearson_history.append(values[5])
        all_loss_history.append(values[6])
        de_loss_history.append(values[7])
        signed_overlap_history.append(values[8])
        pbar.set_postfix(
            {
                "loss": f"{values[0]:.4f}",
                "cos": f"{values[2]:.4f}",
                "mag": f"{values[3]:.4f}",
            }
        )

    for parameter, requires_grad in requires_grad_state:
        parameter.requires_grad_(requires_grad)

    return {
        "retrieval_pretrain_loss_initial": history[0],
        "retrieval_pretrain_loss_final": history[-1],
        "retrieval_pretrain_mse_final": mse_history[-1],
        "retrieval_pretrain_cosine_final": cosine_history[-1],
        "retrieval_pretrain_magnitude_final": magnitude_history[-1],
        "retrieval_pretrain_all_loss_initial": all_loss_history[0],
        "retrieval_pretrain_all_loss_final": all_loss_history[-1],
        "retrieval_pretrain_de_loss_initial": de_loss_history[0],
        "retrieval_pretrain_de_loss_final": de_loss_history[-1],
        "retrieval_pretrain_de_reconstruction_final": de_reconstruction_history[-1],
        "retrieval_pretrain_de_delta_pearson_final": de_delta_pearson_history[-1],
        "retrieval_pretrain_signed_overlap_initial": signed_overlap_history[0],
        "retrieval_pretrain_signed_overlap_final": signed_overlap_history[-1],
    }


def _ensure_gene_name_column(adata: sc.AnnData) -> sc.AnnData:
    if "gene_name" in adata.var.columns:
        return adata
    adata = adata.copy()
    adata.var["gene_name"] = adata.var.index.astype(str)
    return adata


def _adata_mean_vector(adata: sc.AnnData) -> np.ndarray:
    mean_vec = adata.X.mean(axis=0)
    if hasattr(mean_vec, "A1"):
        return np.asarray(mean_vec.A1, dtype=np.float32)
    return np.asarray(mean_vec).reshape(-1).astype(np.float32)


def _load_ot_gene_pert_modules(ot_gene_pert_root: str) -> dict[str, Any]:
    root = Path(ot_gene_pert_root).resolve()
    if not root.exists():
        raise FileNotFoundError(f"ot-gene-pert root not found: {root}")

    model_module = _load_module("ot_gene_pert_external_model", root / "model.py")
    data_module = _load_module("ot_gene_pert_external_data", root / "data.py")
    utils_module = _load_module("ot_gene_pert_external_utils", root / "utils.py")
    return {"model": model_module, "data": data_module, "utils": utils_module, "root": root}


def _load_llm_embeddings(dataset_root: Path) -> dict[str, np.ndarray]:
    gene_embs_path = dataset_root / "dataset" / "gene_embs.pickle"
    if not gene_embs_path.exists():
        raise FileNotFoundError(f"Missing gene embedding file: {gene_embs_path}")
    with open(gene_embs_path, "rb") as handle:
        raw = pickle.load(handle)
    return {str(gene): np.asarray(embedding, dtype=np.float32) for gene, embedding in raw.items()}


def _load_hig2vec_embeddings(hig2vec_path: str) -> dict[str, np.ndarray]:
    path = Path(hig2vec_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Missing hig2vec embedding file: {path}")
    raw = torch.load(path, map_location="cpu")
    if not isinstance(raw, dict) or "objects" not in raw or "embeddings" not in raw:
        raise ValueError(f"Unexpected hig2vec format in {path}")
    embeddings = raw["embeddings"]
    objects = raw["objects"]
    return {
        str(gene): np.asarray(embeddings[idx], dtype=np.float32)
        for idx, gene in enumerate(objects)
    }


def _filter_conditions_with_embeddings(adata: sc.AnnData, gene_embs_map: dict[str, np.ndarray]) -> sc.AnnData:
    keep_conditions = []
    for condition in adata.obs["condition"].astype(str).unique():
        if condition == "ctrl":
            keep_conditions.append(condition)
            continue
        genes = [gene for gene in condition.split("+") if gene != "ctrl"]
        if genes and all(gene in gene_embs_map for gene in genes):
            keep_conditions.append(condition)
    return adata[adata.obs["condition"].isin(keep_conditions)].copy()


def _build_de_gene_masks(
    adata: sc.AnnData,
    eval_gene_names: list[str],
) -> dict[str, np.ndarray] | None:
    if "top_non_zero_de_20" not in adata.uns:
        return None

    if "condition_name" not in adata.obs.columns:
        return None

    condition_name_map = {
        str(row["condition"]): str(row["condition_name"])
        for _, row in adata.obs[["condition", "condition_name"]].drop_duplicates().iterrows()
    }
    gene_name_set = pd.Index(eval_gene_names.astype(str) if isinstance(eval_gene_names, np.ndarray) else eval_gene_names)
    de_genes: dict[str, np.ndarray] = {}
    for condition in adata.obs["condition"].astype(str).unique():
        if condition == "ctrl":
            continue
        condition_name = condition_name_map.get(condition)
        if condition_name is None:
            continue
        if condition_name not in adata.uns["top_non_zero_de_20"]:
            continue
        de_gene_names = set(map(str, adata.uns["top_non_zero_de_20"][condition_name]))
        de_genes[condition] = np.asarray(gene_name_set.isin(de_gene_names), dtype=bool)
    return de_genes


def _load_interaction_tensor(
    interaction_path: Path,
    *,
    source_col: str,
    target_col: str,
    value_col: str,
    pert_gene_to_idx: dict[str, int],
    gene_to_idx: dict[str, int],
    cache_root: Optional[Path] = None,
) -> torch.Tensor:
    if cache_root is not None:
        cache_root.mkdir(parents=True, exist_ok=True)
        signature = hashlib.md5(
            (
                str(interaction_path.resolve())
                + "\n--\n"
                + "\n".join(sorted(pert_gene_to_idx.keys()))
                + "\n--\n"
                + "\n".join(sorted(gene_to_idx.keys()))
            ).encode("utf-8")
        ).hexdigest()[:16]
        cache_file = cache_root / f"{interaction_path.stem}_{signature}.pt"
        if cache_file.exists():
            return torch.load(cache_file, map_location="cpu")

    if interaction_path.suffix == ".parquet":
        interaction_df = pd.read_parquet(interaction_path)
    else:
        interaction_df = pd.read_csv(interaction_path)

    output = np.zeros((len(pert_gene_to_idx), len(gene_to_idx)), dtype=np.float32)
    interaction_df = interaction_df[[source_col, target_col, value_col]].copy()
    interaction_df[source_col] = interaction_df[source_col].astype(str)
    interaction_df[target_col] = interaction_df[target_col].astype(str)
    interaction_df["source_idx"] = interaction_df[source_col].map(pert_gene_to_idx)
    interaction_df["target_idx"] = interaction_df[target_col].map(gene_to_idx)
    interaction_df = interaction_df.dropna(subset=["source_idx", "target_idx"])
    if not interaction_df.empty:
        src_idx = interaction_df["source_idx"].to_numpy(dtype=np.int64, copy=False)
        tgt_idx = interaction_df["target_idx"].to_numpy(dtype=np.int64, copy=False)
        values = interaction_df[value_col].to_numpy(dtype=np.float32, copy=False)
        output[src_idx, tgt_idx] = values
    tensor = torch.tensor(output, dtype=torch.float32)
    if cache_root is not None:
        torch.save(tensor, cache_file)
    return tensor


def _build_pcnet_random_walk_tensor(
    *,
    graph_path: str,
    dataset_name: str,
    cache_root: Path,
    pert_genes: list[str],
    gene_to_idx: dict[str, int],
    walk_steps: int,
    restart_prob: float,
) -> torch.Tensor:
    graph_file = Path(graph_path).resolve()
    if not graph_file.exists():
        raise FileNotFoundError(f"Missing PCNet graph pickle: {graph_file}")
    cache_root.mkdir(parents=True, exist_ok=True)
    gene_signature = hashlib.md5(
        ("\n".join(sorted(gene_to_idx.keys())) + "\n--\n" + "\n".join(pert_genes)).encode("utf-8")
    ).hexdigest()[:16]
    cache_file = cache_root / (
        f"pcnet_rw_{dataset_name}_steps{walk_steps}_restart{restart_prob:.3f}_{gene_signature}.pt"
    )
    if cache_file.exists():
        return torch.load(cache_file, map_location="cpu")
    with open(graph_file, "rb") as handle:
        graph = pickle.load(handle)

    name_to_nodes: dict[str, list[Any]] = defaultdict(list)
    for node_id, attrs in graph.nodes(data=True):
        gene_name = attrs.get("name")
        if gene_name is not None:
            name_to_nodes[str(gene_name)].append(node_id)

    relevant_genes = set(gene_to_idx.keys()) | set(pert_genes)
    neighbor_cache: dict[str, tuple[str, ...]] = {}
    for gene_name in relevant_genes:
        nodes = name_to_nodes.get(str(gene_name), [])
        neighbors = set()
        for node_id in nodes:
            for neighbor in graph.neighbors(node_id):
                neighbor_name = graph.nodes[neighbor].get("name")
                if neighbor_name is not None:
                    neighbors.add(str(neighbor_name))
            if hasattr(graph, "predecessors"):
                for neighbor in graph.predecessors(node_id):
                    neighbor_name = graph.nodes[neighbor].get("name")
                    if neighbor_name is not None:
                        neighbors.add(str(neighbor_name))
        neighbor_cache[str(gene_name)] = tuple(neighbors)

    output = np.zeros((len(pert_genes), len(gene_to_idx)), dtype=np.float32)
    for pert_idx, pert_gene in enumerate(pert_genes):
        frontier = {str(pert_gene): 1.0}
        accum = defaultdict(float)
        if pert_gene in gene_to_idx:
            accum[gene_to_idx[pert_gene]] += 1.0
        for _ in range(max(1, walk_steps)):
            next_frontier = defaultdict(float)
            for gene_name, mass in frontier.items():
                neighbors = neighbor_cache.get(gene_name, ())
                if not neighbors:
                    continue
                share = ((1.0 - restart_prob) * mass) / max(len(neighbors), 1)
                for neighbor_name in neighbors:
                    next_frontier[neighbor_name] += share
                next_frontier[str(pert_gene)] += restart_prob * mass
            frontier = next_frontier
            for gene_name, mass in frontier.items():
                gene_idx = gene_to_idx.get(gene_name)
                if gene_idx is not None:
                    accum[gene_idx] += mass
        if accum:
            total = sum(accum.values())
            if total > 0:
                for gene_idx, mass in accum.items():
                    output[pert_idx, gene_idx] = mass / total
    tensor = torch.tensor(output, dtype=torch.float32)
    torch.save(tensor, cache_file)
    return tensor


def _has_nonempty_deg_mask(degs: Optional[torch.Tensor]) -> bool:
    return degs is not None and degs.ndim > 0 and bool(degs.any().item())


def _build_bank_valid_mask(
    *,
    current_condition_name: Optional[str],
    bank_condition_names: Optional[list[str]],
    bank_primary_pert_names: Optional[list[str]],
    device: torch.device,
) -> Optional[torch.Tensor]:
    if current_condition_name is None or bank_condition_names is None:
        return None
    if len(bank_condition_names) == 0:
        return None

    valid_mask = torch.ones(len(bank_condition_names), dtype=torch.bool, device=device)
    excluded = False
    current_primary = condition_to_primary_pert(current_condition_name)
    for idx, bank_condition in enumerate(bank_condition_names):
        same_condition = bank_condition == current_condition_name
        same_primary = (
            bank_primary_pert_names is not None
            and idx < len(bank_primary_pert_names)
            and bank_primary_pert_names[idx] == current_primary
        )
        if same_condition or same_primary:
            valid_mask[idx] = False
            excluded = True
    return valid_mask if excluded else None


def _model_forward(
    model: torch.nn.Module,
    x: torch.Tensor,
    gene_embs: list[torch.Tensor],
    gene_pert_idx,
    *,
    bank_gene_pert_idx: Optional[torch.Tensor] = None,
    bank_deltas: Optional[torch.Tensor] = None,
    bank_valid_mask: Optional[torch.Tensor] = None,
    return_aux: bool = False,
):
    if getattr(model, "uses_perturbation_bank", False):
        return model(
            x,
            gene_embs,
            gene_pert_idx,
            bank_gene_pert_idx=bank_gene_pert_idx,
            bank_deltas=bank_deltas,
            bank_valid_mask=bank_valid_mask,
            return_aux=return_aux,
        )
    if return_aux:
        pred = model(x, gene_embs, gene_pert_idx)
        return {"pred": pred}
    return model(x, gene_embs, gene_pert_idx)


def prepare_ot_gene_pert_data(
    *,
    adata: sc.AnnData,
    train_adata: sc.AnnData,
    val_adata: sc.AnnData,
    test_adata: sc.AnnData,
    batch_size: int,
    dataset_name: str,
    ot_gene_pert_root: str,
    use_go: bool,
    use_string: bool,
    use_hig2vec: bool = False,
    hig2vec_path: Optional[str] = None,
    use_pcnet_rw: bool = False,
    pcnet_graph_path: Optional[str] = None,
    pcnet_walk_steps: int = 3,
    pcnet_restart_prob: float = 0.15,
    build_loaders: bool = True,
) -> OTGenePertArtifacts:
    modules = _load_ot_gene_pert_modules(ot_gene_pert_root)
    dataset_root = modules["root"]
    get_data = modules["data"].get_data

    adata = _ensure_gene_name_column(adata)
    train_adata = _ensure_gene_name_column(train_adata)
    val_adata = _ensure_gene_name_column(val_adata)
    test_adata = _ensure_gene_name_column(test_adata)

    gene_embs_map = _load_llm_embeddings(dataset_root)
    train_adata = _filter_conditions_with_embeddings(train_adata, gene_embs_map)
    val_adata = _filter_conditions_with_embeddings(val_adata, gene_embs_map)
    test_adata = _filter_conditions_with_embeddings(test_adata, gene_embs_map)

    genes = train_adata.var["gene_name"].astype(str).to_numpy()
    feature_ids = train_adata.var.index.astype(str).to_numpy()
    available_conditions = pd.Index(
        np.concatenate(
            [
                train_adata.obs["condition"].astype(str).unique(),
                val_adata.obs["condition"].astype(str).unique(),
                test_adata.obs["condition"].astype(str).unique(),
            ]
        )
    ).unique()
    pert_genes = sorted(
        {
            gene
            for condition in available_conditions
            if condition != "ctrl"
            for gene in condition.split("+")
            if gene != "ctrl"
        }
    )
    gene_to_idx = {gene: idx for idx, gene in enumerate(genes)}
    pert_gene_to_idx = {gene: idx for idx, gene in enumerate(pert_genes)}

    emb_dim = len(next(iter(gene_embs_map.values())))
    gene_llm = np.zeros((len(pert_genes), emb_dim), dtype=np.float32)
    for idx, gene in enumerate(pert_genes):
        gene_llm[idx] = gene_embs_map[gene]
    gene_embs_list = [torch.tensor(gene_llm, dtype=torch.float32)]

    if use_hig2vec:
        if not hig2vec_path:
            raise ValueError("use_hig2vec=True requires hig2vec_path")
        hig2vec_map = _load_hig2vec_embeddings(hig2vec_path)
        hig2vec_dim = len(next(iter(hig2vec_map.values())))
        hig2vec_tensor = np.zeros((len(pert_genes), hig2vec_dim), dtype=np.float32)
        for idx, gene in enumerate(pert_genes):
            if gene in hig2vec_map:
                hig2vec_tensor[idx] = hig2vec_map[gene]
        gene_embs_list.append(torch.tensor(hig2vec_tensor, dtype=torch.float32))

    if use_go:
        if dataset_name == "replogle_rpe1_essential_short":
            go_path = dataset_root / "dataset" / "go_replogle_rpe1_essential.csv"
        else:
            go_path = dataset_root / "dataset" / f"go_{dataset_name}.csv"
        if not go_path.exists():
            raise FileNotFoundError(f"Missing GO interaction file: {go_path}")
        gene_embs_list.append(
            _load_interaction_tensor(
                go_path,
                source_col="source",
                target_col="target",
                value_col="importance",
                pert_gene_to_idx=pert_gene_to_idx,
                gene_to_idx=gene_to_idx,
                cache_root=dataset_root / "dataset" / "interaction_cache",
            )
        )

    if use_string:
        string_path = dataset_root / "dataset" / "string_db.parquet"
        if not string_path.exists():
            raise FileNotFoundError(f"Missing STRING interaction file: {string_path}")
        gene_string = _load_interaction_tensor(
            string_path,
            source_col="regulator",
            target_col="target",
            value_col="weight",
            pert_gene_to_idx=pert_gene_to_idx,
            gene_to_idx=gene_to_idx,
            cache_root=dataset_root / "dataset" / "interaction_cache",
        )
        max_abs = gene_string.abs().max().item()
        if max_abs > 0:
            gene_string = gene_string / max_abs
        gene_embs_list.append(gene_string)

    if use_pcnet_rw:
        if not pcnet_graph_path:
            raise ValueError("use_pcnet_rw=True requires pcnet_graph_path")
        gene_embs_list.append(
            _build_pcnet_random_walk_tensor(
                graph_path=pcnet_graph_path,
                dataset_name=dataset_name,
                cache_root=dataset_root / "dataset" / "pcnet_cache",
                pert_genes=pert_genes,
                gene_to_idx=gene_to_idx,
                walk_steps=pcnet_walk_steps,
                restart_prob=pcnet_restart_prob,
            )
        )

    # DE supervision is deliberately derived from the training split only.
    # The same masks are attached to validation/test loader records so they
    # cannot influence model inputs or retrieval weights. Final benchmark DE
    # metrics are computed separately by the evaluation code.
    train_de_genes = _build_de_gene_masks(train_adata, list(feature_ids))
    gene_pert_idx = {
        str(condition): [pert_gene_to_idx[gene] for gene in str(condition).split("+") if gene != "ctrl"]
        for condition in available_conditions
        if condition != "ctrl"
    }

    def _build_loader(split_adata: sc.AnnData, *, loader_batch_size: Optional[int]):
        split_ctrl = split_adata[split_adata.obs["condition"] == "ctrl"].copy()
        split_pert = split_adata[split_adata.obs["condition"] != "ctrl"].copy()
        split_perts = split_pert.obs["condition"].astype(str).unique()
        split_de_genes = None
        if train_de_genes is not None:
            empty_mask = np.zeros(len(feature_ids), dtype=bool)
            split_de_genes = {
                str(condition): train_de_genes.get(str(condition), empty_mask)
                for condition in split_perts
            }
        return get_data(
            split_ctrl,
            split_pert,
            gene_pert_idx,
            split_de_genes,
            split_perts,
            batch_size=loader_batch_size,
            max_batch_size=None,
        )

    train_bank_conditions = [
        condition for condition in train_adata.obs["condition"].astype(str).unique()
        if condition != "ctrl"
    ]

    return OTGenePertArtifacts(
        modules=modules,
        gene_embs_list=gene_embs_list,
        train_loader=_build_loader(train_adata, loader_batch_size=batch_size) if build_loaders else None,
        val_loader=_build_loader(val_adata, loader_batch_size=batch_size) if build_loaders else None,
        test_loader=_build_loader(test_adata, loader_batch_size=None) if build_loaders else None,
        use_go=use_go,
        use_string=use_string,
        train_ctrl_mean=(
            torch.tensor(
                _adata_mean_vector(train_adata[train_adata.obs["condition"].astype(str) == "ctrl"]),
                dtype=torch.float32,
            )
            if (train_adata.obs["condition"].astype(str) == "ctrl").any()
            else None
        ),
        bank_gene_pert_idx=torch.tensor(
            [gene_pert_idx[condition][0] for condition in train_bank_conditions],
            dtype=torch.long,
        )
        if train_bank_conditions
        else None,
        bank_deltas=(
            torch.tensor(
                np.stack(
                    [
                        _adata_mean_vector(train_adata[train_adata.obs["condition"].astype(str) == condition])
                        - _adata_mean_vector(train_adata[train_adata.obs["condition"].astype(str) == "ctrl"])
                        for condition in train_bank_conditions
                    ],
                    axis=0,
                ),
                dtype=torch.float32,
            )
            if train_bank_conditions
            else None
        ),
        bank_de_masks=(
            torch.tensor(
                np.stack(
                    [
                        train_de_genes.get(
                            condition,
                            np.zeros(len(feature_ids), dtype=bool),
                        )
                        for condition in train_bank_conditions
                    ],
                    axis=0,
                ),
                dtype=torch.bool,
            )
            if train_bank_conditions and train_de_genes is not None
            else None
        ),
        bank_condition_names=train_bank_conditions if train_bank_conditions else None,
        bank_primary_pert_names=[condition_to_primary_pert(condition) for condition in train_bank_conditions] if train_bank_conditions else None,
        pert_gene_names=list(pert_genes),
    )


def build_ot_gene_pert_model(
    artifacts: OTGenePertArtifacts,
    *,
    n_genes: int,
    ablation_model: Optional[str],
    model_type: str = "flexible_embs",
    hidden_dim: int = 128,
    latent_dim: int = 96,
    noise_dim: int = 16,
    low_rank: int = 128,
    dropout: float = 0.05,
    lora_rank: int = 16,
    retrieval_topk: int = 8,
    retrieval_temperature: float = 0.2,
    retrieval_mode: str = "topk",
    retrieval_alpha: float = 1.5,
    learn_retrieval_alpha: bool = False,
    retrieval_alpha_min: float = 1.1,
    retrieval_alpha_max: float = 2.0,
    entmax_bisection_iterations: int = 50,
    graph_mix_layers: int = 2,
    graph_mix_topk: int = 8,
    graph_mix_temperature: float = 0.2,
    od_rsr_candidate_topk_per_source: int = 16,
    od_rsr_candidate_pool_size: int = 64,
    od_rsr_max_selected: int = 8,
    od_rsr_key_dim: int = 128,
    od_rsr_response_dim: int = 64,
    signed_retrieval_mode: str = "none",
    signed_negative_ratio_max: float = 2.0,
    signed_negative_ratio_init: float = 0.05,
    signed_head_dim: int = 64,
) -> torch.nn.Module:
    print(f"[ OTGenePert ] build_model type={model_type} n_genes={n_genes} sources={len(artifacts.gene_embs_list)}", flush=True)
    external_model = artifacts.modules["model"]

    x_latent_dim = 64
    pert_latent_dim = 64
    flexible_noise_dim = 10
    n_layers_weight_net = 1
    weight_embs = True
    weight_genes = True

    if model_type == "metric_residual":
        pert_input_dims = [int(embedding.shape[1]) for embedding in artifacts.gene_embs_list]
        model = RepoMetricAlignedResidualPerturbationModel(
            n_genes=n_genes,
            pert_input_dims=pert_input_dims,
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
            pert_latent_dim=pert_latent_dim,
            noise_dim=noise_dim,
            low_rank=low_rank,
            lora_rank=lora_rank,
            dropout=dropout,
        )
        print("[ OTGenePert ] build_model_done metric_residual", flush=True)
        return model
    if model_type == "multisource_lora":
        pert_input_dims = [int(embedding.shape[1]) for embedding in artifacts.gene_embs_list]
        model = MultiSourceLoRAPerturbationModel(
            n_genes=n_genes,
            pert_input_dims=pert_input_dims,
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
            pert_latent_dim=pert_latent_dim,
            noise_dim=noise_dim,
            low_rank=low_rank,
            lora_rank=lora_rank,
            dropout=dropout,
        )
        print("[ OTGenePert ] build_model_done multisource_lora", flush=True)
        return model
    if model_type == "sourcewise_lowrank_residual":
        pert_input_dims = [int(embedding.shape[1]) for embedding in artifacts.gene_embs_list]
        model = SourcewiseLowRankResidualModel(
            n_genes=n_genes,
            pert_input_dims=pert_input_dims,
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
            pert_latent_dim=pert_latent_dim,
            noise_dim=noise_dim,
            low_rank=low_rank,
            lora_rank=lora_rank,
            dropout=dropout,
        )
        print("[ OTGenePert ] build_model_done sourcewise_lowrank_residual", flush=True)
        return model
    if model_type == "retrieval_prior_sourcewise_lowrank":
        pert_input_dims = [int(embedding.shape[1]) for embedding in artifacts.gene_embs_list]
        model = RetrievalPriorSourcewiseLowRankModel(
            n_genes=n_genes,
            pert_input_dims=pert_input_dims,
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
            pert_latent_dim=pert_latent_dim,
            noise_dim=noise_dim,
            low_rank=low_rank,
            lora_rank=lora_rank,
            dropout=dropout,
            retrieval_topk=retrieval_topk,
            retrieval_temperature=retrieval_temperature,
            retrieval_mode=retrieval_mode,
            retrieval_alpha=retrieval_alpha,
            learn_retrieval_alpha=learn_retrieval_alpha,
            retrieval_alpha_min=retrieval_alpha_min,
            retrieval_alpha_max=retrieval_alpha_max,
            entmax_bisection_iterations=entmax_bisection_iterations,
        )
        print("[ OTGenePert ] build_model_done retrieval_prior_sourcewise_lowrank", flush=True)
        return model
    if model_type == "retrieval_graph_mixed_prior_sourcewise_lowrank":
        pert_input_dims = [int(embedding.shape[1]) for embedding in artifacts.gene_embs_list]
        model = RetrievalGraphMixedPriorSourcewiseLowRankModel(
            n_genes=n_genes,
            pert_input_dims=pert_input_dims,
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
            pert_latent_dim=pert_latent_dim,
            noise_dim=noise_dim,
            low_rank=low_rank,
            lora_rank=lora_rank,
            dropout=dropout,
            retrieval_topk=retrieval_topk,
            retrieval_temperature=retrieval_temperature,
            retrieval_mode=retrieval_mode,
            graph_mix_layers=graph_mix_layers,
            graph_mix_topk=graph_mix_topk,
            graph_mix_temperature=graph_mix_temperature,
        )
        print("[ OTGenePert ] build_model_done retrieval_graph_mixed_prior_sourcewise_lowrank", flush=True)
        return model
    if model_type == "retrieval_no_prior_sourcewise_lowrank":
        pert_input_dims = [int(embedding.shape[1]) for embedding in artifacts.gene_embs_list]
        model = RetrievalNoPriorSourcewiseLowRankModel(
            n_genes=n_genes,
            pert_input_dims=pert_input_dims,
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
            pert_latent_dim=pert_latent_dim,
            noise_dim=noise_dim,
            low_rank=low_rank,
            lora_rank=lora_rank,
            dropout=dropout,
            retrieval_topk=retrieval_topk,
            retrieval_temperature=retrieval_temperature,
            retrieval_mode=retrieval_mode,
        )
        print("[ OTGenePert ] build_model_done retrieval_no_prior_sourcewise_lowrank", flush=True)
        return model
    if model_type == "retrieval_only_delta":
        pert_input_dims = [int(embedding.shape[1]) for embedding in artifacts.gene_embs_list]
        model = RetrievalOnlyDeltaModel(
            n_genes=n_genes,
            pert_input_dims=pert_input_dims,
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
            pert_latent_dim=pert_latent_dim,
            noise_dim=noise_dim,
            low_rank=low_rank,
            lora_rank=lora_rank,
            dropout=dropout,
            retrieval_topk=retrieval_topk,
            retrieval_temperature=retrieval_temperature,
            retrieval_mode=retrieval_mode,
            retrieval_alpha=retrieval_alpha,
            learn_retrieval_alpha=learn_retrieval_alpha,
            retrieval_alpha_min=retrieval_alpha_min,
            retrieval_alpha_max=retrieval_alpha_max,
            entmax_bisection_iterations=entmax_bisection_iterations,
        )
        print("[ OTGenePert ] build_model_done retrieval_only_delta", flush=True)
        return model
    if model_type == "retrieval_uniform_fusion_sourcewise_lowrank":
        pert_input_dims = [int(embedding.shape[1]) for embedding in artifacts.gene_embs_list]
        model = RetrievalUniformFusionSourcewiseLowRankModel(
            n_genes=n_genes,
            pert_input_dims=pert_input_dims,
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
            pert_latent_dim=pert_latent_dim,
            noise_dim=noise_dim,
            low_rank=low_rank,
            lora_rank=lora_rank,
            dropout=dropout,
            retrieval_topk=retrieval_topk,
            retrieval_temperature=retrieval_temperature,
            retrieval_mode=retrieval_mode,
        )
        print("[ OTGenePert ] build_model_done retrieval_uniform_fusion_sourcewise_lowrank", flush=True)
        return model
    if model_type == "retrieval_composed_delta":
        pert_input_dims = [int(embedding.shape[1]) for embedding in artifacts.gene_embs_list]
        model = RetrievalComposedDeltaModel(
            n_genes=n_genes,
            pert_input_dims=pert_input_dims,
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
            pert_latent_dim=pert_latent_dim,
            noise_dim=noise_dim,
            low_rank=low_rank,
            lora_rank=lora_rank,
            dropout=dropout,
            retrieval_topk=retrieval_topk,
            retrieval_temperature=retrieval_temperature,
            retrieval_mode=retrieval_mode,
            signed_retrieval_mode=signed_retrieval_mode,
            signed_negative_ratio_max=signed_negative_ratio_max,
            signed_negative_ratio_init=signed_negative_ratio_init,
            signed_head_dim=signed_head_dim,
        )
        print("[ OTGenePert ] build_model_done retrieval_composed_delta", flush=True)
        return model
    if model_type == "retrieval_composed_delta_entmax":
        pert_input_dims = [int(embedding.shape[1]) for embedding in artifacts.gene_embs_list]
        model = RetrievalComposedDeltaEntmaxModel(
            n_genes=n_genes,
            pert_input_dims=pert_input_dims,
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
            pert_latent_dim=pert_latent_dim,
            noise_dim=noise_dim,
            low_rank=low_rank,
            lora_rank=lora_rank,
            dropout=dropout,
            retrieval_temperature=retrieval_temperature,
            retrieval_alpha=retrieval_alpha,
            learn_retrieval_alpha=learn_retrieval_alpha,
            retrieval_alpha_min=retrieval_alpha_min,
            retrieval_alpha_max=retrieval_alpha_max,
            entmax_bisection_iterations=entmax_bisection_iterations,
            signed_retrieval_mode=signed_retrieval_mode,
            signed_negative_ratio_max=signed_negative_ratio_max,
            signed_negative_ratio_init=signed_negative_ratio_init,
            signed_head_dim=signed_head_dim,
        )
        print(
            "[ OTGenePert ] build_model_done retrieval_composed_delta_entmax "
            f"alpha={retrieval_alpha} learn_alpha={learn_retrieval_alpha}",
            flush=True,
        )
        return model
    if model_type == "retrieval_composed_od_rsr":
        pert_input_dims = [int(embedding.shape[1]) for embedding in artifacts.gene_embs_list]
        model = RetrievalComposedODRSRModel(
            n_genes=n_genes,
            pert_input_dims=pert_input_dims,
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
            noise_dim=noise_dim,
            low_rank=low_rank,
            lora_rank=lora_rank,
            dropout=dropout,
            retrieval_temperature=retrieval_temperature,
            retrieval_alpha=retrieval_alpha,
            learn_retrieval_alpha=learn_retrieval_alpha,
            retrieval_alpha_min=retrieval_alpha_min,
            retrieval_alpha_max=retrieval_alpha_max,
            entmax_bisection_iterations=entmax_bisection_iterations,
            candidate_topk_per_source=od_rsr_candidate_topk_per_source,
            candidate_pool_size=od_rsr_candidate_pool_size,
            max_selected=od_rsr_max_selected,
            key_dim=od_rsr_key_dim,
            response_dim=od_rsr_response_dim,
        )
        print(
            "[ OTGenePert ] build_model_done retrieval_composed_od_rsr "
            f"pool={od_rsr_candidate_pool_size} max_selected={od_rsr_max_selected}",
            flush=True,
        )
        return model
    if model_type == "source_attention_hyper_lora":
        pert_input_dims = [int(embedding.shape[1]) for embedding in artifacts.gene_embs_list]
        model = SourceAttentionHyperLoRAModel(
            n_genes=n_genes,
            pert_input_dims=pert_input_dims,
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
            pert_latent_dim=pert_latent_dim,
            noise_dim=noise_dim,
            low_rank=low_rank,
            lora_rank=lora_rank,
            dropout=dropout,
        )
        print("[ OTGenePert ] build_model_done source_attention_hyper_lora", flush=True)
        return model

    encoder = external_model.MLP(n_genes + pert_latent_dim, [128, 128], x_latent_dim)
    decoder = external_model.MLP(x_latent_dim + pert_latent_dim + flexible_noise_dim, [128, 128], n_genes)
    embs_weight_net = (
        external_model.MLP(
            pert_latent_dim,
            None if n_layers_weight_net == 1 else [pert_latent_dim] * (n_layers_weight_net - 1),
            1,
        )
        if weight_embs
        else None
    )
    gene_weight_net = (
        external_model.MLP(
            pert_latent_dim,
            None if n_layers_weight_net == 1 else [pert_latent_dim] * (n_layers_weight_net - 1),
            1,
        )
        if weight_genes
        else None
    )

    pert_adapters = [
        external_model.MLP(int(embedding.shape[1]), [128], pert_latent_dim)
        for embedding in artifacts.gene_embs_list
    ]

    generator = external_model.ModelFlexibleEmbs(
        encoder,
        decoder,
        pert_adapters,
        gene_weight_net,
        embs_weight_net,
        flexible_noise_dim,
        x_latent_dim,
        pert_latent_dim,
    )
    print("[ OTGenePert ] build_model_done flexible_embs", flush=True)
    return generator


def _load_or_build_od_rsr_oracle(
    *,
    model: torch.nn.Module,
    artifacts: OTGenePertArtifacts,
    gene_embs: list[torch.Tensor],
    global_ctrl_mean: torch.Tensor,
    device: torch.device,
    cache_path: Optional[str],
    candidate_topk_per_source: int,
    candidate_pool_size: int,
    max_selected: int,
    lambda_k: float,
    huber_weight: float,
    correlation_weight: float,
    magnitude_weight: float,
    fit_iterations: int,
) -> dict[str, Any]:
    if cache_path:
        path = Path(cache_path).expanduser().resolve()
        if path.is_file():
            cached = torch.load(path, map_location="cpu")
            expected_settings = {
                "candidate_topk_per_source": int(candidate_topk_per_source),
                "candidate_pool_size": int(candidate_pool_size),
                "max_selected": int(max_selected),
                "lambda_k": float(lambda_k),
                "huber_weight": float(huber_weight),
                "correlation_weight": float(correlation_weight),
                "magnitude_weight": float(magnitude_weight),
                "fit_iterations": int(fit_iterations),
            }
            cached_settings = cached.get("settings", {}) if isinstance(cached, dict) else {}
            settings_match = all(
                cached_settings.get(key) == value
                for key, value in expected_settings.items()
            )
            if (
                isinstance(cached, dict)
                and cached.get("schema_version") == 1
                and settings_match
            ):
                print(f"[ OTGenePert ] od_rsr_oracle_cache=reuse path={path}", flush=True)
                return cached
            print(f"[ OTGenePert ] od_rsr_oracle_cache=stale_or_incompatible path={path}", flush=True)
    if (
        artifacts.bank_gene_pert_idx is None
        or artifacts.bank_deltas is None
        or not artifacts.bank_condition_names
    ):
        return {"schema_version": 1, "records": {}, "settings": {}}
    print("[ OTGenePert ] od_rsr_oracle_cache=build", flush=True)
    cache = build_od_rsr_oracle_cache(
        model,
        gene_embs=gene_embs,
        bank_gene_pert_idx=artifacts.bank_gene_pert_idx.to(device),
        bank_deltas=artifacts.bank_deltas.to(device),
        bank_condition_names=artifacts.bank_condition_names,
        bank_primary_pert_names=artifacts.bank_primary_pert_names,
        control_x=global_ctrl_mean.unsqueeze(0).to(device),
        build_valid_mask=_build_bank_valid_mask,
        candidate_topk_per_source=candidate_topk_per_source,
        candidate_pool_size=candidate_pool_size,
        max_selected=max_selected,
        lambda_k=lambda_k,
        huber_weight=huber_weight,
        correlation_weight=correlation_weight,
        magnitude_weight=magnitude_weight,
        fit_iterations=fit_iterations,
    )
    if cache_path:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(cache, path)
        print(f"[ OTGenePert ] od_rsr_oracle_cache=write path={path}", flush=True)
    return cache


def _pretrain_od_rsr_selector(
    *,
    model: torch.nn.Module,
    cache: dict[str, Any],
    gene_embs: list[torch.Tensor],
    bank_gene_pert_idx: torch.Tensor,
    bank_deltas: torch.Tensor,
    bank_condition_names: list[str],
    global_ctrl_mean: torch.Tensor,
    device: torch.device,
    epochs: int,
    lr: float,
    temperature: float,
) -> dict[str, float]:
    records = cache.get("records", {})
    if epochs <= 0 or not records:
        return {}
    params = list(model.od_rsr_parameters())
    if hasattr(model, "metric_learning_parameters"):
        params.extend(model.metric_learning_parameters())
    unique_params = list({id(parameter): parameter for parameter in params}.values())
    optimizer = torch.optim.Adam(unique_params, lr=lr)
    history: dict[str, list[float]] = defaultdict(list)
    for epoch in range(epochs):
        model.train()
        order = list(records)
        random.shuffle(order)
        totals = defaultdict(float)
        for condition in order:
            record = records[condition]
            bank_index = int(record["query_bank_index"])
            query_idx = bank_gene_pert_idx[bank_index : bank_index + 1]
            target_delta = bank_deltas[bank_index]
            optimizer.zero_grad(set_to_none=True)
            losses = model.od_rsr_teacher_forced_loss(
                x=global_ctrl_mean.unsqueeze(0),
                gene_embs=gene_embs,
                query_idx=query_idx,
                bank_gene_pert_idx=bank_gene_pert_idx,
                bank_deltas=bank_deltas,
                record=record,
                target_delta=target_delta,
                temperature=temperature,
            )
            losses["total"].backward()
            optimizer.step()
            for name, value in losses.items():
                totals[name] += float(value.detach().item())
        count = max(len(order), 1)
        for name in ("total", "rank", "weight", "response"):
            history[f"od_rsr_pretrain_{name}"].append(totals[name] / count)
        print(
            "[ OTGenePert ODRSRPretrain ] "
            f"epoch={epoch + 1}/{epochs} loss={history['od_rsr_pretrain_total'][-1]:.4f} "
            f"rank={history['od_rsr_pretrain_rank'][-1]:.4f} "
            f"response={history['od_rsr_pretrain_response'][-1]:.4f}",
            flush=True,
        )
    return {name: values[-1] for name, values in history.items()} | {
        "od_rsr_pretrain_total_initial": history["od_rsr_pretrain_total"][0],
        "od_rsr_pretrain_total_final": history["od_rsr_pretrain_total"][-1],
    }


def train_ot_gene_pert_model(
    artifacts: OTGenePertArtifacts,
    model: torch.nn.Module,
    *,
    train_loader: Any,
    val_loader: Any,
    gene_embs: list[torch.Tensor],
    device: torch.device,
    max_epochs: int,
    early_stop_patience: int,
    lr: float,
    weight_decay: float,
    de_genes_coeff: float = 2.0,
    mean_mse_coeff: float = 0.3,
    pretrain_epochs: int = 10,
    pretrain_lr: float = 1e-3,
    recon_coeff: float = 0.01,
    use_sinkhorn_loss: bool = True,
    only_sinkhorn_val: bool = False,
    separate_deg_loss: bool = True,
    pointwise_coeff: float = 0.0,
    delta_cosine_coeff: float = 0.0,
    delta_cosine_de_coeff: float = 0.0,
    retrieved_prior_coeff: float = 0.0,
    de_gate_supervision_coeff: float = 0.0,
    retrieval_pretrain_epochs: int = 0,
    retrieval_pretrain_lr: float = 1e-3,
    retrieval_pretrain_mse_coeff: float = 1.0,
    retrieval_pretrain_cosine_coeff: float = 1.0,
    retrieval_pretrain_magnitude_coeff: float = 0.1,
    retrieval_pretrain_de_reconstruction_coeff: float = 0.0,
    retrieval_pretrain_de_delta_pearson_coeff: float = 0.0,
    signed_overlap_coeff: float = 0.0,
    final_de_reconstruction_coeff: float = 0.0,
    final_de_delta_pearson_coeff: float = 0.0,
    metric_pretrain_epochs: int = 0,
    metric_pretrain_lr: float = 1e-3,
    metric_pretrain_ranking_coeff: float = 0.0,
    metric_pretrain_ranking_margin: float = 0.05,
    metric_pretrain_ranking_topk: int = 5,
    freeze_metric_after_pretrain: bool = False,
    od_rsr_pretrain_epochs: int = 0,
    od_rsr_pretrain_lr: float = 1e-3,
    od_rsr_pretrain_temperature: float = 1.0,
    od_rsr_final_loss_coeff: float = 0.0,
    od_rsr_oracle_cache_path: Optional[str] = None,
    od_rsr_candidate_topk_per_source: int = 16,
    od_rsr_candidate_pool_size: int = 64,
    od_rsr_max_selected: int = 8,
    od_rsr_key_dim: int = 128,
    od_rsr_response_dim: int = 64,
    od_rsr_oracle_lambda_k: float = 0.01,
    od_rsr_oracle_huber_weight: float = 1.0,
    od_rsr_oracle_correlation_weight: float = 1.0,
    od_rsr_oracle_magnitude_weight: float = 0.1,
    od_rsr_oracle_fit_iterations: int = 20,
) -> tuple[torch.nn.Module, dict[str, list[float]]]:
    loss_utils = artifacts.modules["utils"]
    mse = loss_utils.mse
    sinkhorn_loss = loss_utils.SinkhornLoss

    print("[ OTGenePert ] trainer_init", flush=True)
    model = model.to(device)
    print(f"[ OTGenePert ] model_on_device={next(model.parameters()).device}", flush=True)
    gene_embs = [embedding.to(device) for embedding in gene_embs]
    print(f"[ OTGenePert ] source_tensors={len(gene_embs)}", flush=True)
    global_ctrl_mean = artifacts.train_ctrl_mean.to(device) if artifacts.train_ctrl_mean is not None else None
    bank_gene_pert_idx = artifacts.bank_gene_pert_idx.to(device) if artifacts.bank_gene_pert_idx is not None else None
    bank_deltas = artifacts.bank_deltas.to(device) if artifacts.bank_deltas is not None else None
    bank_de_masks = getattr(artifacts, "bank_de_masks", None)
    bank_condition_names = artifacts.bank_condition_names
    bank_primary_pert_names = artifacts.bank_primary_pert_names
    od_rsr_cache: dict[str, Any] = {"records": {}}
    if hasattr(model, "od_rsr_teacher_forced_loss") and global_ctrl_mean is not None:
        od_rsr_cache = _load_or_build_od_rsr_oracle(
            model=model,
            artifacts=artifacts,
            gene_embs=gene_embs,
            global_ctrl_mean=global_ctrl_mean,
            device=device,
            cache_path=od_rsr_oracle_cache_path,
            candidate_topk_per_source=od_rsr_candidate_topk_per_source,
            candidate_pool_size=od_rsr_candidate_pool_size,
            max_selected=od_rsr_max_selected,
            lambda_k=od_rsr_oracle_lambda_k,
            huber_weight=od_rsr_oracle_huber_weight,
            correlation_weight=od_rsr_oracle_correlation_weight,
            magnitude_weight=od_rsr_oracle_magnitude_weight,
            fit_iterations=od_rsr_oracle_fit_iterations,
        )
    od_rsr_stats = {}
    if (
        hasattr(model, "od_rsr_teacher_forced_loss")
        and bank_gene_pert_idx is not None
        and bank_deltas is not None
        and bank_condition_names
    ):
        od_rsr_stats = _pretrain_od_rsr_selector(
            model=model,
            cache=od_rsr_cache,
            gene_embs=gene_embs,
            bank_gene_pert_idx=bank_gene_pert_idx,
            bank_deltas=bank_deltas,
            bank_condition_names=bank_condition_names,
            global_ctrl_mean=global_ctrl_mean,
            device=device,
            epochs=od_rsr_pretrain_epochs,
            lr=od_rsr_pretrain_lr,
            temperature=od_rsr_pretrain_temperature,
        )

    if hasattr(model, "reconstruction_parameters"):
        pretrain_params = list(model.reconstruction_parameters())
    else:
        pretrain_params = list(model.encoder.parameters()) + list(model.decoder.parameters())
    print(f"[ OTGenePert ] pretrain_params={sum(p.numel() for p in pretrain_params)}", flush=True)
    optimizer_pretrain = torch.optim.Adam(params=pretrain_params, lr=pretrain_lr)
    pretrain_pbar = tqdm(range(pretrain_epochs), desc="[ OTGenePert Pretrain ]")
    for _ in pretrain_pbar:
        model.train()
        indices = list(range(len(train_loader)))
        random.shuffle(indices)
        loss_epoch = 0.0
        for idx in indices:
            x, _, y, _, _ = train_loader[idx]
            x = x.to(device)
            y = y.to(device)
            x_y = torch.cat([x, y], dim=0)
            optimizer_pretrain.zero_grad(set_to_none=True)
            x_y_recon = _model_forward(
                model,
                x_y,
                gene_embs,
                None,
                bank_gene_pert_idx=bank_gene_pert_idx,
                bank_deltas=bank_deltas,
            )
            loss = mse(x_y, x_y_recon)
            loss.backward()
            optimizer_pretrain.step()
            loss_epoch += float(loss.item())
        pretrain_pbar.set_postfix({"loss": f"{(loss_epoch / max(len(train_loader), 1)):.3f}"})

    retrieval_pretrain_stats = _pretrain_retrieval_prior(
        model=model,
        gene_embs=gene_embs,
        bank_gene_pert_idx=bank_gene_pert_idx,
        bank_deltas=bank_deltas,
        bank_de_masks=bank_de_masks,
        bank_condition_names=bank_condition_names,
        bank_primary_pert_names=bank_primary_pert_names,
        global_ctrl_mean=global_ctrl_mean,
        device=device,
        epochs=retrieval_pretrain_epochs,
        lr=retrieval_pretrain_lr,
        mse_coeff=retrieval_pretrain_mse_coeff,
        cosine_coeff=retrieval_pretrain_cosine_coeff,
        magnitude_coeff=retrieval_pretrain_magnitude_coeff,
        de_reconstruction_coeff=retrieval_pretrain_de_reconstruction_coeff,
        de_delta_pearson_coeff=retrieval_pretrain_de_delta_pearson_coeff,
        signed_overlap_coeff=signed_overlap_coeff,
    )
    if retrieval_pretrain_stats:
        print(
            "[ OTGenePert ] retrieval_pretrain "
            f"loss_initial={retrieval_pretrain_stats['retrieval_pretrain_loss_initial']:.4f} "
            f"loss_final={retrieval_pretrain_stats['retrieval_pretrain_loss_final']:.4f} "
            f"cos_final={retrieval_pretrain_stats['retrieval_pretrain_cosine_final']:.4f} "
            f"mag_final={retrieval_pretrain_stats['retrieval_pretrain_magnitude_final']:.4f}",
            flush=True,
        )

    metric_pretrain_stats = _pretrain_retrieval_metric(
        model=model,
        gene_embs=gene_embs,
        bank_gene_pert_idx=bank_gene_pert_idx,
        bank_deltas=bank_deltas,
        global_ctrl_mean=global_ctrl_mean,
        device=device,
        epochs=metric_pretrain_epochs,
        lr=metric_pretrain_lr,
        weight_decay=weight_decay,
        ranking_coeff=metric_pretrain_ranking_coeff,
        ranking_margin=metric_pretrain_ranking_margin,
        ranking_topk=metric_pretrain_ranking_topk,
    )
    if metric_pretrain_stats:
        print(
            "[ OTGenePert ] metric_pretrain "
            f"loss_initial={metric_pretrain_stats['metric_pretrain_loss_initial']:.4f} "
            f"loss_final={metric_pretrain_stats['metric_pretrain_loss_final']:.4f} "
            f"rank_final={metric_pretrain_stats['metric_pretrain_ranking_loss_final']:.4f}",
            flush=True,
        )
    if (metric_pretrain_stats or retrieval_pretrain_stats) and freeze_metric_after_pretrain and hasattr(model, "set_metric_learning_frozen"):
        model.set_metric_learning_frozen(True)
        print("[ OTGenePert ] retrieval_metric_frozen=true", flush=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.2)

    best_val_loss = float("inf")
    best_model_state = copy.deepcopy(model.state_dict())
    no_improve_epochs = 0
    history = {"train_loss": [], "val_loss": []}
    if retrieval_pretrain_stats:
        history["retrieval_pretrain_loss"] = [
            retrieval_pretrain_stats["retrieval_pretrain_loss_initial"],
            retrieval_pretrain_stats["retrieval_pretrain_loss_final"],
        ]
        history["retrieval_pretrain_mse"] = [retrieval_pretrain_stats["retrieval_pretrain_mse_final"]]
        history["retrieval_pretrain_cosine"] = [retrieval_pretrain_stats["retrieval_pretrain_cosine_final"]]
        history["retrieval_pretrain_magnitude"] = [retrieval_pretrain_stats["retrieval_pretrain_magnitude_final"]]
        for history_key in (
            "retrieval_pretrain_all_loss",
            "retrieval_pretrain_de_loss",
            "retrieval_pretrain_de_reconstruction",
            "retrieval_pretrain_de_delta_pearson",
            "retrieval_pretrain_signed_overlap",
        ):
            suffix = history_key.removeprefix("retrieval_pretrain_")
            if history_key.endswith("_loss"):
                history[history_key] = [
                    retrieval_pretrain_stats[f"retrieval_pretrain_{suffix}_initial"],
                    retrieval_pretrain_stats[f"retrieval_pretrain_{suffix}_final"],
                ]
            else:
                history[history_key] = [
                    retrieval_pretrain_stats[f"{history_key}_final"]
                ]
    if metric_pretrain_stats:
        history["metric_pretrain_loss"] = [
            metric_pretrain_stats["metric_pretrain_loss_initial"],
            metric_pretrain_stats["metric_pretrain_loss_final"],
        ]
        history["metric_pretrain_gram_loss"] = [
            metric_pretrain_stats["metric_pretrain_gram_loss_initial"],
            metric_pretrain_stats["metric_pretrain_gram_loss_final"],
        ]
        history["metric_pretrain_ranking_loss"] = [
            metric_pretrain_stats["metric_pretrain_ranking_loss_initial"],
            metric_pretrain_stats["metric_pretrain_ranking_loss_final"],
        ]
    if od_rsr_stats:
        for key, value in od_rsr_stats.items():
            history[key] = [float(value)]

    pbar = tqdm(range(max_epochs), desc="[ OTGenePert Train ]")
    for _ in pbar:
        model.train()
        total_train_loss = 0.0
        num_train_batches = 0
        total_train_all_reconstruction = 0.0
        total_train_de_reconstruction = 0.0
        total_train_de_delta_pearson = 0.0
        total_train_signed_overlap = 0.0
        total_train_od_rsr_loss = 0.0

        indices = list(range(len(train_loader)))
        random.shuffle(indices)
        logged_retrieval_debug = False
        for idx in indices:
            x, gene_pert_idx, y, degs, pert_name = train_loader[idx]
            x = x.to(device)
            y = y.to(device)
            degs = degs.bool().to(device) if degs is not None else None
            current_condition_name = str(pert_name) if pert_name is not None else None
            bank_valid_mask = _build_bank_valid_mask(
                current_condition_name=current_condition_name,
                bank_condition_names=bank_condition_names,
                bank_primary_pert_names=bank_primary_pert_names,
                device=device,
            )

            optimizer.zero_grad(set_to_none=True)
            model_out = _model_forward(
                model,
                x,
                gene_embs,
                gene_pert_idx,
                bank_gene_pert_idx=bank_gene_pert_idx,
                bank_deltas=bank_deltas,
                bank_valid_mask=bank_valid_mask,
                return_aux=True,
            )
            pred = model_out["pred"]
            od_rsr_loss_value = pred.sum() * 0.0
            if (
                od_rsr_final_loss_coeff > 0
                and hasattr(model, "od_rsr_teacher_forced_loss")
                and bank_gene_pert_idx is not None
                and bank_deltas is not None
                and current_condition_name in od_rsr_cache.get("records", {})
            ):
                record = od_rsr_cache["records"][current_condition_name]
                od_rsr_query_bank_index = int(record["query_bank_index"])
                od_rsr_terms = model.od_rsr_teacher_forced_loss(
                    x=x,
                    gene_embs=gene_embs,
                    query_idx=gene_pert_idx,
                    bank_gene_pert_idx=bank_gene_pert_idx,
                    bank_deltas=bank_deltas,
                    record=record,
                    target_delta=bank_deltas[od_rsr_query_bank_index],
                    temperature=od_rsr_pretrain_temperature,
                )
                od_rsr_loss_value = od_rsr_terms["total"]
            if not logged_retrieval_debug and "retrieval_debug" in model_out:
                debug = model_out["retrieval_debug"]
                debug_top_indices = debug.get("top_indices", [])
                debug_top_conditions = [
                    bank_condition_names[index]
                    for index in debug_top_indices
                    if bank_condition_names is not None and 0 <= index < len(bank_condition_names)
                ]
                print(
                    "[ OTGenePert ][ retrieval_debug ] "
                    f"pert={current_condition_name} "
                    f"self_match_would_have_occurred={debug.get('self_match_would_have_occurred')} "
                    f"excluded_count={debug.get('excluded_count')} "
                    f"support_size={debug.get('support_size')} "
                    f"max_weight={debug.get('max_weight')} "
                    f"entropy={debug.get('weight_entropy')} "
                    f"effective_neighbors={debug.get('effective_neighbor_count')} "
                    f"response_disagreement={debug.get('response_disagreement')} "
                    f"signed_mode={debug.get('retrieval_mode')} "
                    f"negative_ratio={debug.get('negative_ratio')} "
                    f"positive_support={debug.get('positive_support_size')} "
                    f"negative_support={debug.get('negative_support_size')} "
                    f"alpha={debug.get('retrieval_alpha')} "
                    f"top_conditions={debug_top_conditions} "
                    f"top_indices={debug_top_indices} "
                    f"attn_weights={debug.get('attention_weights')}",
                    flush=True,
                )
                logged_retrieval_debug = True

            x_y = torch.cat([x, y], dim=0)
            x_y_recon = _model_forward(
                model,
                x_y,
                gene_embs,
                None,
                bank_gene_pert_idx=bank_gene_pert_idx,
                bank_deltas=bank_deltas,
            )
            mean_y = y.mean(0, keepdim=True)
            mean_pred = pred.mean(0, keepdim=True)
            all_reconstruction_term, de_reconstruction_term, de_delta_pearson_term = _deweighted_final_loss_terms(
                mean_pred,
                mean_y,
                degs,
                global_ctrl_mean,
            )

            if use_sinkhorn_loss:
                if separate_deg_loss:
                    loss = sinkhorn_loss(y, pred)
                    if _has_nonempty_deg_mask(degs):
                        loss = loss + (de_genes_coeff * sinkhorn_loss(y[:, degs], pred[:, degs]))
                    loss = loss + (recon_coeff * mse(x_y, x_y_recon))
                    loss = loss + (mean_mse_coeff * mse(mean_y, mean_pred))
                else:
                    factor = torch.ones(y.shape[-1], device=device)
                    if _has_nonempty_deg_mask(degs):
                        factor[degs] = factor[degs] * math.sqrt(de_genes_coeff)
                    loss = sinkhorn_loss(y * factor, pred * factor)
                    loss = loss + (recon_coeff * mse(x_y, x_y_recon))
                    loss = loss + (mean_mse_coeff * mse(mean_y, mean_pred))
            else:
                factor = torch.ones(y.shape[-1], device=device)
                if _has_nonempty_deg_mask(degs):
                    factor[degs] = factor[degs] * math.sqrt(de_genes_coeff)
                loss = mse(y * factor, pred * factor) + (recon_coeff * mse(x_y, x_y_recon))

            if pointwise_coeff > 0:
                loss = loss + (pointwise_coeff * F.smooth_l1_loss(pred, y))
            if delta_cosine_coeff > 0 and global_ctrl_mean is not None:
                delta_true = mean_y - global_ctrl_mean.unsqueeze(0)
                delta_pred = mean_pred - global_ctrl_mean.unsqueeze(0)
                loss = loss + (delta_cosine_coeff * (1 - F.cosine_similarity(delta_pred, delta_true, dim=1, eps=1e-8).mean()))
            if delta_cosine_de_coeff > 0 and global_ctrl_mean is not None and _has_nonempty_deg_mask(degs):
                ctrl_de = global_ctrl_mean[degs].unsqueeze(0)
                delta_true_de = mean_y[:, degs] - ctrl_de
                delta_pred_de = mean_pred[:, degs] - ctrl_de
                loss = loss + (delta_cosine_de_coeff * (1 - F.cosine_similarity(delta_pred_de, delta_true_de, dim=1, eps=1e-8).mean()))
            if retrieved_prior_coeff > 0 and global_ctrl_mean is not None and "retrieved_delta_prior" in model_out:
                delta_true = mean_y - global_ctrl_mean.unsqueeze(0)
                loss = loss + (retrieved_prior_coeff * F.smooth_l1_loss(model_out["retrieved_delta_prior"], delta_true))
            if de_gate_supervision_coeff > 0 and _has_nonempty_deg_mask(degs) and "gate" in model_out:
                gate_target = degs.float().unsqueeze(0).expand_as(model_out["gate"])
                loss = loss + (
                    de_gate_supervision_coeff
                    * F.binary_cross_entropy(model_out["gate"].clamp(1e-5, 1 - 1e-5), gate_target)
                )
            if final_de_reconstruction_coeff > 0:
                loss = loss + (final_de_reconstruction_coeff * de_reconstruction_term)
            if final_de_delta_pearson_coeff > 0:
                loss = loss + (final_de_delta_pearson_coeff * de_delta_pearson_term)
            signed_overlap_term = model_out.get("retrieval_debug", {}).get(
                "signed_overlap_penalty", pred.sum() * 0.0
            )
            if not torch.is_tensor(signed_overlap_term):
                signed_overlap_term = pred.sum() * 0.0
            if signed_overlap_coeff > 0:
                loss = loss + (signed_overlap_coeff * signed_overlap_term)
            if od_rsr_final_loss_coeff > 0:
                loss = loss + (od_rsr_final_loss_coeff * od_rsr_loss_value)

            loss.backward()
            optimizer.step()
            total_train_loss += float(loss.item())
            total_train_all_reconstruction += float(all_reconstruction_term.item())
            total_train_de_reconstruction += float(de_reconstruction_term.item())
            total_train_de_delta_pearson += float(de_delta_pearson_term.item())
            total_train_signed_overlap += float(signed_overlap_term.detach().item())
            total_train_od_rsr_loss += float(od_rsr_loss_value.item())
            num_train_batches += 1

        avg_train_loss = total_train_loss / max(num_train_batches, 1)

        model.eval()
        total_val_loss = 0.0
        num_val_batches = 0
        total_val_all_reconstruction = 0.0
        total_val_de_reconstruction = 0.0
        total_val_de_delta_pearson = 0.0
        total_val_signed_overlap = 0.0
        with torch.no_grad():
            for x, gene_pert_idx, y, degs, pert_name in val_loader:
                x = x.to(device)
                y = y.to(device)
                degs = degs.bool().to(device) if degs is not None else None
                current_condition_name = str(pert_name) if pert_name is not None else None
                bank_valid_mask = _build_bank_valid_mask(
                    current_condition_name=current_condition_name,
                    bank_condition_names=bank_condition_names,
                    bank_primary_pert_names=bank_primary_pert_names,
                    device=device,
                )
                model_out = _model_forward(
                    model,
                    x,
                    gene_embs,
                    gene_pert_idx,
                    bank_gene_pert_idx=bank_gene_pert_idx,
                    bank_deltas=bank_deltas,
                    bank_valid_mask=bank_valid_mask,
                    return_aux=True,
                )
                pred = model_out["pred"]

                mean_y = y.mean(0, keepdim=True)
                mean_pred = pred.mean(0, keepdim=True)
                all_reconstruction_term, de_reconstruction_term, de_delta_pearson_term = _deweighted_final_loss_terms(
                    mean_pred,
                    mean_y,
                    degs,
                    global_ctrl_mean,
                )

                if use_sinkhorn_loss:
                    if only_sinkhorn_val:
                        if separate_deg_loss:
                            loss_val = sinkhorn_loss(y, pred)
                            if _has_nonempty_deg_mask(degs):
                                loss_val = loss_val + (de_genes_coeff * sinkhorn_loss(y[:, degs], pred[:, degs]))
                        else:
                            factor = torch.ones(y.shape[-1], device=device)
                            if _has_nonempty_deg_mask(degs):
                                factor[degs] = factor[degs] * math.sqrt(de_genes_coeff)
                            loss_val = sinkhorn_loss(y * factor, pred * factor)
                    else:
                        x_y = torch.cat([x, y], dim=0)
                        x_y_recon = _model_forward(
                            model,
                            x_y,
                            gene_embs,
                            None,
                            bank_gene_pert_idx=bank_gene_pert_idx,
                            bank_deltas=bank_deltas,
                        )
                        if separate_deg_loss:
                            loss_val = sinkhorn_loss(y, pred)
                            if _has_nonempty_deg_mask(degs):
                                loss_val = loss_val + (de_genes_coeff * sinkhorn_loss(y[:, degs], pred[:, degs]))
                            loss_val = loss_val + (recon_coeff * mse(x_y, x_y_recon))
                            loss_val = loss_val + (mean_mse_coeff * mse(mean_y, mean_pred))
                        else:
                            factor = torch.ones(y.shape[-1], device=device)
                            if _has_nonempty_deg_mask(degs):
                                factor[degs] = factor[degs] * math.sqrt(de_genes_coeff)
                            loss_val = sinkhorn_loss(y * factor, pred * factor)
                            loss_val = loss_val + (recon_coeff * mse(x_y, x_y_recon))
                            loss_val = loss_val + (mean_mse_coeff * mse(mean_y, mean_pred))
                else:
                    x_y = torch.cat([x, y], dim=0)
                    x_y_recon = _model_forward(
                        model,
                        x_y,
                        gene_embs,
                        None,
                        bank_gene_pert_idx=bank_gene_pert_idx,
                        bank_deltas=bank_deltas,
                    )
                    factor = torch.ones(y.shape[-1], device=device)
                    if _has_nonempty_deg_mask(degs):
                        factor[degs] = factor[degs] * math.sqrt(de_genes_coeff)
                    loss_val = mse(y * factor, pred * factor) + (recon_coeff * mse(x_y, x_y_recon))
                    loss_val = loss_val + (mean_mse_coeff * mse(mean_y, mean_pred))

                if pointwise_coeff > 0:
                    loss_val = loss_val + (pointwise_coeff * F.smooth_l1_loss(pred, y))
                if delta_cosine_coeff > 0 and global_ctrl_mean is not None:
                    delta_true = mean_y - global_ctrl_mean.unsqueeze(0)
                    delta_pred = mean_pred - global_ctrl_mean.unsqueeze(0)
                    loss_val = loss_val + (delta_cosine_coeff * (1 - F.cosine_similarity(delta_pred, delta_true, dim=1, eps=1e-8).mean()))
                if delta_cosine_de_coeff > 0 and global_ctrl_mean is not None and _has_nonempty_deg_mask(degs):
                    ctrl_de = global_ctrl_mean[degs].unsqueeze(0)
                    delta_true_de = mean_y[:, degs] - ctrl_de
                    delta_pred_de = mean_pred[:, degs] - ctrl_de
                    loss_val = loss_val + (delta_cosine_de_coeff * (1 - F.cosine_similarity(delta_pred_de, delta_true_de, dim=1, eps=1e-8).mean()))
                if retrieved_prior_coeff > 0 and global_ctrl_mean is not None and "retrieved_delta_prior" in model_out:
                    delta_true = mean_y - global_ctrl_mean.unsqueeze(0)
                    loss_val = loss_val + (retrieved_prior_coeff * F.smooth_l1_loss(model_out["retrieved_delta_prior"], delta_true))
                if de_gate_supervision_coeff > 0 and _has_nonempty_deg_mask(degs) and "gate" in model_out:
                    gate_target = degs.float().unsqueeze(0).expand_as(model_out["gate"])
                    loss_val = loss_val + (
                        de_gate_supervision_coeff
                        * F.binary_cross_entropy(model_out["gate"].clamp(1e-5, 1 - 1e-5), gate_target)
                    )
                if final_de_reconstruction_coeff > 0:
                    loss_val = loss_val + (final_de_reconstruction_coeff * de_reconstruction_term)
                if final_de_delta_pearson_coeff > 0:
                    loss_val = loss_val + (final_de_delta_pearson_coeff * de_delta_pearson_term)
                signed_overlap_term = model_out.get("retrieval_debug", {}).get(
                    "signed_overlap_penalty", pred.sum() * 0.0
                )
                if not torch.is_tensor(signed_overlap_term):
                    signed_overlap_term = pred.sum() * 0.0
                if signed_overlap_coeff > 0:
                    loss_val = loss_val + (signed_overlap_coeff * signed_overlap_term)

                total_val_loss += float(loss_val.item())
                total_val_all_reconstruction += float(all_reconstruction_term.item())
                total_val_de_reconstruction += float(de_reconstruction_term.item())
                total_val_de_delta_pearson += float(de_delta_pearson_term.item())
                total_val_signed_overlap += float(signed_overlap_term.detach().item())
                num_val_batches += 1

        avg_val_loss = total_val_loss / max(num_val_batches, 1)
        scheduler.step()
        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(avg_val_loss)
        train_denom = max(num_train_batches, 1)
        val_denom = max(num_val_batches, 1)
        history.setdefault("train_all_reconstruction", []).append(
            total_train_all_reconstruction / train_denom
        )
        history.setdefault("train_de_reconstruction", []).append(
            total_train_de_reconstruction / train_denom
        )
        history.setdefault("train_de_delta_pearson", []).append(
            total_train_de_delta_pearson / train_denom
        )
        history.setdefault("train_signed_overlap", []).append(
            total_train_signed_overlap / train_denom
        )
        history.setdefault("val_all_reconstruction", []).append(
            total_val_all_reconstruction / val_denom
        )
        history.setdefault("val_de_reconstruction", []).append(
            total_val_de_reconstruction / val_denom
        )
        history.setdefault("val_de_delta_pearson", []).append(
            total_val_de_delta_pearson / val_denom
        )
        history.setdefault("val_signed_overlap", []).append(
            total_val_signed_overlap / val_denom
        )
        pbar.set_postfix({"train": f"{avg_train_loss:.3f}", "val": f"{avg_val_loss:.3f}"})

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_model_state = copy.deepcopy(model.state_dict())
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1
            if no_improve_epochs >= early_stop_patience:
                break

    model.load_state_dict(best_model_state)
    return model, history


@torch.no_grad()
def collect_ot_gene_pert_predictions(
    model: torch.nn.Module,
    *,
    test_loader: Any,
    gene_embs: list[torch.Tensor],
    device: torch.device,
    gene2num: dict[str, int],
    bank_gene_pert_idx: Optional[torch.Tensor] = None,
    bank_deltas: Optional[torch.Tensor] = None,
    bank_condition_names: Optional[list[str]] = None,
    bank_primary_pert_names: Optional[list[str]] = None,
    apply_inference_bank_exclusion: bool = False,
    return_retrieval_diagnostics: bool = False,
) -> (
    defaultdict[int, list[torch.Tensor]]
    | tuple[defaultdict[int, list[torch.Tensor]], list[dict[str, Any]]]
):
    model.eval()
    model = model.to(device)
    gene_embs = [embedding.to(device) for embedding in gene_embs]
    bank_gene_pert_idx = bank_gene_pert_idx.to(device) if bank_gene_pert_idx is not None else None
    bank_deltas = bank_deltas.to(device) if bank_deltas is not None else None

    predictions: defaultdict[int, list[torch.Tensor]] = defaultdict(list)
    retrieval_diagnostics: list[dict[str, Any]] = []
    for ctrl_x, gene_pert_idx_batch, _, _, pert_name in test_loader:
        ctrl_x = ctrl_x.to(device)
        bank_valid_mask = None
        if apply_inference_bank_exclusion:
            bank_valid_mask = _build_bank_valid_mask(
                current_condition_name=str(pert_name) if pert_name is not None else None,
                bank_condition_names=bank_condition_names,
                bank_primary_pert_names=bank_primary_pert_names,
                device=device,
            )
        model_out = _model_forward(
            model,
            ctrl_x,
            gene_embs,
            gene_pert_idx_batch,
            bank_gene_pert_idx=bank_gene_pert_idx,
            bank_deltas=bank_deltas,
            bank_valid_mask=bank_valid_mask,
            return_aux=return_retrieval_diagnostics,
        )
        if return_retrieval_diagnostics:
            pred = model_out["pred"]
            debug = model_out.get("retrieval_debug", {})
            top_indices = [int(index) for index in debug.get("top_indices", [])]
            full_weights = debug.get("full_bank_weights", [])
            if torch.is_tensor(full_weights):
                full_weights = [float(value) for value in full_weights.detach().cpu().tolist()]
            full_coefficients = debug.get("full_bank_coefficients", full_weights)
            if torch.is_tensor(full_coefficients):
                full_coefficients = [
                    float(value) for value in full_coefficients.detach().cpu().tolist()
                ]
            positive_full_weights = debug.get("positive_full_bank_weights", [])
            if torch.is_tensor(positive_full_weights):
                positive_full_weights = [
                    float(value)
                    for value in positive_full_weights.detach().cpu().tolist()
                ]
            negative_full_weights = debug.get("negative_full_bank_weights", [])
            if torch.is_tensor(negative_full_weights):
                negative_full_weights = [
                    float(value)
                    for value in negative_full_weights.detach().cpu().tolist()
                ]
            retrieval_diagnostics.append(
                {
                    "query_condition": str(pert_name),
                    "query_primary_perturbation": condition_to_primary_pert(str(pert_name)),
                    "top_indices": top_indices,
                    "top_conditions": [
                        bank_condition_names[index]
                        for index in top_indices
                        if bank_condition_names is not None and 0 <= index < len(bank_condition_names)
                    ],
                    "top_attention_weights": [
                        float(weight) for weight in debug.get("attention_weights", [])
                    ],
                    "full_bank_weights": full_weights,
                    "full_bank_coefficients": full_coefficients,
                    "positive_full_bank_weights": positive_full_weights,
                    "negative_full_bank_weights": negative_full_weights,
                    "support_size": int(debug.get("support_size", 0)),
                    "max_weight": float(debug.get("max_weight", 0.0)),
                    "weight_entropy": float(debug.get("weight_entropy", 0.0)),
                    "effective_neighbor_count": float(
                        debug.get("effective_neighbor_count", 0.0)
                    ),
                    "response_disagreement": float(debug.get("response_disagreement", 0.0)),
                    "response_disagreement_kind": debug.get("response_disagreement_kind"),
                    "retrieval_mode": debug.get("retrieval_mode"),
                    "retrieval_temperature": debug.get("retrieval_temperature"),
                    "retrieval_alpha": debug.get("retrieval_alpha"),
                    "excluded_count": int(debug.get("excluded_count", 0)),
                    "self_match_would_have_occurred": bool(
                        debug.get("self_match_would_have_occurred", False)
                    ),
                    "positive_support_size": int(debug.get("positive_support_size", 0)),
                    "negative_support_size": int(debug.get("negative_support_size", 0)),
                    "positive_max_weight": float(debug.get("positive_max_weight", 0.0)),
                    "negative_max_weight": float(debug.get("negative_max_weight", 0.0)),
                    "negative_ratio": float(debug.get("negative_ratio", 0.0)),
                    "positive_norm": float(debug.get("positive_norm", 0.0)),
                    "negative_norm": float(debug.get("negative_norm", 0.0)),
                    "branch_overlap": float(debug.get("branch_overlap", 0.0)),
                    "branch_response_cosine": float(
                        debug.get("branch_response_cosine", 0.0)
                    ),
                    "negative_branch_empty": bool(debug.get("negative_branch_empty", True)),
                    "positive_branch_empty": bool(debug.get("positive_branch_empty", False)),
                }
            )
        else:
            pred = model_out
        primary_gene = condition_to_primary_pert(str(pert_name))
        local_pertnum = gene2num.get(primary_gene)
        if local_pertnum is None:
            continue
        for pred_sample in pred.detach().cpu():
            predictions[local_pertnum].append(pred_sample)
    if return_retrieval_diagnostics:
        return predictions, retrieval_diagnostics
    return predictions
