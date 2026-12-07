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


def canonical_condition_identity(condition: str) -> str:
    """Order-invariant identity for a (possibly combinatorial) condition.

    ``condition_to_primary_pert`` only inspects the first non-``ctrl`` token,
    so "GENEA+GENEB" and "GENEB+GENEA" resolve to different primaries even
    though they name the same intervention; the single-gene case ("GENE+ctrl"
    vs "ctrl+GENE") happens to collapse correctly only because there is one
    non-``ctrl`` token to begin with. Sorting every non-``ctrl`` token gives an
    identity that is stable under reordering for combinations of any size.
    """
    parts = sorted(part for part in str(condition).split("+") if part.lower() != "ctrl")
    return "+".join(parts) if parts else "ctrl"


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
    # Padded rows for multi-gene bank conditions.  A one-dimensional index
    # tensor remains accepted by all legacy callers; new rows use this mask to
    # average every non-control gene in the condition.
    bank_deltas: Optional[torch.Tensor]
    bank_condition_names: Optional[list[str]]
    bank_primary_pert_names: Optional[list[str]]
    # The row order used by every perturbation embedding source.  Keeping
    # this field in its historical position preserves positional callers.
    pert_gene_names: Optional[list[str]] = None
    bank_gene_pert_mask: Optional[torch.Tensor] = None
    bank_de_masks: Optional[torch.Tensor] = None
    de_mask_metadata: Optional[dict[str, Any]] = None
    bank_gene_stats: Optional[dict[str, Any]] = None
    # Train-only shared/specific response decomposition (Delta_i = mu + B a_i
    # + residual_i). All four are None unless
    # use_response_program_decomposition is enabled; every row of
    # bank_program_coefficients corresponds to the same bank row order as
    # bank_condition_names/bank_deltas.
    bank_program_mu: Optional[torch.Tensor] = None
    bank_program_basis: Optional[torch.Tensor] = None
    bank_program_coefficients: Optional[torch.Tensor] = None
    bank_program_metadata: Optional[dict[str, Any]] = None
    # Target-aligned bank (disabled by default). pert_gene_expr_idx maps each
    # pert_gene_names row to its expression column (-1 if unmeasured);
    # bank_self_rho is each bank row's relative self-knockdown
    # (self effect / train control expression of its target), train-only.
    pert_gene_expr_idx: Optional[torch.Tensor] = None
    bank_self_rho: Optional[torch.Tensor] = None
    target_aligned_bank_metadata: Optional[dict[str, Any]] = None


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
    bank_gene_pert_mask: Optional[torch.Tensor] = None,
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
                bank_gene_pert_mask=bank_gene_pert_mask,
                control_x=control_x,
            )
        else:
            learned_keys = model.encode_bank_retrieval_keys(
                gene_embs=gene_embs,
                bank_gene_pert_idx=bank_gene_pert_idx,
                bank_gene_pert_mask=bank_gene_pert_mask,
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


def _pairwise_rank_consistency_loss(
    predicted_scores: torch.Tensor,
    reference_similarity: torch.Tensor,
    *,
    num_pairs: int = 64,
    margin: float = 0.0,
) -> torch.Tensor:
    """Stochastic RankNet-style pairwise loss between a raw retrieval score
    and a reference similarity computed in a different space.

    This is Stage B: rather than relying on ``predicted_scores`` (the raw,
    pre-entmax embedding-based similarity) to already rank donors the same
    way their true response-program coefficients would, a random sample of
    donor pairs is drawn each call and the model is pushed to preserve the
    reference ordering (``reference_similarity[i] > reference_similarity[j]``
    implies ``predicted_scores[i] > predicted_scores[j]``). Full O(n^2) pairs
    are not used because bank sizes reach ~1,100; a fixed pair budget keeps
    the cost constant regardless of bank size, at the price of a stochastic
    rather than exact gradient (unbiased over enough episodes/epochs).
    """
    n = predicted_scores.shape[0]
    if n < 2:
        return predicted_scores.sum() * 0.0
    num_pairs = min(int(num_pairs), n * (n - 1))
    idx_i = torch.randint(0, n, (num_pairs,), device=predicted_scores.device)
    idx_j = torch.randint(0, n, (num_pairs,), device=predicted_scores.device)
    keep = idx_i != idx_j
    idx_i, idx_j = idx_i[keep], idx_j[keep]
    if idx_i.numel() == 0:
        return predicted_scores.sum() * 0.0

    true_diff = reference_similarity[idx_i] - reference_similarity[idx_j]
    pred_diff = predicted_scores[idx_i] - predicted_scores[idx_j]
    # Orient every sampled pair so index i is the more-similar donor; a plain
    # softplus hinge on the oriented gap is then equivalent to the usual
    # symmetric pairwise ranking loss without a separate sign case.
    sign = torch.sign(true_diff)
    oriented_true_gap = sign * true_diff
    oriented_pred_diff = sign * pred_diff
    active = oriented_true_gap > 1e-6
    if not bool(active.any().item()):
        return predicted_scores.sum() * 0.0
    return F.softplus(margin - oriented_pred_diff[active]).mean()


@torch.no_grad()
def _score_retrieval_prior_against_validation(
    *,
    model: torch.nn.Module,
    val_loader: Any,
    gene_embs: list[torch.Tensor],
    bank_gene_pert_idx: Optional[torch.Tensor],
    bank_gene_pert_mask: Optional[torch.Tensor],
    bank_deltas: Optional[torch.Tensor],
    bank_condition_names: Optional[list[str]],
    bank_primary_pert_names: Optional[list[str]],
    global_ctrl_mean: Optional[torch.Tensor],
    device: torch.device,
) -> dict[str, float]:
    """Score the raw, unit-scaled retrieval prior against the VALIDATION
    split only -- a cheap proxy for retrieval-scorer quality, usable right
    after ``_pretrain_retrieval_prior`` without running metric-pretrain or
    final training.

    Mirrors ``benchmark_runs/diagnose_entmax_performance_gaps.py``'s
    ``unit_prior`` counterfactual (retrieval prior alone, scale forced to 1,
    no residual/refiner contribution, since neither is meaningfully trained
    yet at this point in the pipeline) and reuses its exact metric function
    (``prediction_metrics``) so results are directly comparable to that
    script's rows. Runs against ``val_loader`` only; test is never touched.

    DE genes are resolved per validation condition from that condition's own
    held-out cells (Welch t-statistic vs. its matched controls, top 20),
    NOT from ``val_loader``'s own ``degs`` field -- that field is
    deliberately restricted to genes whose primary perturbation also occurs
    in the training bank (see ``_build_loader``'s docstring comment: "DE
    supervision is deliberately derived from the training split only"), so a
    validation condition whose gene was never perturbed in training legally
    gets an empty mask there. That is correct for constructing training
    losses/inputs, but makes it useless for scoring a held-out condition.
    Resolving DE genes from the condition's own cells only ever uses that
    condition's own observed response to pick which genes to SCORE on --
    exactly the same convention test-time DE metrics already use elsewhere
    in this codebase -- never to build a model input, retrieval weight, or
    training mask, so it does not reintroduce the leakage the training-only
    restriction above guards against.
    """
    if (
        val_loader is None
        or global_ctrl_mean is None
        or bank_deltas is None
        or bank_gene_pert_idx is None
        or not bank_condition_names
    ):
        return {}

    from benchmark_runs.diagnose_relation_retrieval import prediction_metrics
    from benchmark_runs.entmax_deg_metrics import top_welch_genes

    model.eval()
    global_ctrl_mean = global_ctrl_mean.to(device)
    bank_deltas = bank_deltas.to(device)
    bank_gene_pert_idx = bank_gene_pert_idx.to(device)
    bank_gene_pert_mask = bank_gene_pert_mask.to(device) if bank_gene_pert_mask is not None else None

    rows: list[dict[str, float]] = []
    for x, gene_pert_idx, y, _degs, pert_name in val_loader:
        x = x.to(device)
        y = y.to(device)
        n_genes = y.shape[-1]
        de_mask = torch.zeros(n_genes, dtype=torch.bool, device=device)
        if y.shape[0] >= 1 and x.shape[0] >= 1:
            top_indices = top_welch_genes(
                y.detach().cpu().numpy(), x.detach().cpu().numpy(), top_k=20
            )
            if top_indices.size > 0:
                de_mask[torch.as_tensor(top_indices, dtype=torch.long, device=device)] = True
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
            bank_gene_pert_mask=bank_gene_pert_mask,
            bank_deltas=bank_deltas,
            bank_valid_mask=bank_valid_mask,
            return_aux=True,
        )
        prior = model_out.get("retrieved_delta_prior") if isinstance(model_out, dict) else None
        if prior is None:
            continue
        prior_mean = prior.detach().mean(dim=0).reshape(-1)
        true_delta = y.mean(dim=0) - global_ctrl_mean
        rows.append(prediction_metrics(prior_mean, true_delta, global_ctrl_mean, de_mask))

    if not rows:
        return {}
    aggregated: dict[str, float] = {}
    for key in rows[0]:
        values = [float(row[key]) for row in rows if math.isfinite(row[key])]
        aggregated[key] = float(np.mean(values)) if values else float("nan")
    aggregated["num_conditions"] = float(len(rows))
    return aggregated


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
    bank_gene_pert_mask: Optional[torch.Tensor] = None,
    bank_program_coefficients: Optional[torch.Tensor] = None,
    rank_consistency_coeff: float = 0.0,
    rank_consistency_num_pairs: int = 64,
) -> dict[str, float]:
    """Pretrain only retrieval parameters with leave-one-bank-item-out episodes.

    Each training-bank condition is treated as a pseudo-unseen query. Its own
    donor (and duplicate primary perturbation) is excluded, the delta prior is
    composed from the remaining bank, and that composition is compared directly
    with the held-out bank delta. Reconstruction/decoder parameters are not
    optimized in this phase.

    Stage B (rank-consistency): when ``bank_program_coefficients`` is
    supplied (Stage A's train-only response-program coordinates, one row per
    bank item in the same order as ``bank_condition_names``) and
    ``rank_consistency_coeff`` is positive, an additional loss pushes the raw
    per-donor retrieval score to rank donors the way their program
    coefficients actually agree with the held-out target's coefficients,
    instead of only being fit through the reconstructed mixture's error. This
    directly targets the dominant observed failure mode -- a close analog
    exists in the bank but the learned scorer never ranks it highly for a
    query gene it was not pretrained against.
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
    rank_consistency_history: list[float] = []
    control_x = global_ctrl_mean.unsqueeze(0).to(device)
    bank_deltas = bank_deltas.detach().to(device)
    bank_gene_pert_idx = bank_gene_pert_idx.to(device)
    if bank_gene_pert_mask is not None:
        bank_gene_pert_mask = bank_gene_pert_mask.to(device).bool()
    if bank_de_masks is not None:
        bank_de_masks = bank_de_masks.to(device).bool()
    use_rank_consistency = (
        float(rank_consistency_coeff) > 0.0
        and bank_program_coefficients is not None
        and bank_program_coefficients.shape[0] == len(bank_condition_names)
    )
    if use_rank_consistency:
        bank_program_coefficients = bank_program_coefficients.detach().to(device)

    pbar = tqdm(range(epochs), desc="[ OTGenePert RetrievalPretrain ]")
    for _ in pbar:
        # Dropout in the frozen control path would add noise to the metric
        # target; metric adapters and score heads still receive gradients.
        model.eval()
        order = list(range(len(bank_condition_names)))
        random.shuffle(order)
        totals = [0.0] * 10
        processed = 0
        for bank_index in order:
            condition_name = bank_condition_names[bank_index]
            query_gene_pert_idx = _bank_row_query_indices(
                bank_gene_pert_idx, bank_gene_pert_mask, bank_index
            )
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
                bank_gene_pert_mask=bank_gene_pert_mask,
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
            rank_consistency_loss = retrieved_delta.sum() * 0.0
            if use_rank_consistency:
                full_similarity = retrieval_debug.get("full_bank_similarity")
                if torch.is_tensor(full_similarity):
                    valid_indices = torch.nonzero(valid_mask, as_tuple=False).flatten()
                    if valid_indices.numel() >= 2:
                        target_coefficients = bank_program_coefficients[bank_index]
                        donor_coefficients = bank_program_coefficients[valid_indices]
                        reference_similarity = F.cosine_similarity(
                            donor_coefficients,
                            target_coefficients.unsqueeze(0).expand_as(donor_coefficients),
                            dim=-1,
                            eps=1e-8,
                        )
                        predicted_scores = full_similarity[valid_indices]
                        rank_consistency_loss = _pairwise_rank_consistency_loss(
                            predicted_scores,
                            reference_similarity,
                            num_pairs=rank_consistency_num_pairs,
                        )
            loss = (
                float(mse_coeff) * all_reconstruction_loss
                + float(cosine_coeff) * cosine_loss
                + float(magnitude_coeff) * magnitude_loss
                + float(de_reconstruction_coeff) * de_reconstruction_loss
                + float(de_delta_pearson_coeff) * de_delta_pearson_loss
                + float(signed_overlap_coeff) * signed_overlap_loss
                + float(rank_consistency_coeff) * rank_consistency_loss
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
            totals[9] += float(rank_consistency_loss.detach().item())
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
        rank_consistency_history.append(values[9])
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
        "retrieval_pretrain_rank_consistency_initial": rank_consistency_history[0],
        "retrieval_pretrain_rank_consistency_final": rank_consistency_history[-1],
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


def _normalize_gene_identifier(value: object) -> str:
    """Normalize Ensembl identifiers while leaving symbols untouched."""
    text = str(value).strip()
    # DE tables frequently contain versioned Ensembl IDs (ENSG... .12).
    if "." in text and text.upper().startswith(("ENS", "ENSG", "ENSMUS")):
        text = text.split(".", 1)[0]
    return text


def _build_de_gene_masks(
    adata: sc.AnnData,
    eval_gene_names: list[str],
    *,
    return_metadata: bool = False,
) -> dict[str, np.ndarray] | tuple[dict[str, np.ndarray] | None, dict[str, Any]] | None:
    """Build expression-column ordered DE masks from training annotations only.

    The DE annotation namespace is detected from the annotation values.  When
    it is Ensembl, ``adata.var['ensembl_id']`` is used in expression-column
    order (with optional version suffixes removed).  ``adata.var.index`` is
    used only when it has nonzero overlap with the annotation namespace.  The
    optional metadata is intentionally JSON-friendly and records coverage so
    empty/misaligned supervision cannot pass silently.
    """
    metadata: dict[str, Any] = {
        "identifier_source": "none",
        "annotation_namespace": "none",
        "num_conditions": 0,
        "num_nonempty_conditions": 0,
        "nonempty_condition_fraction": 0.0,
        "nonempty_condition_percentage": 0.0,
        "mask_size_min": 0,
        "mask_size_median": 0.0,
        "mask_size_max": 0,
    }
    if "top_non_zero_de_20" not in adata.uns or "condition_name" not in adata.obs.columns:
        result = None
        return (result, metadata) if return_metadata else result

    annotations = adata.uns.get("top_non_zero_de_20") or {}
    annotation_values = [
        _normalize_gene_identifier(gene)
        for values in annotations.values()
        for gene in (values if isinstance(values, (list, tuple, np.ndarray, pd.Series, set)) else [values])
    ]
    annotation_set = {gene for gene in annotation_values if gene and gene.lower() not in {"nan", "none"}}
    looks_ensembl = any(gene.upper().startswith("ENS") for gene in annotation_set)

    expression_names = np.asarray(eval_gene_names, dtype=str)
    # ``eval_gene_names`` describes the expression-column order, while the
    # fallback namespace is specifically the AnnData feature index.  Keep
    # these concepts separate so a caller passing display symbols cannot
    # accidentally make an Ensembl-indexed annotation look aligned.
    index_names = np.asarray(
        [_normalize_gene_identifier(value) for value in adata.var.index], dtype=str
    )
    if index_names.shape[0] != expression_names.shape[0]:
        raise ValueError("eval_gene_names must have one entry per expression column")
    selected_names: np.ndarray | None = None
    selected_source = "none"
    if looks_ensembl and "ensembl_id" in adata.var.columns:
        ensembl_names = adata.var["ensembl_id"].astype(str).map(_normalize_gene_identifier).to_numpy()
        if len(annotation_set.intersection(set(ensembl_names))) > 0:
            selected_names = ensembl_names
            selected_source = "ensembl_id"
    if selected_names is None:
        if len(annotation_set.intersection(set(index_names))) > 0:
            selected_names = index_names
            selected_source = "index"

    # Keep one mask entry for every training condition, including conditions
    # absent from the annotation dictionary, so callers can safely align rows.
    condition_name_map = {
        str(row["condition"]): str(row["condition_name"])
        for _, row in adata.obs[["condition", "condition_name"]].drop_duplicates().iterrows()
    }
    conditions = [
        str(condition)
        for condition in adata.obs["condition"].astype(str).unique()
        if str(condition) != "ctrl"
    ]
    metadata["num_conditions"] = len(conditions)
    metadata["identifier_source"] = selected_source
    metadata["annotation_namespace"] = "ensembl" if looks_ensembl else "index"
    de_genes: dict[str, np.ndarray] = {}
    sizes: list[int] = []
    for condition in conditions:
        mask = np.zeros(len(expression_names), dtype=bool)
        condition_name = condition_name_map.get(condition)
        values = annotations.get(condition_name) if condition_name is not None else None
        if selected_names is not None and values is not None:
            de_set = {
                _normalize_gene_identifier(gene)
                for gene in (values if isinstance(values, (list, tuple, np.ndarray, pd.Series, set)) else [values])
            }
            mask = np.asarray(pd.Index(selected_names).isin(de_set), dtype=bool)
        de_genes[condition] = mask
        sizes.append(int(mask.sum()))
    nonempty = [size for size in sizes if size > 0]
    metadata["num_nonempty_conditions"] = len(nonempty)
    metadata["nonempty_condition_fraction"] = len(nonempty) / max(len(conditions), 1)
    metadata["nonempty_condition_percentage"] = 100.0 * metadata["nonempty_condition_fraction"]
    if sizes:
        metadata["mask_size_min"] = int(min(sizes))
        metadata["mask_size_median"] = float(np.median(sizes))
        metadata["mask_size_max"] = int(max(sizes))
    result = de_genes
    return (result, metadata) if return_metadata else result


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


def validate_training_de_mask_coverage(
    bank_de_masks: Optional[torch.Tensor],
    *coefficients: float,
) -> dict[str, float]:
    """Validate training-only DE supervision and return coverage statistics."""
    if bank_de_masks is not None and not torch.is_tensor(bank_de_masks):
        bank_de_masks = torch.as_tensor(bank_de_masks)
    total = int(bank_de_masks.shape[0]) if bank_de_masks is not None and bank_de_masks.ndim == 2 else 0
    nonempty = int(bank_de_masks.bool().any(dim=1).sum().item()) if total else 0
    if any(float(coeff) > 0 for coeff in coefficients) and nonempty == 0:
        raise ValueError(
            "A positive DE-loss coefficient was configured, but no training condition has a nonempty DE mask"
        )
    sizes = bank_de_masks.bool().sum(dim=1).detach().cpu().numpy() if total else np.asarray([], dtype=np.int64)
    return {
        "num_conditions": total,
        "num_nonempty_conditions": nonempty,
        "nonempty_condition_fraction": nonempty / max(total, 1),
        "nonempty_condition_percentage": 100.0 * nonempty / max(total, 1),
        "mask_size_min": int(sizes.min()) if sizes.size else 0,
        "mask_size_median": float(np.median(sizes)) if sizes.size else 0.0,
        "mask_size_max": int(sizes.max()) if sizes.size else 0,
    }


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
    current_canonical = canonical_condition_identity(current_condition_name)
    for idx, bank_condition in enumerate(bank_condition_names):
        same_condition = bank_condition == current_condition_name
        same_primary = (
            bank_primary_pert_names is not None
            and idx < len(bank_primary_pert_names)
            and bank_primary_pert_names[idx] == current_primary
        )
        # `same_primary` only compares the first non-ctrl token, so a
        # reordered combinatorial duplicate ("GENEA+GENEB" bank row against a
        # "GENEB+GENEA" query) would otherwise slip through unexcluded.
        same_canonical_identity = canonical_condition_identity(bank_condition) == current_canonical
        if same_condition or same_primary or same_canonical_identity:
            valid_mask[idx] = False
            excluded = True
    return valid_mask if excluded else None


def _bank_row_query_indices(
    bank_gene_pert_idx: torch.Tensor,
    bank_gene_pert_mask: Optional[torch.Tensor],
    row: int,
) -> torch.Tensor:
    """Return valid perturbation indices for one (possibly padded) bank row."""
    if bank_gene_pert_idx.ndim == 1:
        return bank_gene_pert_idx[row : row + 1]
    values = bank_gene_pert_idx[row]
    mask = bank_gene_pert_mask[row].bool() if bank_gene_pert_mask is not None else values.ge(0)
    return values[mask]


def compute_canonical_train_overlap(
    train_condition_names: list[str],
    evaluated_condition_names: list[str],
) -> dict[str, Any]:
    """Report evaluated conditions with a canonically-equivalent training condition.

    Combinatorial perturbations can appear under differently-ordered condition
    strings (e.g. "GENEA+GENEB" vs "GENEB+GENEA", or "GENE+ctrl" vs
    "ctrl+GENE"). A held-out condition that is only a reordering of a training
    condition is not a genuine unseen-perturbation evaluation, even though the
    raw strings differ and ordinary split bookkeeping treats them as distinct.
    This is a read-only audit; it does not modify any split file.
    """
    train_canonical: dict[str, str] = {}
    for name in train_condition_names:
        canonical = canonical_condition_identity(name)
        if canonical != "ctrl":
            train_canonical.setdefault(canonical, str(name))

    evaluated_list = [
        str(name) for name in evaluated_condition_names
        if canonical_condition_identity(name) != "ctrl"
    ]
    overlaps: dict[str, str] = {}
    for name in evaluated_list:
        canonical = canonical_condition_identity(name)
        train_match = train_canonical.get(canonical)
        if train_match is not None and train_match != name:
            overlaps[name] = train_match

    num_evaluated = len(evaluated_list)
    return {
        "num_evaluated_conditions": num_evaluated,
        "num_canonical_overlap": len(overlaps),
        "canonical_overlap_fraction": (len(overlaps) / num_evaluated) if num_evaluated else 0.0,
        "overlaps": overlaps,
    }


def _signed_oracle_split(condition_name: str, num_folds: int = 5) -> int:
    """Stable, process-independent internal fold assignment.

    Hashes the canonical (order-invariant) condition identity so that a
    combinatorial perturbation and its reordered duplicate ("GENEA+GENEB" vs
    "GENEB+GENEA") always land in the same internal fold instead of being
    treated as unrelated donors/queries.
    """
    digest = hashlib.sha256(canonical_condition_identity(condition_name).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") % max(int(num_folds), 1)


def fit_response_program_basis(
    bank_deltas: torch.Tensor,
    bank_condition_names: list[str],
    *,
    candidate_ranks: tuple[int, ...] = (4, 8, 16, 32, 64),
    num_internal_folds: int = 2,
) -> dict[str, Any]:
    """Fit a train-only shared/specific response decomposition.

    ``Delta_i ~= mu + B @ a_i``, where ``mu`` is the response shared across
    every training bank item and ``B`` is an orthonormal program basis fit by
    PCA on the centered training deltas. This targets a concrete finding from
    the C0 failure analysis: on narrow, pathway-concentrated banks (e.g.
    Adamson) a generic shared stress/growth program inflates apparent
    retrieval ceilings for genes with no real functional neighbor, while on
    dense banks (Replogle) most of the reconstructable signal already lives
    in a modest number of response directions.

    The number of retained programs is chosen by a leakage-safe internal
    check, never by touching validation/test responses: bank items are split
    into two deterministic internal folds using the same canonical-hash
    scheme as the signed-retrieval oracle (``_signed_oracle_split``), so
    combinatorial reorderings ("GENEA+GENEB" vs "GENEB+GENEA") land in the
    same fold. The basis is fit on one internal fold and its reconstruction
    error is measured on the other; the candidate rank with the lowest
    held-out reconstruction MSE is kept, then the final basis is refit on the
    full training bank at that rank.
    """
    names = [str(name) for name in bank_condition_names]
    deltas = torch.as_tensor(bank_deltas, dtype=torch.float32)
    if deltas.ndim != 2 or deltas.shape[0] != len(names):
        raise ValueError("bank_deltas must have one row per bank condition")
    n_items, n_genes = deltas.shape
    mu = deltas.mean(dim=0)
    centered = deltas - mu

    max_rank = max(min(n_items - 1, n_genes, max(candidate_ranks)), 1)
    candidates = sorted({rank for rank in candidate_ranks if 1 <= rank <= max_rank})
    if not candidates:
        candidates = [max_rank]

    fold_ids = torch.tensor(
        [_signed_oracle_split(name, num_internal_folds) for name in names],
        dtype=torch.long,
    )
    fold_a = fold_ids == 0
    fold_b = ~fold_a
    held_out_mse: dict[int, float] = {}
    if int(fold_a.sum().item()) >= 2 and int(fold_b.sum().item()) >= 1:
        # Exact SVD (rather than randomized `pca_lowrank`) so this internal
        # selection is fully deterministic given the same bank, and computed
        # once per fold rather than once per candidate rank.
        _, _, vh_a = torch.linalg.svd(centered[fold_a], full_matrices=False)
        available_components = vh_a.shape[0]
        for rank in candidates:
            component_cap = min(rank, available_components)
            if component_cap < 1:
                continue
            basis = vh_a[:component_cap].T
            projected = centered[fold_b] @ basis
            reconstructed = projected @ basis.T
            held_out_mse[rank] = float(F.mse_loss(reconstructed, centered[fold_b]).item())

    if held_out_mse:
        selected_rank = min(held_out_mse, key=lambda rank: (held_out_mse[rank], rank))
    else:
        # Too few internal-fold items to validate a rank honestly (tiny
        # banks); fall back to the smallest candidate rather than silently
        # skipping selection.
        selected_rank = candidates[0]

    _, _, vh_full = torch.linalg.svd(centered, full_matrices=False)
    full_component_cap = min(selected_rank, vh_full.shape[0])
    basis = vh_full[:full_component_cap].T.contiguous()
    coefficients = centered @ basis
    reconstructed_all = coefficients @ basis.T
    residual = centered - reconstructed_all
    total_variance = float(centered.square().sum().item())
    residual_variance = float(residual.square().sum().item())
    explained_variance_ratio = (
        1.0 - (residual_variance / total_variance) if total_variance > 0 else 0.0
    )

    return {
        "mu": mu,
        "basis": basis,
        "coefficients": coefficients,
        "metadata": {
            "selected_rank": int(basis.shape[1]),
            "candidate_ranks": list(candidates),
            "held_out_reconstruction_mse": {str(k): v for k, v in held_out_mse.items()},
            "explained_variance_ratio": explained_variance_ratio,
            "num_bank_items": int(n_items),
            "num_genes": int(n_genes),
        },
    }


def _signed_ridge_projection(bank: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Fit signed coefficients for ``target ≈ coefficients @ bank``."""
    bank = bank.float()
    target = target.float()
    ridge = (1e-4 * bank.square().mean()).clamp_min(1e-12)
    gram = bank @ bank.T
    target_row = target.unsqueeze(0) if target.ndim == 1 else target
    cross = target_row @ bank.T
    eye = torch.eye(gram.shape[0], dtype=gram.dtype, device=gram.device)
    coefficients = torch.linalg.solve(gram + ridge * eye, cross.T).T
    return coefficients.squeeze(0) if target.ndim == 1 else coefficients


def build_signed_retrieval_oracle_cache(
    *,
    bank_condition_names: list[str],
    bank_deltas: torch.Tensor | np.ndarray,
    cache_path: str | Path | None = None,
    split_signature: str | None = None,
    top_fraction: float = 0.10,
    num_internal_folds: int = 5,
) -> dict[str, Any]:
    """Build deterministic training-only signed-ridge targets.

    Every target is fit from donors in the other internal folds and therefore
    can never use its own observed response.  Existing caches are accepted only
    when names, split signature, settings, and bank checksum all match.
    """
    names = [str(name) for name in bank_condition_names]
    deltas = torch.as_tensor(bank_deltas, dtype=torch.float32, device="cpu")
    if deltas.ndim != 2 or deltas.shape[0] != len(names):
        raise ValueError("bank_deltas must have one row per bank condition")
    checksum = hashlib.sha256(deltas.numpy().tobytes()).hexdigest()
    # Record the requested ridge setting exactly; the solver applies a tiny
    # numerical floor only when an all-zero bank would otherwise be singular.
    ridge_lambda = float((1e-4 * deltas.square().mean()).item())
    split_sig = split_signature or hashlib.sha256(
        "\n".join(f"{name}:{_signed_oracle_split(name, num_internal_folds)}" for name in names).encode()
    ).hexdigest()
    settings = {
        "top_fraction": float(top_fraction),
        "num_internal_folds": int(num_internal_folds),
        "ridge_factor": 1e-4,
        "ridge_lambda": ridge_lambda,
        "split_signature": split_sig,
        "bank_delta_checksum": checksum,
        "bank_deltas_checksum": checksum,
    }
    expected_header = {
        "schema_version": 1,
        "condition_names": names,
        "settings": settings,
    }
    if cache_path is not None:
        path = Path(cache_path).expanduser().resolve()
        if path.is_file():
            cached = torch.load(path, map_location="cpu")
            if (
                isinstance(cached, dict)
                and cached.get("schema_version") == 1
                and cached.get("condition_names") == names
                and cached.get("settings") == settings
            ):
                return cached
            raise ValueError(f"Incompatible signed retrieval oracle cache: {path}")

    fold_ids = [_signed_oracle_split(name, num_internal_folds) for name in names]
    records: dict[str, Any] = {}
    all_negative = 0
    retained_counts: list[int] = []
    for query_idx, name in enumerate(names):
        donor_indices = [
            idx for idx, fold in enumerate(fold_ids)
            if idx != query_idx and fold != fold_ids[query_idx]
        ]
        if not donor_indices:
            # Tiny synthetic banks can leave an empty complement; keeping an
            # empty target is safe and makes the cache explicit.
            records[name] = {
                "query_index": query_idx,
                "donor_indices": [],
                "retained_donor_indices": [],
                "negative_target": torch.zeros(len(names)),
                "positive_target": torch.zeros(len(names)),
                "retained_coefficients": torch.zeros(0),
                "negative_donor_indices": [],
                "ratio_target": 0.0,
                "has_negative_mass": False,
                "retained_count": 0,
                # Full (non-top-k) signed ridge coefficients, one per
                # donor_indices entry -- used by _pretrain_signed_negative_prior
                # (S3) as a leave-one-out rank-consistency reference over the
                # whole donor pool, not just the pre-selected top fraction.
                "full_coefficients": torch.zeros(0),
            }
            continue
        donor_bank = deltas[donor_indices]
        coeff = _signed_ridge_projection(donor_bank, deltas[query_idx])
        top_k = min(max(int(math.ceil(float(top_fraction) * len(donor_indices))), 1), len(donor_indices))
        retained = torch.topk(coeff.abs(), k=top_k, largest=True, sorted=True).indices
        retained_coeff = coeff[retained]
        retained_donors = [donor_indices[int(idx)] for idx in retained.tolist()]
        negative_retained_positions = torch.nonzero(retained_coeff < 0, as_tuple=False).flatten()
        negative_donors = [
            retained_donors[int(position)] for position in negative_retained_positions.tolist()
        ]
        positive_mass = retained_coeff.clamp_min(0.0).sum()
        negative_mass = (-retained_coeff.clamp_max(0.0)).sum()
        positive_distribution = retained_coeff.clamp_min(0.0) / positive_mass.clamp_min(1e-8)
        negative_distribution = (-retained_coeff.clamp_max(0.0)) / negative_mass.clamp_min(1e-8)
        full_positive_distribution = torch.zeros(len(names), dtype=torch.float32)
        full_negative_distribution = torch.zeros(len(names), dtype=torch.float32)
        full_positive_distribution[torch.as_tensor(retained_donors)] = positive_distribution
        full_negative_distribution[torch.as_tensor(retained_donors)] = negative_distribution
        ratio = float(torch.minimum(negative_mass / positive_mass.clamp_min(1e-8), torch.tensor(1.0)).item())
        if float(negative_mass.item()) > 0:
            all_negative += 1
        retained_counts.append(top_k)
        records[name] = {
            "query_index": query_idx,
            "donor_indices": donor_indices,
            "retained_donor_indices": retained_donors,
            "retained_coefficients": retained_coeff,
            "negative_donor_indices": negative_donors,
            "negative_target": full_negative_distribution,
            "positive_target": full_positive_distribution,
            "ratio_target": ratio if float(negative_mass.item()) > 0 else 0.0,
            "has_negative_mass": bool(float(negative_mass.item()) > 0),
            "retained_count": top_k,
            "full_coefficients": coeff.detach(),
        }
    cache = {
        **expected_header,
        "ridge_lambda": ridge_lambda,
        "split_signature": split_sig,
        "bank_delta_checksum": checksum,
        "fold_ids": fold_ids,
        "records": records,
        "oracle_coverage": float(sum(bool(record.get("donor_indices")) for record in records.values()) / max(len(names), 1)),
        "negative_mass_frequency": float(all_negative / max(len(names), 1)),
        "retained_count_min": min(retained_counts) if retained_counts else 0,
        "retained_count_median": float(np.median(retained_counts)) if retained_counts else 0.0,
        "retained_count_max": max(retained_counts) if retained_counts else 0,
    }
    if cache_path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(cache, path)
    return cache


# Private spelling retained for focused tests and compatibility with earlier
# experiment notebooks.
_build_signed_retrieval_oracle_cache = build_signed_retrieval_oracle_cache


def select_signed_validation_checkpoint(
    candidates: list[dict[str, Any]],
    c0_metrics: dict[str, float],
    *,
    de_pcc_tolerance: float = 0.01,
    global_mse_tolerance: float = 0.03,
    global_delta_pcc_tolerance: float = 0.01,
) -> dict[str, Any]:
    """Apply the v2 lexicographic validation checkpoint policy.

    Candidates failing either global guardrail are rejected.  Among the
    survivors, maximize DE delta-PCC; checkpoints within ``de_pcc_tolerance``
    of the maximum are resolved by minimum DE-MSE.
    """
    if not candidates:
        raise ValueError("No validation checkpoints were provided")
    def metric(payload: dict[str, Any], *names: str, default: float) -> float:
        for name in names:
            if name in payload and payload[name] is not None:
                return float(payload[name])
        return float(default)

    c0_mse = metric(
        c0_metrics,
        "global_mse",
        "val_global_mse",
        "val/global_mse",
        "val/mse",
        default=float("inf"),
    )
    c0_pcc = metric(
        c0_metrics,
        "global_delta_pcc",
        "val_global_delta_pcc",
        "val/global_delta_pcc",
        "val/pseudo_bulked_delta_pcc",
        default=-float("inf"),
    )
    eligible = []
    for candidate in candidates:
        global_mse = metric(
            candidate,
            "global_mse",
            "val_global_mse",
            "val/global_mse",
            "val/mse",
            default=float("inf"),
        )
        global_pcc = metric(
            candidate,
            "global_delta_pcc",
            "val_global_delta_pcc",
            "val/global_delta_pcc",
            "val/pseudo_bulked_delta_pcc",
            default=-float("inf"),
        )
        if global_mse > c0_mse * (1.0 + global_mse_tolerance):
            continue
        if global_pcc < c0_pcc - global_delta_pcc_tolerance:
            continue
        eligible.append(candidate)
    if not eligible:
        raise ValueError("All signed retrieval checkpoints violate C0 global guardrails")
    best_pcc = max(
        metric(
            item,
            "de_delta_pcc",
            "val_de_delta_pcc",
            "val/de_delta_pcc",
            "val/pseudo_bulked_delta_pcc_de",
            default=-float("inf"),
        )
        for item in eligible
    )
    near_best = [
        item for item in eligible
        if metric(
            item,
            "de_delta_pcc",
            "val_de_delta_pcc",
            "val/de_delta_pcc",
            "val/pseudo_bulked_delta_pcc_de",
            default=-float("inf"),
        )
        >= best_pcc - de_pcc_tolerance
    ]
    return min(
        near_best,
        key=lambda item: metric(
            item,
            "de_mse",
            "val_de_mse",
            "val/de_mse",
            default=float("inf"),
        ),
    )


def _model_forward(
    model: torch.nn.Module,
    x: torch.Tensor,
    gene_embs: list[torch.Tensor],
    gene_pert_idx,
    *,
    bank_gene_pert_idx: Optional[torch.Tensor] = None,
    bank_gene_pert_mask: Optional[torch.Tensor] = None,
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
            bank_gene_pert_mask=bank_gene_pert_mask,
            bank_deltas=bank_deltas,
            bank_valid_mask=bank_valid_mask,
            return_aux=return_aux,
        )
    if return_aux:
        pred = model(x, gene_embs, gene_pert_idx)
        return {"pred": pred}
    return model(x, gene_embs, gene_pert_idx)


def target_align_bank_deltas(
    bank_deltas: torch.Tensor,
    bank_conditions: list[str],
    gene_to_idx: dict[str, int],
    train_ctrl_mean: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Remove each single-gene bank row's own-target knockdown spike.

    For a row whose (single) target gene is measured, the entry at that gene
    is replaced by the mean effect of the other bank rows on the gene, and
    rho = self_effect / train_ctrl_mean[target] is returned. Rows without a
    measured single target get the median rho. Uses training rows only.
    """
    deltas = bank_deltas.clone()
    col_sum = bank_deltas.sum(dim=0)
    n_bank = deltas.shape[0]
    rho = torch.full((n_bank,), float("nan"), dtype=torch.float32)
    n_aligned = 0
    for row, condition in enumerate(bank_conditions):
        genes_in = [g for g in str(condition).split("+") if g != "ctrl"]
        if len(genes_in) != 1 or gene_to_idx.get(genes_in[0], -1) < 0:
            continue
        col = gene_to_idx[genes_in[0]]
        self_effect = float(bank_deltas[row, col])
        deltas[row, col] = (col_sum[col] - self_effect) / max(n_bank - 1, 1)
        rho[row] = self_effect / max(float(train_ctrl_mean[col]), 1e-3)
        n_aligned += 1
    finite = torch.isfinite(rho)
    fill = float(rho[finite].median()) if bool(finite.any()) else 0.0
    rho = torch.where(finite, rho, torch.full_like(rho, fill))
    return deltas, rho, {"num_aligned_rows": n_aligned, "num_bank_rows": n_bank, "median_rho": fill}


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
    use_response_program_decomposition: bool = False,
    response_program_candidate_ranks: tuple[int, ...] = (4, 8, 16, 32, 64),
    target_aligned_bank: bool = False,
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
    train_de_genes, de_mask_metadata = _build_de_gene_masks(
        train_adata, list(feature_ids), return_metadata=True
    )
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

    bank_gene_counts = [len(gene_pert_idx[condition]) for condition in train_bank_conditions]
    bank_gene_stats = {
        "num_bank_conditions": len(bank_gene_counts),
        "num_multi_gene_conditions": int(sum(count > 1 for count in bank_gene_counts)),
        "gene_count_min": int(min(bank_gene_counts)) if bank_gene_counts else 0,
        "gene_count_median": float(np.median(bank_gene_counts)) if bank_gene_counts else 0.0,
        "gene_count_max": int(max(bank_gene_counts)) if bank_gene_counts else 0,
    }

    bank_deltas_tensor = (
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
    )

    # Target-aligned bank (TAR-style, disabled by default). Each single-gene
    # bank row's entry at its own measured target is the CRISPRi knockdown
    # itself, not a downstream response; it is replaced by the mean effect
    # of the other bank rows on that gene and stored as a relative
    # self-knockdown rho = self_effect / train_ctrl[target]. Train-only.
    pert_gene_expr_idx = torch.tensor(
        [gene_to_idx.get(gene, -1) for gene in pert_genes], dtype=torch.long
    )
    bank_self_rho = None
    target_aligned_bank_metadata = None
    if target_aligned_bank and bank_deltas_tensor is not None:
        train_ctrl_vec = _adata_mean_vector(train_adata[train_adata.obs["condition"].astype(str) == "ctrl"])
        bank_deltas_tensor, bank_self_rho, target_aligned_bank_metadata = target_align_bank_deltas(
            bank_deltas_tensor, train_bank_conditions, gene_to_idx, torch.as_tensor(train_ctrl_vec)
        )
        print(
            f"[ OTGenePert ] target_aligned_bank rows={target_aligned_bank_metadata['num_aligned_rows']}"
            f"/{target_aligned_bank_metadata['num_bank_rows']} median_rho={target_aligned_bank_metadata['median_rho']:.3f}",
            flush=True,
        )

    # Train-only shared/specific response decomposition (Stage A). Disabled
    # by default; requires a handful of bank items to make internal-fold rank
    # selection meaningful.
    response_program_basis = None
    if (
        use_response_program_decomposition
        and bank_deltas_tensor is not None
        and len(train_bank_conditions) >= 4
    ):
        response_program_basis = fit_response_program_basis(
            bank_deltas_tensor,
            train_bank_conditions,
            candidate_ranks=tuple(response_program_candidate_ranks),
        )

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
        bank_gene_pert_idx=(
            torch.tensor(
                [
                    gene_pert_idx[condition]
                    + [0]
                    * (
                        max(len(gene_pert_idx[c]) for c in train_bank_conditions)
                        - len(gene_pert_idx[condition])
                    )
                    for condition in train_bank_conditions
                ],
                dtype=torch.long,
            )
            if train_bank_conditions
            else None
        ),
        bank_deltas=bank_deltas_tensor,
        bank_program_mu=response_program_basis["mu"] if response_program_basis else None,
        bank_program_basis=response_program_basis["basis"] if response_program_basis else None,
        bank_program_coefficients=response_program_basis["coefficients"] if response_program_basis else None,
        bank_program_metadata=response_program_basis["metadata"] if response_program_basis else None,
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
        bank_gene_pert_mask=(
            torch.tensor(
                [
                    [True] * len(gene_pert_idx[condition])
                    + [False] * (max(len(gene_pert_idx[c]) for c in train_bank_conditions) - len(gene_pert_idx[condition]))
                    for condition in train_bank_conditions
                ],
                dtype=torch.bool,
            )
            if train_bank_conditions
            else None
        ),
        pert_gene_names=list(pert_genes),
        de_mask_metadata=de_mask_metadata,
        bank_gene_stats=bank_gene_stats,
        pert_gene_expr_idx=pert_gene_expr_idx,
        bank_self_rho=bank_self_rho,
        target_aligned_bank_metadata=target_aligned_bank_metadata,
    )


def build_ot_gene_pert_model(
    artifacts: OTGenePertArtifacts,
    *,
    target_self_knockdown: bool = False,
    **kwargs: Any,
) -> torch.nn.Module:
    """Build the OT-Gene-Pert model; optionally enable the retrieved target
    self-knockdown term (requires prepare_ot_gene_pert_data(...,
    target_aligned_bank=True) so bank_self_rho is available)."""
    model = _build_ot_gene_pert_model_base(artifacts, **kwargs)
    if target_self_knockdown:
        if artifacts.bank_self_rho is None or artifacts.pert_gene_expr_idx is None:
            raise ValueError("target_self_knockdown=True requires target_aligned_bank=True")
        if not hasattr(model, "enable_target_self_knockdown"):
            raise ValueError(f"model type {type(model).__name__} does not support target_self_knockdown")
        if artifacts.train_ctrl_mean is None:
            raise ValueError("target_self_knockdown requires a train control mean")
        model.enable_target_self_knockdown(
            pert_gene_expr_idx=artifacts.pert_gene_expr_idx,
            bank_self_rho=artifacts.bank_self_rho,
            ctrl_mean=artifacts.train_ctrl_mean,
        )
        print("[ OTGenePert ] target_self_knockdown enabled", flush=True)
    return model


def _build_ot_gene_pert_model_base(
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
    signed_response_dim: int = 64,
    signed_correction_enabled: bool = True,
    signed_negative_retrieval_alpha: Optional[float] = None,
    signed_negative_retrieval_temperature: Optional[float] = None,
    retrieval_confidence_gain_enabled: bool = False,
    retrieval_confidence_gain_min: float = 0.5,
    retrieval_confidence_gain_max: float = 1.5,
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
            retrieval_confidence_gain_enabled=retrieval_confidence_gain_enabled,
            retrieval_confidence_gain_min=retrieval_confidence_gain_min,
            retrieval_confidence_gain_max=retrieval_confidence_gain_max,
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
            signed_response_dim=signed_response_dim,
            signed_correction_enabled=signed_correction_enabled,
            signed_negative_retrieval_alpha=signed_negative_retrieval_alpha,
            signed_negative_retrieval_temperature=signed_negative_retrieval_temperature,
            retrieval_confidence_gain_enabled=retrieval_confidence_gain_enabled,
            retrieval_confidence_gain_min=retrieval_confidence_gain_min,
            retrieval_confidence_gain_max=retrieval_confidence_gain_max,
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
            signed_response_dim=signed_response_dim,
            signed_correction_enabled=signed_correction_enabled,
            signed_negative_retrieval_alpha=signed_negative_retrieval_alpha,
            signed_negative_retrieval_temperature=signed_negative_retrieval_temperature,
            retrieval_confidence_gain_enabled=retrieval_confidence_gain_enabled,
            retrieval_confidence_gain_min=retrieval_confidence_gain_min,
            retrieval_confidence_gain_max=retrieval_confidence_gain_max,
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
        bank_gene_pert_mask=(
            artifacts.bank_gene_pert_mask.to(device)
            if getattr(artifacts, "bank_gene_pert_mask", None) is not None
            else None
        ),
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
    bank_gene_pert_mask: torch.Tensor | None = None,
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
            query_values = bank_gene_pert_idx[bank_index]
            if bank_gene_pert_idx.ndim == 1:
                query_idx = query_values.reshape(1)
            else:
                query_mask = (
                    bank_gene_pert_mask[bank_index].bool()
                    if bank_gene_pert_mask is not None
                    else query_values.ge(0)
                )
                query_idx = query_values[query_mask]
            target_delta = bank_deltas[bank_index]
            optimizer.zero_grad(set_to_none=True)
            losses = model.od_rsr_teacher_forced_loss(
                x=global_ctrl_mean.unsqueeze(0),
                gene_embs=gene_embs,
                query_idx=query_idx,
                bank_gene_pert_idx=bank_gene_pert_idx,
                bank_gene_pert_mask=bank_gene_pert_mask,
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


def _pretrain_signed_residual(
    *,
    model: torch.nn.Module,
    gene_embs: list[torch.Tensor],
    bank_gene_pert_idx: torch.Tensor,
    bank_gene_pert_mask: torch.Tensor | None,
    bank_deltas: torch.Tensor,
    bank_condition_names: list[str],
    bank_primary_pert_names: list[str] | None,
    global_ctrl_mean: torch.Tensor,
    device: torch.device,
    epochs: int,
    lr: float,
    patience: int = 10,
) -> dict[str, float]:
    """Train only the signed residual modules against held-out bank responses."""
    if epochs <= 0 or not bank_condition_names:
        return {}
    modules = [getattr(model, "signed_negative_scorer", None), getattr(model, "signed_response_encoder", None), getattr(model, "signed_negative_ratio_gate", None)]
    params = [p for module in modules if module is not None for p in module.parameters()]
    if not params:
        return {}
    previous = [(p, p.requires_grad) for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad_(False)
    for p in params:
        p.requires_grad_(True)
    if hasattr(model, "set_signed_correction_enabled"):
        model.set_signed_correction_enabled(True)
    optimizer = torch.optim.Adam(params, lr=lr)
    bank_deltas = bank_deltas.to(device).detach()
    bank_gene_pert_idx = bank_gene_pert_idx.to(device)
    bank_gene_pert_mask = bank_gene_pert_mask.to(device).bool() if bank_gene_pert_mask is not None else None
    control_x = global_ctrl_mean.unsqueeze(0).to(device)
    losses: list[float] = []
    best_loss = float("inf")
    stale_epochs = 0
    for _ in range(epochs):
        model.eval()
        order = list(range(len(bank_condition_names)))
        random.shuffle(order)
        total = 0.0
        count = 0
        for bank_index in order:
            valid_mask = _build_bank_valid_mask(
                current_condition_name=bank_condition_names[bank_index],
                bank_condition_names=bank_condition_names,
                bank_primary_pert_names=bank_primary_pert_names,
                device=device,
            )
            if valid_mask is None or not bool(valid_mask.any().item()):
                continue
            query_idx = _bank_row_query_indices(bank_gene_pert_idx, bank_gene_pert_mask, bank_index)
            optimizer.zero_grad(set_to_none=True)
            latent_stack, source_weights, _, _ = model._source_components(control_x, gene_embs, query_idx)
            retrieved, _, _ = model._retrieve_delta_prior(
                gene_embs=gene_embs,
                query_gene_pert_idx=query_idx,
                bank_gene_pert_idx=bank_gene_pert_idx,
                bank_gene_pert_mask=bank_gene_pert_mask,
                bank_deltas=bank_deltas,
                source_weights=source_weights,
                latent_stack=latent_stack,
                bank_valid_mask=valid_mask,
            )
            loss = F.smooth_l1_loss(retrieved, bank_deltas[bank_index : bank_index + 1])
            loss.backward()
            optimizer.step()
            total += float(loss.item())
            count += 1
        epoch_loss = total / max(count, 1)
        losses.append(epoch_loss)
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            stale_epochs = 0
        else:
            stale_epochs += 1
            if patience > 0 and stale_epochs >= patience:
                break
    for p, state in previous:
        p.requires_grad_(state)
    return {
        "signed_pretrain_response_reconstruction_initial": losses[0],
        "signed_pretrain_response_reconstruction_final": losses[-1],
    }


def _pretrain_signed_negative_prior(
    *,
    model: torch.nn.Module,
    gene_embs: list[torch.Tensor],
    bank_gene_pert_idx: torch.Tensor,
    bank_gene_pert_mask: torch.Tensor | None,
    bank_deltas: torch.Tensor,
    bank_condition_names: list[str],
    bank_primary_pert_names: list[str] | None,
    global_ctrl_mean: torch.Tensor,
    device: torch.device,
    epochs: int,
    lr: float,
    oracle_cache: dict[str, Any],
    rank_consistency_coeff: float = 1.0,
    rank_consistency_num_pairs: int = 64,
) -> dict[str, float]:
    """S3: leave-one-bank-item-out pretraining for the negative (signed)
    branch's raw pre-Entmax score, mirroring Stage B's pairwise
    rank-consistency mechanism (``_pairwise_rank_consistency_loss``) but with
    a different reference signal.

    Root cause (agent a98c7a7c128e7e440, 2026-09-25): S1/S2's negative branch
    collapsed to a single hard-selected donor (support size 1) for ~100% of
    ~2800 evaluated queries across every fold/dataset, while the signed-ridge
    oracle needs 26-39 donors on K562/RPE1. Part of this is architectural
    (Entmax sparsity, addressed by the decoupled negative alpha/temperature
    on the model), and part is that the existing oracle CE/Huber losses only
    ever moved *which* single donor wins, never broadened support, because
    they regress toward an absolute target through a hyper-sparse map.

    Stage B's own reference (cosine similarity of PCA program coefficients)
    is deliberately NOT reused here: it is a marginal (donor, target)
    quantity, but whether a donor needs a *negative* ridge coefficient is a
    partial/multivariate property conditioned on every other retained donor
    simultaneously (a suppressor-variable / multicollinearity effect).
    ``delta_coefficient_direction_analysis`` already measured 35-42% of the
    negative coefficient mass sitting on donors with *positive* cosine
    similarity to the target on K562/RPE1 -- reusing that reference would
    train the negative branch to rank those donors the wrong way. Instead the
    reference here is ``-full_coefficients`` from the already-built signed
    ridge oracle cache (``build_signed_retrieval_oracle_cache``): a joint fit
    over the whole leave-one-out donor pool, computed once per condition
    before any pretraining epoch (not refit per stochastic episode), so this
    stays cheap across many episodes.

    Only ``signed_negative_scorer``/``signed_response_encoder`` are updated;
    ``signed_negative_ratio_gate`` is intentionally left frozen here -- S3
    defers magnitude-gate changes pending measurement of how much the ratio
    problem resolves once support-size collapse alone is fixed.
    """
    if (
        epochs <= 0
        or bank_gene_pert_idx is None
        or bank_deltas is None
        or not bank_condition_names
        or global_ctrl_mean is None
    ):
        return {}
    modules = [getattr(model, "signed_negative_scorer", None), getattr(model, "signed_response_encoder", None)]
    params = [p for module in modules if module is not None for p in module.parameters()]
    if not params:
        return {}
    records = oracle_cache.get("records", {}) if oracle_cache else {}
    if not records:
        return {}

    previous = [(p, p.requires_grad) for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad_(False)
    for p in params:
        p.requires_grad_(True)
    if hasattr(model, "set_signed_correction_enabled"):
        model.set_signed_correction_enabled(True)

    optimizer = torch.optim.Adam(params, lr=lr)
    bank_deltas = bank_deltas.to(device).detach()
    bank_gene_pert_idx = bank_gene_pert_idx.to(device)
    bank_gene_pert_mask = bank_gene_pert_mask.to(device).bool() if bank_gene_pert_mask is not None else None
    control_x = global_ctrl_mean.unsqueeze(0).to(device)

    eligible = [
        idx
        for idx, name in enumerate(bank_condition_names)
        if name in records
        and torch.is_tensor(records[name].get("full_coefficients"))
        and records[name]["full_coefficients"].numel() >= 2
        and len(records[name].get("donor_indices", [])) == records[name]["full_coefficients"].numel()
    ]
    if not eligible:
        for p, state in previous:
            p.requires_grad_(state)
        return {}

    history: list[float] = []
    pbar = tqdm(range(epochs), desc="[ OTGenePert SignedNegativePretrain ]")
    for _ in pbar:
        model.eval()
        order = list(eligible)
        random.shuffle(order)
        total = 0.0
        count = 0
        for bank_index in order:
            condition_name = bank_condition_names[bank_index]
            record = records[condition_name]
            donor_indices = record["donor_indices"]
            full_coefficients = record["full_coefficients"]
            valid_mask = _build_bank_valid_mask(
                current_condition_name=condition_name,
                bank_condition_names=bank_condition_names,
                bank_primary_pert_names=bank_primary_pert_names,
                device=device,
            )
            if valid_mask is None or not bool(valid_mask.any().item()):
                continue
            query_gene_pert_idx = _bank_row_query_indices(bank_gene_pert_idx, bank_gene_pert_mask, bank_index)

            optimizer.zero_grad(set_to_none=True)
            latent_stack, source_weights, _, _ = model._source_components(control_x, gene_embs, query_gene_pert_idx)
            _, _, retrieval_debug = model._retrieve_delta_prior(
                gene_embs=gene_embs,
                query_gene_pert_idx=query_gene_pert_idx,
                bank_gene_pert_idx=bank_gene_pert_idx,
                bank_deltas=bank_deltas,
                source_weights=source_weights,
                latent_stack=latent_stack,
                bank_valid_mask=valid_mask,
                bank_gene_pert_mask=bank_gene_pert_mask,
            )
            raw_scores = retrieval_debug.get("negative_raw_scores_tensor")
            if not torch.is_tensor(raw_scores):
                continue
            donor_idx_tensor = torch.as_tensor(donor_indices, device=device, dtype=torch.long)
            predicted_scores = raw_scores[donor_idx_tensor]
            # Rank by how strongly a donor needs a *negative* coefficient:
            # -coefficient, so the most-negative donors get the highest
            # reference value and should receive the highest raw score.
            reference_similarity = (-full_coefficients.to(device)).detach()
            rank_loss = _pairwise_rank_consistency_loss(
                predicted_scores,
                reference_similarity,
                num_pairs=rank_consistency_num_pairs,
            )
            loss = float(rank_consistency_coeff) * rank_loss
            loss.backward()
            optimizer.step()
            total += float(rank_loss.item())
            count += 1
        history.append(total / max(count, 1))
        pbar.set_postfix({"rank_loss": f"{history[-1]:.4f}"})

    for p, state in previous:
        p.requires_grad_(state)
    if not history:
        return {}
    return {
        "signed_negative_pretrain_rank_loss_initial": history[0],
        "signed_negative_pretrain_rank_loss_final": history[-1],
    }


def _dump_signed_negative_diagnostics(
    *,
    model: torch.nn.Module,
    gene_embs: list[torch.Tensor],
    bank_gene_pert_idx: torch.Tensor,
    bank_gene_pert_mask: torch.Tensor | None,
    bank_deltas: torch.Tensor,
    bank_condition_names: list[str],
    bank_primary_pert_names: list[str] | None,
    global_ctrl_mean: torch.Tensor,
    device: torch.device,
    oracle_cache: dict[str, Any],
) -> dict[str, Any]:
    """Read-only snapshot of the negative branch's per-condition behavior.

    Added for the post-S3 alpha/temperature screen (2026-09-27): S3's
    alpha~1.0/temperature~1.0 fixed the earlier rank-1 collapse but overshot
    to near-full-bank diffusion. This reuses the exact forward call
    ``_pretrain_signed_negative_prior`` uses (``model._retrieve_delta_prior``)
    with no optimizer step, so a grid of (alpha, temperature) settings can be
    compared on support size, magnitude ratio, and rank-consistency accuracy
    against the leave-one-out signed-ridge oracle without any training.
    """
    if bank_gene_pert_idx is None or bank_deltas is None or not bank_condition_names or global_ctrl_mean is None:
        return {}
    records = oracle_cache.get("records", {}) if oracle_cache else {}
    if not records:
        return {}

    bank_deltas = bank_deltas.to(device).detach()
    bank_gene_pert_idx = bank_gene_pert_idx.to(device)
    bank_gene_pert_mask = bank_gene_pert_mask.to(device).bool() if bank_gene_pert_mask is not None else None
    control_x = global_ctrl_mean.unsqueeze(0).to(device)

    eligible = [
        idx
        for idx, name in enumerate(bank_condition_names)
        if name in records
        and torch.is_tensor(records[name].get("full_coefficients"))
        and records[name]["full_coefficients"].numel() >= 2
        and len(records[name].get("donor_indices", [])) == records[name]["full_coefficients"].numel()
    ]
    if not eligible:
        return {}

    def _rank_correlation(x: torch.Tensor, y: torch.Tensor) -> float:
        if x.numel() < 2:
            return float("nan")

        def _rank(t: torch.Tensor) -> torch.Tensor:
            order = torch.argsort(t)
            ranks = torch.empty_like(order, dtype=torch.float32)
            ranks[order] = torch.arange(t.numel(), dtype=torch.float32, device=t.device)
            return ranks

        rx, ry = _rank(x), _rank(y)
        rx, ry = rx - rx.mean(), ry - ry.mean()
        denom = (rx.norm() * ry.norm()).clamp_min(1e-8)
        return float((rx * ry).sum() / denom)

    was_training = model.training
    model.eval()
    per_condition: list[dict[str, Any]] = []
    with torch.no_grad():
        for bank_index in eligible:
            condition_name = bank_condition_names[bank_index]
            record = records[condition_name]
            donor_indices = record["donor_indices"]
            full_coefficients = record["full_coefficients"]
            valid_mask = _build_bank_valid_mask(
                current_condition_name=condition_name,
                bank_condition_names=bank_condition_names,
                bank_primary_pert_names=bank_primary_pert_names,
                device=device,
            )
            if valid_mask is None or not bool(valid_mask.any().item()):
                continue
            query_gene_pert_idx = _bank_row_query_indices(bank_gene_pert_idx, bank_gene_pert_mask, bank_index)
            latent_stack, source_weights, _, _ = model._source_components(control_x, gene_embs, query_gene_pert_idx)
            _, _, retrieval_debug = model._retrieve_delta_prior(
                gene_embs=gene_embs,
                query_gene_pert_idx=query_gene_pert_idx,
                bank_gene_pert_idx=bank_gene_pert_idx,
                bank_deltas=bank_deltas,
                source_weights=source_weights,
                latent_stack=latent_stack,
                bank_valid_mask=valid_mask,
                bank_gene_pert_mask=bank_gene_pert_mask,
            )
            raw_scores = retrieval_debug.get("negative_raw_scores_tensor")
            rank_corr = float("nan")
            if torch.is_tensor(raw_scores):
                donor_idx_tensor = torch.as_tensor(donor_indices, device=device, dtype=torch.long)
                predicted = raw_scores[donor_idx_tensor].detach()
                reference = (-full_coefficients.to(device)).detach()
                rank_corr = _rank_correlation(predicted, reference)
            per_condition.append(
                {
                    "condition": condition_name,
                    "negative_support_size": retrieval_debug.get("negative_support_size"),
                    "positive_support_size": retrieval_debug.get("positive_support_size"),
                    "negative_max_weight": retrieval_debug.get("negative_max_weight"),
                    "negative_ratio": retrieval_debug.get("negative_ratio"),
                    "positive_norm": retrieval_debug.get("positive_norm"),
                    "negative_norm": retrieval_debug.get("negative_norm"),
                    "negative_weight_entropy": retrieval_debug.get("negative_weight_entropy"),
                    "negative_branch_empty": retrieval_debug.get("negative_branch_empty"),
                    "rank_correlation_vs_oracle": rank_corr,
                    "oracle_retained_count": int(record.get("retained_count", 0)),
                    "oracle_donor_pool_size": len(donor_indices),
                }
            )
    model.train(was_training)
    if not per_condition:
        return {}

    def _mean(key: str) -> float:
        vals = [
            row[key]
            for row in per_condition
            if row[key] is not None and not (isinstance(row[key], float) and math.isnan(row[key]))
        ]
        return float(sum(vals) / len(vals)) if vals else float("nan")

    mean_positive_norm = _mean("positive_norm")
    mean_negative_norm = _mean("negative_norm")
    return {
        "num_conditions": len(per_condition),
        "mean_negative_support_size": _mean("negative_support_size"),
        "mean_positive_support_size": _mean("positive_support_size"),
        "mean_negative_ratio": _mean("negative_ratio"),
        "mean_positive_norm": mean_positive_norm,
        "mean_negative_norm": mean_negative_norm,
        "mean_negative_norm_over_positive_norm": (
            mean_negative_norm / mean_positive_norm if mean_positive_norm else float("nan")
        ),
        "mean_negative_weight_entropy": _mean("negative_weight_entropy"),
        "mean_rank_correlation_vs_oracle": _mean("rank_correlation_vs_oracle"),
        "mean_oracle_retained_count": _mean("oracle_retained_count"),
        "mean_oracle_donor_pool_size": _mean("oracle_donor_pool_size"),
        "per_condition": per_condition,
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
    retrieval_pretrain_rank_consistency_coeff: float = 0.0,
    retrieval_pretrain_rank_consistency_num_pairs: int = 64,
    retrieval_pretrain_only_eval: bool = False,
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
    init_checkpoint_path: Optional[str] = None,
    signed_oracle_cache_path: Optional[str] = None,
    signed_oracle_distribution_coeff: float = 0.0,
    signed_oracle_ratio_coeff: float = 0.0,
    freeze_positive_retrieval: bool = False,
    signed_negative_pretrain_epochs: int = 0,
    signed_negative_pretrain_lr: float = 1e-3,
    signed_negative_pretrain_rank_consistency_coeff: float = 1.0,
    signed_negative_pretrain_rank_consistency_num_pairs: int = 64,
    signed_negative_entropy_coeff: float = 0.0,
    signed_negative_diagnostic_dump_path: Optional[str] = None,
    signed_negative_diagnostic_only: bool = False,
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
    bank_gene_pert_mask = getattr(artifacts, "bank_gene_pert_mask", None)
    bank_gene_pert_mask = bank_gene_pert_mask.to(device) if bank_gene_pert_mask is not None else None
    bank_deltas = artifacts.bank_deltas.to(device) if artifacts.bank_deltas is not None else None
    bank_de_masks = getattr(artifacts, "bank_de_masks", None)
    bank_condition_names = artifacts.bank_condition_names
    bank_primary_pert_names = artifacts.bank_primary_pert_names
    bank_program_coefficients = getattr(artifacts, "bank_program_coefficients", None)
    de_coefficients = (
        de_genes_coeff,
        delta_cosine_de_coeff,
        retrieval_pretrain_de_reconstruction_coeff,
        retrieval_pretrain_de_delta_pearson_coeff,
        final_de_reconstruction_coeff,
    )
    training_de_coverage = validate_training_de_mask_coverage(bank_de_masks, *de_coefficients)

    if init_checkpoint_path:
        checkpoint = Path(init_checkpoint_path).expanduser().resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Signed retrieval initialization checkpoint not found: {checkpoint}")
        state = torch.load(checkpoint, map_location=device)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(
            f"[ OTGenePert ] signed_init_checkpoint={checkpoint} missing={len(missing)} unexpected={len(unexpected)}",
            flush=True,
        )

    signed_oracle_cache: dict[str, Any] = {"records": {}}
    if (
        signed_oracle_distribution_coeff > 0
        or signed_oracle_ratio_coeff > 0
        or signed_negative_pretrain_epochs > 0
    ) and getattr(model, "signed_retrieval_mode", "none") == "residual_dual_signed" and bank_deltas is not None and bank_condition_names:
        signed_oracle_cache = build_signed_retrieval_oracle_cache(
            bank_condition_names=bank_condition_names,
            bank_deltas=bank_deltas,
            cache_path=signed_oracle_cache_path,
        )
    # Positive retrieval is a C0 anchor for v2.  Explicit parameter grouping
    # below keeps the new negative head trainable when this flag is enabled.
    if freeze_positive_retrieval and hasattr(model, "source_adapters"):
        for module in (model.source_adapters, model.source_scores):
            for parameter in module.parameters():
                parameter.requires_grad_(False)

    is_signed_residual = getattr(model, "signed_retrieval_mode", "none") == "residual_dual_signed"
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
            bank_gene_pert_mask=bank_gene_pert_mask,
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
    effective_pretrain_epochs = 0 if (is_signed_residual and init_checkpoint_path) else pretrain_epochs
    pretrain_pbar = tqdm(range(effective_pretrain_epochs), desc="[ OTGenePert Pretrain ]")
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
                bank_gene_pert_mask=bank_gene_pert_mask,
                bank_deltas=bank_deltas,
            )
            loss = mse(x_y, x_y_recon)
            loss.backward()
            optimizer_pretrain.step()
            loss_epoch += float(loss.item())
        pretrain_pbar.set_postfix({"loss": f"{(loss_epoch / max(len(train_loader), 1)):.3f}"})

    signed_pretrain_stats = {}
    if (
        is_signed_residual
        and bank_gene_pert_idx is not None
        and bank_deltas is not None
        and bank_condition_names
        and init_checkpoint_path
        and global_ctrl_mean is not None
    ):
        signed_pretrain_stats = _pretrain_signed_residual(
            model=model,
            gene_embs=gene_embs,
            bank_gene_pert_idx=bank_gene_pert_idx,
            bank_gene_pert_mask=bank_gene_pert_mask,
            bank_deltas=bank_deltas,
            bank_condition_names=bank_condition_names,
            bank_primary_pert_names=bank_primary_pert_names,
            global_ctrl_mean=global_ctrl_mean,
            device=device,
            epochs=retrieval_pretrain_epochs,
            lr=retrieval_pretrain_lr,
            patience=early_stop_patience,
        )
    signed_negative_pretrain_stats = {}
    if (
        is_signed_residual
        and bank_gene_pert_idx is not None
        and bank_deltas is not None
        and bank_condition_names
        and init_checkpoint_path
        and global_ctrl_mean is not None
        and signed_negative_pretrain_epochs > 0
    ):
        signed_negative_pretrain_stats = _pretrain_signed_negative_prior(
            model=model,
            gene_embs=gene_embs,
            bank_gene_pert_idx=bank_gene_pert_idx,
            bank_gene_pert_mask=bank_gene_pert_mask,
            bank_deltas=bank_deltas,
            bank_condition_names=bank_condition_names,
            bank_primary_pert_names=bank_primary_pert_names,
            global_ctrl_mean=global_ctrl_mean,
            device=device,
            epochs=signed_negative_pretrain_epochs,
            lr=signed_negative_pretrain_lr,
            oracle_cache=signed_oracle_cache,
            rank_consistency_coeff=signed_negative_pretrain_rank_consistency_coeff,
            rank_consistency_num_pairs=signed_negative_pretrain_rank_consistency_num_pairs,
        )
        if signed_negative_pretrain_stats:
            print(
                "[ OTGenePert ] signed_negative_pretrain "
                f"rank_loss_initial={signed_negative_pretrain_stats['signed_negative_pretrain_rank_loss_initial']:.4f} "
                f"rank_loss_final={signed_negative_pretrain_stats['signed_negative_pretrain_rank_loss_final']:.4f}",
                flush=True,
            )
    retrieval_pretrain_stats = _pretrain_retrieval_prior(
        model=model,
        gene_embs=gene_embs,
        bank_gene_pert_idx=bank_gene_pert_idx,
        bank_deltas=bank_deltas,
        bank_gene_pert_mask=bank_gene_pert_mask,
        bank_de_masks=bank_de_masks,
        bank_condition_names=bank_condition_names,
        bank_primary_pert_names=bank_primary_pert_names,
        global_ctrl_mean=global_ctrl_mean,
        device=device,
        epochs=0 if signed_pretrain_stats else retrieval_pretrain_epochs,
        lr=retrieval_pretrain_lr,
        mse_coeff=retrieval_pretrain_mse_coeff,
        cosine_coeff=retrieval_pretrain_cosine_coeff,
        magnitude_coeff=retrieval_pretrain_magnitude_coeff,
        de_reconstruction_coeff=retrieval_pretrain_de_reconstruction_coeff,
        de_delta_pearson_coeff=retrieval_pretrain_de_delta_pearson_coeff,
        signed_overlap_coeff=signed_overlap_coeff,
        bank_program_coefficients=bank_program_coefficients,
        rank_consistency_coeff=retrieval_pretrain_rank_consistency_coeff,
        rank_consistency_num_pairs=retrieval_pretrain_rank_consistency_num_pairs,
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
        bank_gene_pert_mask=bank_gene_pert_mask,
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
    if (metric_pretrain_stats or retrieval_pretrain_stats) and freeze_metric_after_pretrain:
        if is_signed_residual and hasattr(model, "positive_retrieval_parameters"):
            # Signed v2 keeps the newly introduced negative scorer, response
            # encoder, and ratio gate trainable after pretraining.
            for parameter in model.positive_retrieval_parameters():
                parameter.requires_grad_(False)
        elif hasattr(model, "set_metric_learning_frozen"):
            model.set_metric_learning_frozen(True)
        print("[ OTGenePert ] retrieval_metric_frozen=true", flush=True)

    # Signed modules use a faster learning rate; composed/refiner and scale
    # parameters retain the baseline fine-tuning rate.  Parameters marked
    # frozen above are intentionally omitted from both groups.
    signed_param_ids = {
        id(parameter)
        for module_name in ("signed_negative_scorer", "signed_response_encoder", "signed_negative_ratio_gate")
        for parameter in (getattr(model, module_name, None).parameters() if getattr(model, module_name, None) is not None else [])
    }
    fast_params = [p for p in model.parameters() if p.requires_grad and id(p) in signed_param_ids]
    base_params = [p for p in model.parameters() if p.requires_grad and id(p) not in signed_param_ids]
    param_groups = []
    if base_params:
        param_groups.append({"params": base_params, "lr": lr})
    if fast_params:
        param_groups.append({"params": fast_params, "lr": 1e-3 if is_signed_residual else lr})
    optimizer = torch.optim.Adam(param_groups, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.2)

    best_val_loss = float("inf")
    best_model_state = copy.deepcopy(model.state_dict())
    no_improve_epochs = 0
    history = {"train_loss": [], "val_loss": []}
    for key, value in training_de_coverage.items():
        history[f"de_mask_{key}"] = [float(value)]
    if signed_pretrain_stats:
        history["signed_pretrain_response_reconstruction"] = [
            signed_pretrain_stats["signed_pretrain_response_reconstruction_initial"],
            signed_pretrain_stats["signed_pretrain_response_reconstruction_final"],
        ]
    if signed_negative_pretrain_stats:
        history["signed_negative_pretrain_rank_loss"] = [
            signed_negative_pretrain_stats["signed_negative_pretrain_rank_loss_initial"],
            signed_negative_pretrain_stats["signed_negative_pretrain_rank_loss_final"],
        ]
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
            "retrieval_pretrain_rank_consistency",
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
    if signed_oracle_cache.get("records"):
        history["signed_oracle_oracle_coverage"] = [float(signed_oracle_cache.get("oracle_coverage", 0.0))]
        history["signed_oracle_negative_mass_frequency"] = [float(signed_oracle_cache.get("negative_mass_frequency", 0.0))]

    if retrieval_pretrain_only_eval:
        pretrain_only_val_metrics = _score_retrieval_prior_against_validation(
            model=model,
            val_loader=val_loader,
            gene_embs=gene_embs,
            bank_gene_pert_idx=bank_gene_pert_idx,
            bank_gene_pert_mask=bank_gene_pert_mask,
            bank_deltas=bank_deltas,
            bank_condition_names=bank_condition_names,
            bank_primary_pert_names=bank_primary_pert_names,
            global_ctrl_mean=global_ctrl_mean,
            device=device,
        )
        for key, value in pretrain_only_val_metrics.items():
            history[f"retrieval_pretrain_only_val_{key}"] = [float(value)]
        if pretrain_only_val_metrics:
            print(
                "[ OTGenePert ] retrieval_pretrain_only_val "
                f"de_delta_pcc={pretrain_only_val_metrics.get('de_delta_pcc', float('nan')):.4f} "
                f"de_mse={pretrain_only_val_metrics.get('de_mse', float('nan')):.4f} "
                f"n_conditions={int(pretrain_only_val_metrics.get('num_conditions', 0))}",
                flush=True,
            )

    if signed_negative_diagnostic_dump_path or signed_negative_diagnostic_only:
        signed_negative_diagnostics = _dump_signed_negative_diagnostics(
            model=model,
            gene_embs=gene_embs,
            bank_gene_pert_idx=bank_gene_pert_idx,
            bank_gene_pert_mask=bank_gene_pert_mask,
            bank_deltas=bank_deltas,
            bank_condition_names=bank_condition_names,
            bank_primary_pert_names=bank_primary_pert_names,
            global_ctrl_mean=global_ctrl_mean,
            device=device,
            oracle_cache=signed_oracle_cache,
        )
        if signed_negative_diagnostics:
            print(
                "[ OTGenePert ] signed_negative_diagnostics "
                f"n={signed_negative_diagnostics.get('num_conditions', 0)} "
                f"mean_neg_support={signed_negative_diagnostics.get('mean_negative_support_size', float('nan')):.2f} "
                f"mean_neg_over_pos_norm={signed_negative_diagnostics.get('mean_negative_norm_over_positive_norm', float('nan')):.4f} "
                f"mean_rank_corr={signed_negative_diagnostics.get('mean_rank_correlation_vs_oracle', float('nan')):.4f}",
                flush=True,
            )
        if signed_negative_diagnostic_dump_path:
            import json

            dump_path = Path(signed_negative_diagnostic_dump_path).expanduser().resolve()
            dump_path.parent.mkdir(parents=True, exist_ok=True)
            with open(dump_path, "w") as fh:
                json.dump(signed_negative_diagnostics, fh, indent=2)
        if signed_negative_diagnostic_only:
            return model, history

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
        total_train_signed_distribution = 0.0
        total_train_signed_ratio = 0.0
        signed_sign_correct = 0
        signed_sign_total = 0
        signed_ratio_predictions: list[float] = []
        signed_ratio_targets: list[float] = []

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
                bank_gene_pert_mask=bank_gene_pert_mask,
                bank_deltas=bank_deltas,
                bank_valid_mask=bank_valid_mask,
                return_aux=True,
            )
            pred = model_out["pred"]
            od_rsr_loss_value = pred.sum() * 0.0
            signed_distribution_loss = pred.sum() * 0.0
            signed_ratio_loss = pred.sum() * 0.0
            if is_signed_residual and current_condition_name in signed_oracle_cache.get("records", {}):
                record_for_metrics = signed_oracle_cache["records"][current_condition_name]
                coefficients = model_out.get("retrieval_debug", {}).get("full_bank_coefficients")
                target_pos = record_for_metrics.get("positive_target")
                target_neg = record_for_metrics.get("negative_target")
                if torch.is_tensor(coefficients) and torch.is_tensor(target_pos) and torch.is_tensor(target_neg):
                    oracle_signed = (target_pos - target_neg).to(coefficients.device)
                    support = oracle_signed.abs() > 0
                    if bool(support.any().item()):
                        predicted_sign = torch.sign(coefficients.detach()[support])
                        oracle_sign = torch.sign(oracle_signed.to(coefficients.device)[support])
                        signed_sign_correct += int((predicted_sign == oracle_sign).sum().item())
                        signed_sign_total += int(support.sum().item())
                ratio_metric = model_out.get("retrieval_debug", {}).get("negative_ratio_tensor")
                if torch.is_tensor(ratio_metric):
                    signed_ratio_predictions.append(float(ratio_metric.detach().item()))
                    signed_ratio_targets.append(float(record_for_metrics.get("ratio_target", 0.0)))
            if (
                signed_oracle_distribution_coeff > 0
                and is_signed_residual
                and current_condition_name in signed_oracle_cache.get("records", {})
            ):
                record = signed_oracle_cache["records"][current_condition_name]
                target = record.get("negative_target")
                donor_indices = record.get("negative_donor_indices", [])
                negative_weights = model_out.get("retrieval_debug", {}).get(
                    "negative_full_bank_weights_tensor",
                    model_out.get("retrieval_debug", {}).get("negative_full_bank_weights"),
                )
                if record.get("has_negative_mass", False) and torch.is_tensor(target) and target.numel() > 0 and torch.is_tensor(negative_weights) and donor_indices:
                    target = target.to(device=device, dtype=negative_weights.dtype)
                    selected = negative_weights[torch.as_tensor(donor_indices, device=device, dtype=torch.long)]
                    target = target[torch.as_tensor(donor_indices, device=device, dtype=torch.long)]
                    signed_distribution_loss = -(target * selected.clamp_min(1e-8).log()).sum()
            if (
                signed_oracle_ratio_coeff > 0
                and is_signed_residual
                and current_condition_name in signed_oracle_cache.get("records", {})
            ):
                record = signed_oracle_cache["records"][current_condition_name]
                predicted_ratio = model_out.get("retrieval_debug", {}).get("negative_ratio_tensor")
                if torch.is_tensor(predicted_ratio):
                    signed_ratio_loss = F.huber_loss(
                        predicted_ratio,
                        predicted_ratio.new_tensor(float(record.get("ratio_target", 0.0))),
                    )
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
                    bank_gene_pert_mask=bank_gene_pert_mask,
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
                bank_gene_pert_mask=bank_gene_pert_mask,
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
            if signed_negative_entropy_coeff > 0:
                negative_entropy_term = model_out.get("retrieval_debug", {}).get(
                    "negative_weight_entropy_tensor", pred.sum() * 0.0
                )
                if not torch.is_tensor(negative_entropy_term):
                    negative_entropy_term = pred.sum() * 0.0
                # Anti-collapse safety net: minimizing loss maximizes entropy,
                # penalizing the observed rank-1 negative-branch collapse.
                loss = loss + (signed_negative_entropy_coeff * -negative_entropy_term)
            if od_rsr_final_loss_coeff > 0:
                loss = loss + (od_rsr_final_loss_coeff * od_rsr_loss_value)
            loss = loss + (float(signed_oracle_distribution_coeff) * signed_distribution_loss)
            loss = loss + (float(signed_oracle_ratio_coeff) * signed_ratio_loss)

            loss.backward()
            optimizer.step()
            total_train_loss += float(loss.item())
            total_train_all_reconstruction += float(all_reconstruction_term.item())
            total_train_de_reconstruction += float(de_reconstruction_term.item())
            total_train_de_delta_pearson += float(de_delta_pearson_term.item())
            total_train_signed_overlap += float(signed_overlap_term.detach().item())
            total_train_od_rsr_loss += float(od_rsr_loss_value.item())
            total_train_signed_distribution += float(signed_distribution_loss.detach().item())
            total_train_signed_ratio += float(signed_ratio_loss.detach().item())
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
                    bank_gene_pert_mask=bank_gene_pert_mask,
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
                            bank_gene_pert_mask=bank_gene_pert_mask,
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
                        bank_gene_pert_mask=bank_gene_pert_mask,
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
        history.setdefault("train_signed_oracle_distribution", []).append(
            total_train_signed_distribution / train_denom
        )
        history.setdefault("train_signed_oracle_ratio", []).append(
            total_train_signed_ratio / train_denom
        )
        history.setdefault("train_signed_oracle_top10_sign_accuracy", []).append(
            signed_sign_correct / max(signed_sign_total, 1)
        )
        if len(signed_ratio_predictions) >= 2 and np.std(signed_ratio_predictions) > 1e-12 and np.std(signed_ratio_targets) > 1e-12:
            ratio_corr = float(np.corrcoef(signed_ratio_predictions, signed_ratio_targets)[0, 1])
        else:
            ratio_corr = 0.0
        history.setdefault("train_signed_oracle_ratio_correlation", []).append(ratio_corr)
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
    bank_gene_pert_mask: Optional[torch.Tensor] = None,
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
    bank_gene_pert_mask = bank_gene_pert_mask.to(device) if bank_gene_pert_mask is not None else None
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
            bank_gene_pert_mask=bank_gene_pert_mask,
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


def compute_deg_inference_metrics(
    *,
    predictions: dict[int, list[torch.Tensor]],
    adata: sc.AnnData,
    idx2pert: dict[int, str],
    top_k: int = 20,
) -> dict[str, float]:
    """Compute Welch-based DEG set-overlap and top-K PCC metrics at test time.

    Reuses the same "computed" DEG protocol (Welch t-statistic ranking of
    predicted- and observed-perturbed cells against the same control cells)
    as the standalone ``benchmark_runs/infer_entmax_deg_metrics.py``
    evaluator, so ``test/deg_overlap``, ``test/deg_precision``,
    ``test/deg_recall``, ``test/deg_f1``, ``test/deg_jaccard``, and the
    top-100/200 PCC/delta-PCC fields are produced automatically as part of
    ordinary test-time metric serialization instead of requiring a separate
    manual evaluator pass. Only already-collected test predictions and
    observed test/control cells are used.
    """
    from benchmark_runs.entmax_deg_metrics import (
        aggregate_rows,
        set_metrics,
        top_k_pcc_metrics,
        top_welch_genes_from_stats,
    )

    condition_values = adata.obs["condition"].astype(str).to_numpy()
    control_mask = condition_values == "ctrl"
    if not bool(control_mask.any()):
        return {}

    def _dense(matrix: Any) -> np.ndarray:
        return matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)

    control_matrix = _dense(adata[control_mask].X).astype(np.float64)
    n_control, n_genes = control_matrix.shape
    control_mean = control_matrix.mean(axis=0)
    control_var = control_matrix.var(axis=0, ddof=1) if n_control > 1 else np.zeros(n_genes)

    rows: list[dict[str, Any]] = []
    for pertnum, pred_samples in predictions.items():
        pert = idx2pert.get(pertnum)
        if pert is None or not pred_samples:
            continue
        condition = f"{pert}+ctrl"
        observed_mask = condition_values == condition
        if not bool(observed_mask.any()):
            continue
        observed_matrix = _dense(adata[observed_mask].X).astype(np.float64)
        observed_mean = observed_matrix.mean(axis=0)
        observed_var = (
            observed_matrix.var(axis=0, ddof=1) if observed_matrix.shape[0] > 1 else np.zeros(n_genes)
        )

        pred_stack = pred_samples if torch.is_tensor(pred_samples) else torch.stack(list(pred_samples))
        pred_matrix = pred_stack.detach().cpu().numpy().astype(np.float64)
        predicted_mean = pred_matrix.mean(axis=0)
        predicted_var = pred_matrix.var(axis=0, ddof=1) if pred_matrix.shape[0] > 1 else np.zeros(n_genes)

        max_rank = max(int(top_k), 200)
        observed_ranked = top_welch_genes_from_stats(
            n_perturbed=int(observed_matrix.shape[0]),
            perturbed_mean=observed_mean,
            perturbed_var=observed_var,
            n_control=n_control,
            control_mean=control_mean,
            control_var=control_var,
            top_k=max_rank,
        )
        predicted_ranked = top_welch_genes_from_stats(
            n_perturbed=int(pred_matrix.shape[0]),
            perturbed_mean=predicted_mean,
            perturbed_var=predicted_var,
            n_control=n_control,
            control_mean=control_mean,
            control_var=control_var,
            top_k=max_rank,
        )
        row = set_metrics(observed_ranked[: int(top_k)], predicted_ranked[: int(top_k)], n_genes)
        pcc_100 = top_k_pcc_metrics(predicted_mean, observed_mean, control_mean, observed_ranked[:100])
        pcc_200 = top_k_pcc_metrics(predicted_mean, observed_mean, control_mean, observed_ranked[:200])
        row.update(
            {
                "test/deg100_delta_pcc": pcc_100["delta_pcc"],
                "test/deg_100_pcc": pcc_100["pcc"],
                "test/deg200delta_pcc": pcc_200["delta_pcc"],
                "test/deg_200delta_pcc": pcc_200["delta_pcc"],
                "test/deg_200_pcc": pcc_200["pcc"],
            }
        )
        rows.append(row)
    return aggregate_rows(rows)
