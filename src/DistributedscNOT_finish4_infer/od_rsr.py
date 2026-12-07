"""Oracle-Distilled Response Set Retrieval.

This module contains the response-aware selector used by the opt-in
``retrieval_composed_od_rsr`` model.  The biological embeddings and measured
response bank remain owned by :mod:`finnish_model`; this module only adds the
candidate-set selector and the offline leave-one-response-out oracle.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


def response_set_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    *,
    huber_weight: float = 1.0,
    correlation_weight: float = 1.0,
    magnitude_weight: float = 0.1,
) -> torch.Tensor:
    """Response loss used by the oracle and selector.

    The response vectors are gene-wise pseudobulk deltas.  Correlation is
    centered, while the magnitude term prevents a high-correlation near-zero
    response from being treated as a good retrieval.
    """
    prediction = prediction.reshape(-1)
    target = target.reshape(-1)
    loss = float(huber_weight) * F.smooth_l1_loss(prediction, target)
    prediction_centered = prediction - prediction.mean()
    target_centered = target - target.mean()
    denominator = prediction_centered.norm() * target_centered.norm()
    correlation = (prediction_centered * target_centered).sum() / denominator.clamp_min(1e-8)
    correlation = torch.where(torch.isfinite(correlation), correlation, prediction.new_tensor(0.0))
    loss = loss + float(correlation_weight) * (1.0 - correlation)
    loss = loss + float(magnitude_weight) * torch.abs(prediction.norm() - target.norm())
    return loss


def _project_nonnegative_l1(weights: torch.Tensor) -> torch.Tensor:
    weights = weights.clamp_min(0.0)
    total = weights.sum()
    return torch.where(total > 1.0, weights / total.clamp_min(1e-8), weights)


def _project_nonnegative_l1_batch(weights: torch.Tensor) -> torch.Tensor:
    weights = weights.clamp_min(0.0)
    total = weights.sum(dim=1, keepdim=True)
    return torch.where(total > 1.0, weights / total.clamp_min(1e-8), weights)


def oracle_fit_weights(
    response_matrix: torch.Tensor,
    target: torch.Tensor,
    *,
    huber_weight: float,
    correlation_weight: float,
    magnitude_weight: float,
    iterations: int = 20,
) -> torch.Tensor:
    """Approximately solve the nonnegative response-mixture oracle.

    ``response_matrix`` is ``[n_items, n_genes]``.  Projected gradient is used
    because the response loss includes correlation and magnitude terms in
    addition to Huber reconstruction.  The projection enforces the required
    nonnegative L1-at-most-one constraint, including the implicit null mass.
    """
    n_items = int(response_matrix.shape[0])
    if n_items == 0:
        return torch.empty(0, device=target.device, dtype=target.dtype)
    weights = torch.full(
        (n_items,),
        1.0 / n_items,
        device=target.device,
        dtype=target.dtype,
    )
    scale = response_matrix.square().mean().clamp_min(1e-6)
    step_size = float((0.5 / scale).clamp(max=10.0).item())
    for _ in range(max(int(iterations), 1)):
        with torch.enable_grad():
            variable = weights.detach().requires_grad_(True)
            prediction = torch.matmul(variable.unsqueeze(0), response_matrix).squeeze(0)
            loss = response_set_loss(
                prediction,
                target,
                huber_weight=huber_weight,
                correlation_weight=correlation_weight,
                magnitude_weight=magnitude_weight,
            )
            gradient = torch.autograd.grad(loss, variable)[0]
        weights = _project_nonnegative_l1(variable - step_size * gradient)
    return weights.detach()


def _oracle_fit_weights_batch(
    response_matrices: torch.Tensor,
    target: torch.Tensor,
    *,
    huber_weight: float,
    correlation_weight: float,
    magnitude_weight: float,
    iterations: int,
) -> torch.Tensor:
    """Fit all same-cardinality proposal sets in one projected solve.

    ``response_matrices`` is ``[n_proposals, n_items, n_genes]``.  The
    proposal dimension is independent, so batching it avoids launching a
    separate autograd solve for every candidate in every greedy step.
    """
    n_proposals, n_items, _ = response_matrices.shape
    if n_proposals == 0 or n_items == 0:
        return response_matrices.new_empty((n_proposals, n_items))
    weights = torch.full(
        (n_proposals, n_items),
        1.0 / n_items,
        device=response_matrices.device,
        dtype=response_matrices.dtype,
    )
    scale = response_matrices.square().mean(dim=(1, 2)).clamp_min(1e-6)
    step_size = (0.5 / scale).clamp(max=10.0).unsqueeze(1)
    for _ in range(max(int(iterations), 1)):
        with torch.enable_grad():
            variable = weights.detach().requires_grad_(True)
            prediction = torch.einsum("nk,nkg->ng", variable, response_matrices)
            loss = _response_set_loss_batch(
                prediction,
                target,
                huber_weight=huber_weight,
                correlation_weight=correlation_weight,
                magnitude_weight=magnitude_weight,
            )
            gradient = torch.autograd.grad(loss.sum(), variable)[0]
        weights = _project_nonnegative_l1_batch(variable - step_size * gradient)
    return weights.detach()


def _response_set_loss_batch(
    prediction: torch.Tensor,
    target: torch.Tensor,
    *,
    huber_weight: float,
    correlation_weight: float,
    magnitude_weight: float,
) -> torch.Tensor:
    """Per-proposal equivalent of :func:`response_set_loss`."""
    target = target.reshape(1, -1)
    loss = float(huber_weight) * F.smooth_l1_loss(
        prediction,
        target.expand_as(prediction),
        reduction="none",
    ).mean(dim=1)
    prediction_centered = prediction - prediction.mean(dim=1, keepdim=True)
    target_centered = target - target.mean(dim=1, keepdim=True)
    denominator = prediction_centered.norm(dim=1) * target_centered.norm()
    correlation = (prediction_centered * target_centered).sum(dim=1) / denominator.clamp_min(1e-8)
    correlation = torch.where(torch.isfinite(correlation), correlation, prediction.new_zeros(correlation.shape))
    loss = loss + float(correlation_weight) * (1.0 - correlation)
    loss = loss + float(magnitude_weight) * torch.abs(
        prediction.norm(dim=1) - target.norm()
    )
    return loss


def _oracle_objective(
    response_matrix: torch.Tensor,
    target: torch.Tensor,
    *,
    lambda_k: float,
    huber_weight: float,
    correlation_weight: float,
    magnitude_weight: float,
    iterations: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    weights = oracle_fit_weights(
        response_matrix,
        target,
        huber_weight=huber_weight,
        correlation_weight=correlation_weight,
        magnitude_weight=magnitude_weight,
        iterations=iterations,
    )
    if weights.numel():
        prediction = torch.matmul(weights.unsqueeze(0), response_matrix).squeeze(0)
    else:
        prediction = torch.zeros_like(target)
    objective = response_set_loss(
        prediction,
        target,
        huber_weight=huber_weight,
        correlation_weight=correlation_weight,
        magnitude_weight=magnitude_weight,
    ) + float(lambda_k) * response_matrix.new_tensor(float(response_matrix.shape[0]))
    return objective, weights


@torch.no_grad()
def build_od_rsr_oracle_cache(
    model: nn.Module,
    *,
    gene_embs: list[torch.Tensor],
    bank_gene_pert_idx: torch.Tensor,
    bank_gene_pert_mask: torch.Tensor | None = None,
    bank_deltas: torch.Tensor,
    bank_condition_names: Sequence[str],
    bank_primary_pert_names: Sequence[str] | None,
    control_x: torch.Tensor,
    build_valid_mask,
    candidate_topk_per_source: int = 16,
    candidate_pool_size: int = 64,
    max_selected: int = 8,
    lambda_k: float = 0.01,
    huber_weight: float = 1.0,
    correlation_weight: float = 1.0,
    magnitude_weight: float = 0.1,
    fit_iterations: int = 20,
) -> dict[str, Any]:
    """Build leave-one-bank-item-out greedy oracle targets.

    Every query is a training-bank condition.  Its own response and all
    duplicate-primary-perturbation responses are excluded before candidate
    generation.  The target response is only used inside this offline oracle.
    """
    records: dict[str, dict[str, Any]] = {}
    model.eval()
    for query_bank_index, condition in enumerate(bank_condition_names):
        query_values = bank_gene_pert_idx[query_bank_index]
        if bank_gene_pert_idx.ndim == 1:
            query_gene_index = query_values.reshape(1)
        else:
            query_mask = (
                bank_gene_pert_mask[query_bank_index].bool()
                if bank_gene_pert_mask is not None
                else query_values.ge(0)
            )
            query_gene_index = query_values[query_mask]
        valid_mask = build_valid_mask(
            current_condition_name=str(condition),
            bank_condition_names=list(bank_condition_names),
            bank_primary_pert_names=list(bank_primary_pert_names) if bank_primary_pert_names is not None else None,
            device=bank_deltas.device,
        )
        candidate_indices = model.od_rsr_candidate_pool(
            x=control_x,
            gene_embs=gene_embs,
            query_gene_pert_idx=query_gene_index,
            bank_gene_pert_idx=bank_gene_pert_idx,
            bank_gene_pert_mask=bank_gene_pert_mask,
            bank_valid_mask=valid_mask,
            candidate_topk_per_source=candidate_topk_per_source,
            candidate_pool_size=candidate_pool_size,
        )
        candidate_indices = candidate_indices.detach().cpu().tolist()
        target = bank_deltas[query_bank_index]
        selected: list[int] = []
        gain_rows: list[list[float]] = []
        current_objective = response_set_loss(
            torch.zeros_like(target),
            target,
            huber_weight=huber_weight,
            correlation_weight=correlation_weight,
            magnitude_weight=magnitude_weight,
        )
        for _ in range(max(int(max_selected), 1)):
            remaining = [idx for idx in candidate_indices if idx not in selected]
            proposal_indices = [selected + [candidate] for candidate in remaining]
            proposal_tensor = torch.tensor(proposal_indices, device=bank_deltas.device)
            proposal_matrices = bank_deltas[proposal_tensor]
            proposal_weights = _oracle_fit_weights_batch(
                proposal_matrices,
                target,
                huber_weight=huber_weight,
                correlation_weight=correlation_weight,
                magnitude_weight=magnitude_weight,
                iterations=fit_iterations,
            )
            proposal_predictions = torch.einsum(
                "nk,nkg->ng", proposal_weights, proposal_matrices
            )
            proposal_objectives = _response_set_loss_batch(
                proposal_predictions,
                target,
                huber_weight=huber_weight,
                correlation_weight=correlation_weight,
                magnitude_weight=magnitude_weight,
            ) + float(lambda_k) * target.new_tensor(float(len(selected) + 1))
            proposal_gains = current_objective - proposal_objectives
            gains = [float("-inf")] * len(candidate_indices)
            remaining_positions = []
            for proposal_position, candidate in enumerate(remaining):
                candidate_position = candidate_indices.index(candidate)
                gains[candidate_position] = float(proposal_gains[proposal_position].item())
                remaining_positions.append((candidate_position, proposal_position))
            gain_rows.append(gains + [0.0])
            if not remaining:
                break
            best_local = max(range(len(candidate_indices)), key=lambda i: gains[i])
            best_gain = gains[best_local]
            if not torch.isfinite(torch.tensor(best_gain)) or best_gain <= 0.0:
                break
            selected.append(candidate_indices[best_local])
            proposal_position = dict(remaining_positions)[best_local]
            current_objective = proposal_objectives[proposal_position].detach()

        if selected:
            selected_matrix = bank_deltas[torch.tensor(selected, device=bank_deltas.device)]
            _, selected_weights = _oracle_objective(
                selected_matrix,
                target,
                lambda_k=lambda_k,
                huber_weight=huber_weight,
                correlation_weight=correlation_weight,
                magnitude_weight=magnitude_weight,
                iterations=fit_iterations,
            )
            oracle_weights = selected_weights.cpu().tolist()
        else:
            oracle_weights = []
        oracle_labels = []
        for gain_row in gain_rows:
            oracle_labels.append([
                "positive" if gain > 0 else "redundant" if gain == 0 else "harmful"
                for gain in gain_row[:-1]
            ] + ["stop"])
        records[str(condition)] = {
            "query_bank_index": int(query_bank_index),
            "candidate_bank_indices": candidate_indices,
            "oracle_sequence": selected,
            "oracle_actions": selected + ["STOP"],
            "gain_rows": gain_rows,
            "oracle_labels": oracle_labels,
            "oracle_weights": oracle_weights,
            "target_sum_weight": float(sum(oracle_weights)),
        }
    return {
        "schema_version": 1,
        "records": records,
        "settings": {
            "candidate_topk_per_source": int(candidate_topk_per_source),
            "candidate_pool_size": int(candidate_pool_size),
            "max_selected": int(max_selected),
            "lambda_k": float(lambda_k),
            "huber_weight": float(huber_weight),
            "correlation_weight": float(correlation_weight),
            "magnitude_weight": float(magnitude_weight),
            "fit_iterations": int(fit_iterations),
        },
    }


class ODRSRSelectorMixin:
    """Response-aware candidate selection methods mixed into a predictor."""

    def _init_od_rsr(
        self,
        *,
        n_genes: int,
        source_latent_dim: int,
        latent_dim: int,
        hidden_dim: int,
        key_dim: int,
        response_dim: int,
        candidate_topk_per_source: int,
        candidate_pool_size: int,
        max_selected: int,
    ) -> None:
        selector_hidden_dim = 128
        self.od_rsr_key_dim = int(key_dim)
        self.od_rsr_response_dim = int(response_dim)
        self.od_rsr_candidate_topk_per_source = int(candidate_topk_per_source)
        self.od_rsr_candidate_pool_size = int(candidate_pool_size)
        self.od_rsr_max_selected = int(max_selected)
        self.od_rsr_key_encoder = nn.Sequential(
            nn.Linear(source_latent_dim * self.num_sources, selector_hidden_dim),
            nn.GELU(),
            nn.Linear(selector_hidden_dim, key_dim),
        )
        self.od_rsr_response_encoder = nn.Sequential(
            nn.LayerNorm(n_genes),
            nn.Linear(n_genes, 256),
            nn.GELU(),
            nn.Linear(256, response_dim),
        )
        self.od_rsr_query_encoder = nn.Sequential(
            nn.Linear((source_latent_dim * self.num_sources) + latent_dim, selector_hidden_dim),
            nn.GELU(),
            nn.Linear(selector_hidden_dim, key_dim),
        )
        self.od_rsr_item_encoder = nn.Sequential(
            nn.Linear(key_dim + response_dim, selector_hidden_dim),
            nn.GELU(),
            nn.Linear(selector_hidden_dim, key_dim),
        )
        self.od_rsr_empty_set = nn.Parameter(torch.zeros(key_dim))
        self.od_rsr_response_state = nn.Linear(key_dim, response_dim)
        utility_input_dim = key_dim + key_dim + response_dim + key_dim + key_dim + response_dim + key_dim + 1
        self.od_rsr_utility = nn.Sequential(
            nn.Linear(utility_input_dim, selector_hidden_dim),
            nn.GELU(),
            nn.Linear(selector_hidden_dim, 1),
        )
        self.od_rsr_stop = nn.Sequential(
            nn.Linear(key_dim + key_dim + 1, selector_hidden_dim),
            nn.GELU(),
            nn.Linear(selector_hidden_dim, 1),
        )
        self.od_rsr_coefficient = nn.Sequential(
            nn.Linear(key_dim + key_dim + key_dim + 1, selector_hidden_dim),
            nn.GELU(),
            nn.Linear(selector_hidden_dim, 1),
        )

    def od_rsr_parameters(self):
        names = (
            "od_rsr_key_encoder",
            "od_rsr_response_encoder",
            "od_rsr_query_encoder",
            "od_rsr_item_encoder",
            "od_rsr_response_state",
            "od_rsr_utility",
            "od_rsr_stop",
            "od_rsr_coefficient",
        )
        parameters = []
        for name in names:
            parameters.extend(getattr(self, name).parameters())
        parameters.append(self.od_rsr_empty_set)
        return parameters

    def _od_rsr_source_latents(self, gene_embs, gene_pert_idx):
        return [
            adapter(embedding[gene_pert_idx]).mean(dim=0, keepdim=True)
            for adapter, embedding in zip(self.source_adapters, gene_embs)
        ]

    @staticmethod
    def _od_rsr_bank_source_latents(adapter, embedding, bank_idx, bank_mask=None):
        """Encode one or more padded bank rows by their valid genes."""
        if bank_idx.ndim == 1:
            return adapter(embedding[bank_idx])
        safe_idx = bank_idx.clamp_min(0)
        encoded = adapter(embedding[safe_idx])
        mask = bank_idx.ge(0) if bank_mask is None else bank_mask.to(
            device=encoded.device, dtype=torch.bool
        )
        if mask.shape != bank_idx.shape:
            raise ValueError("bank_gene_pert_mask must match bank_gene_pert_idx")
        weights = mask.to(encoded.dtype).unsqueeze(-1)
        return (encoded * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)

    def od_rsr_candidate_pool(
        self,
        *,
        x: torch.Tensor,
        gene_embs: list[torch.Tensor],
        query_gene_pert_idx: torch.Tensor,
        bank_gene_pert_idx: torch.Tensor,
        bank_gene_pert_mask: torch.Tensor | None = None,
        bank_valid_mask: torch.Tensor | None,
        candidate_topk_per_source: int | None = None,
        candidate_pool_size: int | None = None,
    ) -> torch.Tensor:
        if bank_gene_pert_idx.numel() == 0:
            return bank_gene_pert_idx.new_empty(0)
        query_latents = self._od_rsr_source_latents(gene_embs, query_gene_pert_idx)
        cell_summary = self.cell_encoder(x).mean(dim=0, keepdim=True)
        source_scores = [
            score_net(torch.cat([latent, cell_summary], dim=-1)).squeeze()
            for latent, score_net in zip(query_latents, self.source_scores)
        ]
        source_weights = torch.softmax(torch.stack(source_scores), dim=0)
        candidates: set[int] = set()
        topk = int(candidate_topk_per_source or self.od_rsr_candidate_topk_per_source)
        for source_idx, (adapter, embedding, query_latent) in enumerate(
            zip(self.source_adapters, gene_embs, query_latents)
        ):
            bank_latent = self._od_rsr_bank_source_latents(
                adapter, embedding, bank_gene_pert_idx, bank_gene_pert_mask
            )
            similarity = F.cosine_similarity(bank_latent, query_latent, dim=-1)
            if bank_valid_mask is not None:
                similarity = similarity.masked_fill(~bank_valid_mask, float("-inf"))
            valid_count = int(torch.isfinite(similarity).sum().item())
            if valid_count:
                for index in torch.topk(similarity, k=min(topk, valid_count)).indices.tolist():
                    candidates.add(int(index))
        if not candidates:
            return bank_gene_pert_idx.new_empty(0)
        candidate_list = torch.tensor(sorted(candidates), dtype=torch.long, device=bank_gene_pert_idx.device)
        all_similarities = []
        for adapter, embedding, query_latent in zip(self.source_adapters, gene_embs, query_latents):
            all_similarities.append(
                F.cosine_similarity(
                    self._od_rsr_bank_source_latents(
                        adapter,
                        embedding,
                        bank_gene_pert_idx[candidate_list],
                        bank_gene_pert_mask[candidate_list]
                        if bank_gene_pert_mask is not None
                        else None,
                    ),
                    query_latent,
                    dim=-1,
                )
            )
        combined = torch.stack(all_similarities, dim=0)
        score = (source_weights.unsqueeze(-1) * combined).sum(dim=0)
        limit = int(candidate_pool_size or self.od_rsr_candidate_pool_size)
        order = torch.argsort(score, descending=True, stable=True)[:limit]
        return candidate_list[order]

    def _od_rsr_representations(
        self, x, gene_embs, query_idx, bank_idx, bank_deltas, bank_mask=None
    ):
        source_latents = self._od_rsr_source_latents(gene_embs, query_idx)
        query_source = torch.cat(source_latents, dim=-1)
        query = self.od_rsr_query_encoder(torch.cat([query_source, self.cell_encoder(x).mean(dim=0, keepdim=True)], dim=-1))
        bank_source_latents = [
            self._od_rsr_bank_source_latents(adapter, embedding, bank_idx, bank_mask)
            for adapter, embedding in zip(self.source_adapters, gene_embs)
        ]
        bank_keys = self.od_rsr_key_encoder(torch.cat(bank_source_latents, dim=-1))
        bank_responses = self.od_rsr_response_encoder(bank_deltas)
        bank_items = self.od_rsr_item_encoder(torch.cat([bank_keys, bank_responses], dim=-1))
        return query, bank_keys, bank_responses, bank_items

    def _od_rsr_state(self, item_representations, selected):
        if not selected:
            return self.od_rsr_empty_set.unsqueeze(0)
        return item_representations[selected].mean(dim=0, keepdim=True)

    def _od_rsr_utility_logits(self, query, keys, responses, items, state, step):
        state_response = self.od_rsr_response_state(state)
        q = query.expand(items.shape[0], -1)
        m = state.expand(items.shape[0], -1)
        features = torch.cat(
            [q, keys, responses, m, keys * q, responses * state_response.expand_as(responses), torch.abs(items - m),
             torch.full((items.shape[0], 1), float(step) / max(self.od_rsr_max_selected, 1), device=items.device, dtype=items.dtype)],
            dim=-1,
        )
        return self.od_rsr_utility(features).squeeze(-1)

    def _od_rsr_stop_logit(self, query, state, step):
        fraction = state.new_tensor([[float(step) / max(self.od_rsr_max_selected, 1)]])
        return self.od_rsr_stop(torch.cat([query, state, fraction], dim=-1)).squeeze()

    def _od_rsr_select(self, query, keys, responses, items):
        selected: list[int] = []
        debug_steps = []
        for step in range(self.od_rsr_max_selected):
            remaining = [index for index in range(items.shape[0]) if index not in selected]
            if not remaining:
                break
            state = self._od_rsr_state(items, selected)
            remaining_tensor = torch.tensor(remaining, dtype=torch.long, device=items.device)
            logits = self._od_rsr_utility_logits(
                query,
                keys[remaining_tensor],
                responses[remaining_tensor],
                items[remaining_tensor],
                state,
                step,
            )
            stop_logit = self._od_rsr_stop_logit(query, state, step)
            choice = int(torch.argmax(torch.cat([logits, stop_logit.reshape(1)])).item())
            debug_steps.append({"candidate_indices": remaining, "utility": logits.detach(), "stop": float(stop_logit.detach().item())})
            if choice == len(remaining):
                break
            selected.append(remaining[choice])
        return selected, debug_steps

    def _od_rsr_mixture(self, query, responses, items, selected, raw_responses):
        if not selected:
            return raw_responses.new_zeros((1, raw_responses.shape[-1])), raw_responses.new_zeros(1)
        selected_tensor = torch.tensor(selected, dtype=torch.long, device=responses.device)
        state = self._od_rsr_state(items, selected)
        selected_items = items[selected_tensor]
        q = query.expand(len(selected), -1)
        m = state.expand(len(selected), -1)
        step = responses.new_full((len(selected), 1), 1.0)
        coeff_features = torch.cat([q, selected_items, m, step], dim=-1)
        coefficients = self.od_rsr_coefficient(coeff_features).squeeze(-1)
        null_logit = self.od_rsr_coefficient(torch.cat([query, self.od_rsr_empty_set.unsqueeze(0), state, step[:1]], dim=-1)).squeeze()
        weights = torch.softmax(torch.cat([null_logit.reshape(1), coefficients]), dim=0)
        retrieved = torch.matmul(weights[1:].unsqueeze(0), raw_responses[selected_tensor])
        return retrieved, weights

    def od_rsr_teacher_forced_loss(
        self,
        *,
        x,
        gene_embs,
        query_idx,
        bank_gene_pert_idx,
        bank_gene_pert_mask=None,
        bank_deltas,
        record: Mapping[str, Any],
        target_delta: torch.Tensor,
        temperature: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        candidate_bank_indices = torch.tensor(record["candidate_bank_indices"], dtype=torch.long, device=bank_deltas.device)
        if candidate_bank_indices.numel() == 0:
            zero = target_delta.sum() * 0.0
            return {"total": zero, "rank": zero, "weight": zero, "response": zero}
        query, keys, responses, items = self._od_rsr_representations(
            x,
            gene_embs,
            query_idx,
            bank_gene_pert_idx[candidate_bank_indices],
            bank_deltas[candidate_bank_indices],
            bank_gene_pert_mask[candidate_bank_indices]
            if bank_gene_pert_mask is not None
            else None,
        )
        candidate_to_local = {int(bank): local for local, bank in enumerate(record["candidate_bank_indices"])}
        selected: list[int] = []
        rank_loss = target_delta.new_tensor(0.0)
        gain_rows = record["gain_rows"]
        oracle_sequence = record["oracle_sequence"]
        for step, gain_row in enumerate(gain_rows):
            remaining = [index for index in range(items.shape[0]) if index not in selected]
            if not remaining:
                break
            state = self._od_rsr_state(items, selected)
            remaining_tensor = torch.tensor(remaining, dtype=torch.long, device=items.device)
            student_logits = self._od_rsr_utility_logits(
                query, keys[remaining_tensor], responses[remaining_tensor], items[remaining_tensor], state, step
            )
            student_logits = torch.cat([student_logits, self._od_rsr_stop_logit(query, state, step).reshape(1)])
            targets = []
            for local_index in remaining:
                bank_index = int(record["candidate_bank_indices"][local_index])
                targets.append(float(gain_row[local_index]))
            targets.append(float(gain_row[-1]))
            target_logits = torch.tensor(targets, dtype=student_logits.dtype, device=student_logits.device)
            rank_loss = rank_loss + F.kl_div(
                F.log_softmax(student_logits / max(float(temperature), 1e-4), dim=0),
                F.softmax(target_logits / max(float(temperature), 1e-4), dim=0),
                reduction="batchmean",
            )
            if step < len(oracle_sequence):
                next_bank = int(oracle_sequence[step])
                if next_bank in candidate_to_local:
                    selected.append(candidate_to_local[next_bank])
                else:
                    break
        if selected:
            selected_tensor = torch.tensor(selected, dtype=torch.long, device=items.device)
            state = self._od_rsr_state(items, selected)
            q = query.expand(len(selected), -1)
            m = state.expand(len(selected), -1)
            step = target_delta.new_full((len(selected), 1), 1.0)
            logits = self.od_rsr_coefficient(torch.cat([q, items[selected_tensor], m, step], dim=-1)).squeeze(-1)
            null_logit = self.od_rsr_coefficient(torch.cat([query, self.od_rsr_empty_set.unsqueeze(0), state, step[:1]], dim=-1)).squeeze()
            coefficient_weights = torch.softmax(torch.cat([null_logit.reshape(1), logits]), dim=0)
            oracle_weights = torch.tensor([1.0 - float(record["target_sum_weight"])] + list(record["oracle_weights"]), dtype=coefficient_weights.dtype, device=coefficient_weights.device)
            weight_loss = F.mse_loss(coefficient_weights, oracle_weights)
            response = torch.matmul(coefficient_weights[1:].unsqueeze(0), bank_deltas[torch.tensor([candidate_bank_indices[s] for s in selected], device=bank_deltas.device)])
            response_loss_value = response_set_loss(response.squeeze(0), target_delta)
        else:
            weight_loss = target_delta.sum() * 0.0
            response_loss_value = response_set_loss(torch.zeros_like(target_delta), target_delta)
        return {"total": rank_loss + weight_loss + response_loss_value, "rank": rank_loss, "weight": weight_loss, "response": response_loss_value}


from models import RetrievalComposedDeltaModel


class RetrievalComposedODRSRModel(ODRSRSelectorMixin, RetrievalComposedDeltaModel):
    """Composed-delta predictor with Oracle-Distilled Response Set Retrieval."""

    def __init__(
        self,
        *,
        n_genes: int,
        pert_input_dims: list[int],
        hidden_dim: int,
        latent_dim: int,
        noise_dim: int,
        low_rank: int,
        lora_rank: int,
        dropout: float,
        retrieval_temperature: float = 0.2,
        retrieval_alpha: float = 1.5,
        learn_retrieval_alpha: bool = False,
        retrieval_alpha_min: float = 1.1,
        retrieval_alpha_max: float = 2.0,
        entmax_bisection_iterations: int = 50,
        candidate_topk_per_source: int = 16,
        candidate_pool_size: int = 64,
        max_selected: int = 8,
        key_dim: int = 128,
        response_dim: int = 64,
    ) -> None:
        super().__init__(
            n_genes=n_genes,
            pert_input_dims=pert_input_dims,
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
            pert_latent_dim=64,
            noise_dim=noise_dim,
            low_rank=low_rank,
            lora_rank=lora_rank,
            dropout=dropout,
            retrieval_topk=0,
            retrieval_temperature=retrieval_temperature,
            retrieval_mode="entmax",
            retrieval_alpha=retrieval_alpha,
            learn_retrieval_alpha=learn_retrieval_alpha,
            retrieval_alpha_min=retrieval_alpha_min,
            retrieval_alpha_max=retrieval_alpha_max,
            entmax_bisection_iterations=entmax_bisection_iterations,
        )
        self._init_od_rsr(
            n_genes=n_genes,
            source_latent_dim=64,
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            key_dim=key_dim,
            response_dim=response_dim,
            candidate_topk_per_source=candidate_topk_per_source,
            candidate_pool_size=candidate_pool_size,
            max_selected=max_selected,
        )

    def forward(
        self,
        x: torch.Tensor,
        gene_embs: list[torch.Tensor],
        gene_pert_idx,
        *,
        bank_gene_pert_idx: torch.Tensor | None = None,
        bank_gene_pert_mask: torch.Tensor | None = None,
        bank_deltas: torch.Tensor | None = None,
        bank_valid_mask: torch.Tensor | None = None,
        return_aux: bool = False,
    ):
        ctrl_latent = self.control_encoder(x)
        cell_latent = self.cell_encoder(x)
        base_expr = self.control_decoder(ctrl_latent) + self.control_residual(ctrl_latent)
        if gene_pert_idx is None:
            return base_expr

        _, _, pooled_pert, _ = self._source_components(x, gene_embs, gene_pert_idx)
        pooled_pert_batch = pooled_pert.repeat(x.shape[0], 1)
        retrieved_prior = x.new_zeros((1, self.n_genes))
        selected: list[int] = []
        candidate_indices = x.new_empty(0, dtype=torch.long)
        selection_debug: list[dict[str, Any]] = []
        mixture_weights = x.new_zeros(1)
        if bank_gene_pert_idx is not None and bank_deltas is not None and bank_gene_pert_idx.numel():
            candidate_indices = self.od_rsr_candidate_pool(
                x=x,
                gene_embs=gene_embs,
                query_gene_pert_idx=gene_pert_idx,
                bank_gene_pert_idx=bank_gene_pert_idx,
                bank_gene_pert_mask=bank_gene_pert_mask,
                bank_valid_mask=bank_valid_mask,
            )
            if candidate_indices.numel():
                query, keys, encoded_responses, items = self._od_rsr_representations(
                    x,
                    gene_embs,
                    gene_pert_idx,
                    bank_gene_pert_idx[candidate_indices],
                    bank_deltas[candidate_indices],
                    bank_gene_pert_mask[candidate_indices]
                    if bank_gene_pert_mask is not None
                    else None,
                )
                selected, selection_debug = self._od_rsr_select(query, keys, encoded_responses, items)
                retrieved_prior, mixture_weights = self._od_rsr_mixture(
                    query,
                    encoded_responses,
                    items,
                    selected,
                    bank_deltas[candidate_indices],
                )

        retrieved_batch = retrieved_prior.repeat(x.shape[0], 1)
        retrieved_latent = self.retrieved_delta_encoder(retrieved_batch)
        refine_context = self.delta_refiner(
            torch.cat([cell_latent, ctrl_latent, pooled_pert_batch, retrieved_latent], dim=-1)
        )
        residual_coeff = self.delta_refiner_coeff(refine_context)
        residual_delta = residual_coeff @ self.delta_refiner_basis.T
        pred = (
            base_expr
            + (self.retrieved_delta_scale * retrieved_batch)
            + (self.residual_delta_scale * residual_delta)
        )
        if return_aux:
            return {
                "pred": pred,
                "retrieved_delta_prior": retrieved_prior,
                "residual_delta": residual_delta.mean(dim=0, keepdim=True),
                "source_weights": torch.empty(0, device=x.device),
                "retrieval_debug": {
                    "retrieval_mode": "od_rsr",
                    "candidate_bank_indices": [int(index) for index in candidate_indices.detach().cpu().tolist()],
                    "selected_candidate_positions": [int(index) for index in selected],
                    "selected_bank_indices": [
                        int(candidate_indices[index].item()) for index in selected
                    ],
                    "null_weight": float(mixture_weights[0].detach().item()) if mixture_weights.numel() else 1.0,
                    "selection_steps": selection_debug,
                },
            }
        return pred
