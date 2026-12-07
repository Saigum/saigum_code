import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/distributedscnot-test-matplotlib")
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/distributedscnot-test-numba")

import torch

from od_rsr import (
    RetrievalComposedODRSRModel,
    build_od_rsr_oracle_cache,
    oracle_fit_weights,
    response_set_loss,
)


def _make_model() -> RetrievalComposedODRSRModel:
    return RetrievalComposedODRSRModel(
        n_genes=6,
        pert_input_dims=[3, 4],
        hidden_dim=8,
        latent_dim=5,
        noise_dim=0,
        low_rank=2,
        lora_rank=2,
        dropout=0.0,
        retrieval_temperature=1.0,
        candidate_topk_per_source=2,
        candidate_pool_size=3,
        max_selected=2,
        key_dim=4,
        response_dim=3,
    )


def test_response_oracle_enforces_nonnegative_l1_at_most_one_and_empty_loss():
    responses = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    target = torch.tensor([0.75, 0.25, 0.0])
    weights = oracle_fit_weights(
        responses,
        target,
        huber_weight=1.0,
        correlation_weight=1.0,
        magnitude_weight=0.1,
        iterations=5,
    )

    assert torch.isfinite(weights).all()
    assert (weights >= 0).all()
    assert weights.sum().item() <= 1.0 + 1e-6
    assert torch.isfinite(response_set_loss(torch.zeros_like(target), target))


def test_od_rsr_forward_uses_capped_pool_and_raw_zero_response():
    torch.manual_seed(3)
    model = _make_model()
    gene_embs = [torch.randn(5, 3), torch.randn(5, 4)]
    bank_gene_pert_idx = torch.tensor([1, 2, 3, 4])
    bank_deltas = torch.randn(4, 6)
    output = model(
        torch.randn(1, 6),
        gene_embs,
        torch.tensor([0]),
        bank_gene_pert_idx=bank_gene_pert_idx,
        bank_deltas=bank_deltas,
        bank_valid_mask=torch.tensor([False, True, True, True]),
        return_aux=True,
    )

    assert output["pred"].shape == (1, 6)
    assert output["retrieved_delta_prior"].shape == (1, 6)
    candidates = output["retrieval_debug"]["candidate_bank_indices"]
    assert len(candidates) <= 3
    assert 0 not in candidates
    assert len(output["retrieval_debug"]["selected_bank_indices"]) <= 2


def test_od_rsr_oracle_cache_and_teacher_forcing_are_finite():
    torch.manual_seed(4)
    model = _make_model()
    gene_embs = [torch.randn(5, 3), torch.randn(5, 4)]
    bank_gene_pert_idx = torch.tensor([1, 2, 3, 4])
    bank_deltas = torch.randn(4, 6)
    control = torch.randn(1, 6)

    def valid_mask(**kwargs):
        return torch.ones(4, dtype=torch.bool, device=kwargs["device"])

    cache = build_od_rsr_oracle_cache(
        model,
        gene_embs=gene_embs,
        bank_gene_pert_idx=bank_gene_pert_idx,
        bank_deltas=bank_deltas,
        bank_condition_names=["a", "b", "c", "d"],
        bank_primary_pert_names=None,
        control_x=control,
        build_valid_mask=valid_mask,
        candidate_topk_per_source=2,
        candidate_pool_size=3,
        max_selected=2,
        fit_iterations=2,
    )
    assert cache["schema_version"] == 1
    assert len(cache["records"]) == 4

    record = cache["records"]["a"]
    losses = model.od_rsr_teacher_forced_loss(
        x=control,
        gene_embs=gene_embs,
        query_idx=torch.tensor([0]),
        bank_gene_pert_idx=bank_gene_pert_idx,
        bank_deltas=bank_deltas,
        record=record,
        target_delta=bank_deltas[0],
    )
    assert set(losses) == {"total", "rank", "weight", "response"}
    assert all(torch.isfinite(value) for value in losses.values())
    losses["total"].backward()
