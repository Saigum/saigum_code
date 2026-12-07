import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/distributedscnot-test-matplotlib")
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/distributedscnot-test-numba")

import numba
import pytest
import torch
from types import SimpleNamespace


_original_numba_njit = numba.njit


def _non_caching_njit(*args, **kwargs):
    kwargs["cache"] = False
    return _original_numba_njit(*args, **kwargs)


numba.njit = _non_caching_njit

from models import RetrievalComposedDeltaEntmaxModel, RetrievalOnlyDeltaModel, entmax_bisect
from finnish_model import (
    _build_bank_valid_mask,
    _centered_pearson_loss,
    _masked_smooth_l1_mean,
    _pretrain_retrieval_metric,
    build_ot_gene_pert_model,
    collect_ot_gene_pert_predictions,
)


def _make_model(*, learn_alpha: bool = False) -> RetrievalComposedDeltaEntmaxModel:
    return RetrievalComposedDeltaEntmaxModel(
        n_genes=3,
        pert_input_dims=[4],
        hidden_dim=8,
        latent_dim=5,
        pert_latent_dim=4,
        noise_dim=0,
        low_rank=2,
        lora_rank=2,
        dropout=0.0,
        retrieval_temperature=1.0,
        learn_retrieval_alpha=learn_alpha,
    )


def test_entmax_is_normalized_sparse_and_translation_invariant():
    logits = torch.tensor([2.0, 1.9, -3.0])
    probabilities = entmax_bisect(logits, alpha=1.5)
    translated = entmax_bisect(logits + 41.0, alpha=1.5)

    torch.testing.assert_close(probabilities.sum(), torch.tensor(1.0))
    torch.testing.assert_close(probabilities, translated)
    assert probabilities[2].item() == 0.0
    assert torch.count_nonzero(probabilities).item() == 2


def test_alpha_two_matches_known_sparsemax_solution():
    probabilities = entmax_bisect(torch.tensor([1.0, 0.5, -1.0]), alpha=2.0)
    torch.testing.assert_close(probabilities, torch.tensor([0.75, 0.25, 0.0]))


def test_deweighted_loss_averages_selected_genes_independently():
    prediction = torch.tensor([[0.0, 10.0, 20.0, 30.0]], requires_grad=True)
    target = torch.zeros_like(prediction)
    de_mask = torch.tensor([False, True, False, True])

    all_loss = _masked_smooth_l1_mean(prediction, target, torch.ones(4, dtype=torch.bool))
    de_loss = _masked_smooth_l1_mean(prediction, target, de_mask)

    torch.testing.assert_close(all_loss, torch.tensor((0.0 + 9.5 + 19.5 + 29.5) / 4))
    torch.testing.assert_close(de_loss, torch.tensor((9.5 + 29.5) / 2))

    de_loss.backward()
    assert prediction.grad is not None
    torch.testing.assert_close(prediction.grad, torch.tensor([[0.0, 0.5, 0.0, 0.5]]))


def test_deweighted_losses_handle_empty_masks_and_centered_delta_pearson():
    prediction = torch.tensor([[3.0, 4.0, 9.0]], requires_grad=True)
    target = torch.tensor([[1.0, 2.0, 7.0]])
    empty_mask = torch.zeros(3, dtype=torch.bool)

    empty_reconstruction = _masked_smooth_l1_mean(prediction, target, empty_mask)
    empty_pearson = _centered_pearson_loss(prediction, target, empty_mask)
    torch.testing.assert_close(empty_reconstruction, prediction.sum() * 0.0)
    torch.testing.assert_close(empty_pearson, prediction.sum() * 0.0)

    mask = torch.ones(3, dtype=torch.bool)
    pearson_loss = _centered_pearson_loss(prediction + 11.0, target + 11.0, mask)
    torch.testing.assert_close(pearson_loss, torch.tensor(0.0), atol=1e-5, rtol=1e-5)


def test_retrieval_only_entmax_factory_preserves_alpha_settings():
    artifacts = SimpleNamespace(
        modules={"model": object()},
        gene_embs_list=[torch.randn(5, 4)],
    )
    model = build_ot_gene_pert_model(
        artifacts,
        n_genes=3,
        ablation_model=None,
        model_type="retrieval_only_delta",
        hidden_dim=8,
        latent_dim=5,
        noise_dim=0,
        low_rank=2,
        lora_rank=2,
        dropout=0.0,
        retrieval_temperature=0.2,
        retrieval_mode="entmax",
        retrieval_alpha=1.7,
        entmax_bisection_iterations=17,
    )
    assert isinstance(model, RetrievalOnlyDeltaModel)
    assert model.retrieval_mode == "entmax"
    assert model.retrieval_alpha == pytest.approx(1.7)
    assert model.entmax_bisection_iterations == 17


def test_retrieval_exclusion_and_diagnostics_use_full_bank_weights():
    model = _make_model()
    similarity = torch.tensor([2.0, 1.9, -3.0], requires_grad=True)
    bank_deltas = torch.eye(3)
    valid_mask = torch.tensor([False, True, True])

    retrieved, selected_indices, debug = model._retrieve_from_similarity(
        similarity=similarity,
        bank_deltas=bank_deltas,
        bank_valid_mask=valid_mask,
    )

    full_weights = debug["full_bank_weights"]
    assert full_weights.shape == similarity.shape
    assert full_weights[0].item() == 0.0
    torch.testing.assert_close(full_weights.sum(), torch.tensor(1.0))
    assert selected_indices.tolist() == [1]
    assert debug["support_size"] == 1
    assert debug["attention_weights"] == [1.0]
    torch.testing.assert_close(retrieved, torch.tensor([[0.0, 1.0, 0.0]]))


def test_learned_alpha_receives_task_gradient():
    model = _make_model(learn_alpha=True)
    similarity = torch.tensor([1.0, 0.9, 0.1], requires_grad=True)
    bank_deltas = torch.eye(3)
    retrieved, _, _ = model._retrieve_from_similarity(
        similarity=similarity,
        bank_deltas=bank_deltas,
    )
    loss = (retrieved * torch.tensor([[1.0, 2.0, 4.0]])).sum()
    loss.backward()

    assert model.retrieval_alpha_unconstrained.grad is not None
    assert torch.isfinite(model.retrieval_alpha_unconstrained.grad)
    assert similarity.grad is not None
    assert torch.isfinite(similarity.grad).all()


def test_composed_entmax_forward_backpropagates_through_retrieval():
    torch.manual_seed(7)
    model = _make_model()
    control = torch.randn(4, 3)
    gene_embeddings = [torch.randn(5, 4)]
    query_index = torch.tensor([0])
    bank_indices = torch.tensor([0, 1, 2])
    bank_deltas = torch.randn(3, 3)

    output = model(
        control,
        gene_embeddings,
        query_index,
        bank_gene_pert_idx=bank_indices,
        bank_deltas=bank_deltas,
        bank_valid_mask=torch.tensor([False, True, True]),
        return_aux=True,
    )
    assert output["pred"].shape == control.shape
    assert output["retrieval_debug"]["full_bank_weights"][0].item() == 0.0

    output["pred"].square().mean().backward()
    adapter_gradients = [
        parameter.grad
        for parameter in model.source_adapters.parameters()
        if parameter.requires_grad
    ]
    assert any(gradient is not None for gradient in adapter_gradients)
    assert all(
        torch.isfinite(gradient).all()
        for gradient in adapter_gradients
        if gradient is not None
    )


def test_entmax_model_is_registered_in_otgenepert_factory():
    artifacts = SimpleNamespace(
        modules={"model": object()},
        gene_embs_list=[torch.randn(5, 4)],
    )
    model = build_ot_gene_pert_model(
        artifacts,
        n_genes=3,
        ablation_model=None,
        model_type="retrieval_composed_delta_entmax",
        hidden_dim=8,
        latent_dim=5,
        noise_dim=0,
        low_rank=2,
        lora_rank=2,
        dropout=0.0,
        retrieval_temperature=0.2,
        retrieval_alpha=1.5,
    )
    assert isinstance(model, RetrievalComposedDeltaEntmaxModel)
    assert model.retrieval_mode == "entmax"
    assert model.retrieval_topk == 0


def test_response_calibration_combines_gram_and_neighbor_ranking():
    torch.manual_seed(11)
    model = _make_model()
    stats = _pretrain_retrieval_metric(
        model=model,
        gene_embs=[torch.randn(5, 4)],
        bank_gene_pert_idx=torch.tensor([0, 1, 2, 3]),
        bank_deltas=torch.randn(4, 3),
        global_ctrl_mean=torch.zeros(3),
        device=torch.device("cpu"),
        epochs=2,
        lr=1e-3,
        weight_decay=0.0,
        ranking_coeff=0.25,
        ranking_margin=0.05,
        ranking_topk=1,
    )
    assert set(stats) == {
        "metric_pretrain_loss_initial",
        "metric_pretrain_loss_final",
        "metric_pretrain_gram_loss_initial",
        "metric_pretrain_gram_loss_final",
        "metric_pretrain_ranking_loss_initial",
        "metric_pretrain_ranking_loss_final",
    }
    assert all(torch.isfinite(torch.tensor(value)) for value in stats.values())


def test_inference_returns_json_serializable_per_query_diagnostics():
    torch.manual_seed(13)
    model = _make_model()
    gene_embeddings = [torch.randn(5, 4)]
    output = collect_ot_gene_pert_predictions(
        model,
        test_loader=[
            (
                torch.randn(2, 3),
                torch.tensor([0]),
                torch.randn(2, 3),
                None,
                "gene0",
            )
        ],
        gene_embs=gene_embeddings,
        device=torch.device("cpu"),
        gene2num={"gene0": 0},
        bank_gene_pert_idx=torch.tensor([1, 2, 3]),
        bank_deltas=torch.randn(3, 3),
        bank_condition_names=["gene1", "gene2", "gene3"],
        bank_primary_pert_names=["gene1", "gene2", "gene3"],
        return_retrieval_diagnostics=True,
    )
    predictions, diagnostics = output
    assert len(predictions[0]) == 2
    assert len(diagnostics) == 1
    assert len(diagnostics[0]["full_bank_weights"]) == 3
    assert sum(diagnostics[0]["full_bank_weights"]) == pytest.approx(1.0)


def test_leave_one_out_mask_excludes_equivalent_primary_conditions():
    mask = _build_bank_valid_mask(
        current_condition_name="gene0+ctrl",
        bank_condition_names=["gene0+ctrl", "gene0+gene1", "gene2+ctrl"],
        bank_primary_pert_names=["gene0", "gene0", "gene2"],
        device=torch.device("cpu"),
    )
    assert mask.tolist() == [False, False, True]
