import os
import math

os.environ.setdefault("MPLCONFIGDIR", "/tmp/distributedscnot-test-matplotlib")
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/distributedscnot-test-numba")

import numba
import pytest
import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
from types import SimpleNamespace


_original_numba_njit = numba.njit


def _non_caching_njit(*args, **kwargs):
    kwargs["cache"] = False
    return _original_numba_njit(*args, **kwargs)


numba.njit = _non_caching_njit

from models import RetrievalComposedDeltaEntmaxModel, RetrievalOnlyDeltaModel, entmax_bisect
from finnish_model import (
    _build_bank_valid_mask,
    _build_de_gene_masks,
    _centered_pearson_loss,
    _masked_smooth_l1_mean,
    _pairwise_rank_consistency_loss,
    _pretrain_retrieval_metric,
    _pretrain_signed_negative_prior,
    _signed_oracle_split,
    build_signed_retrieval_oracle_cache,
    build_ot_gene_pert_model,
    canonical_condition_identity,
    collect_ot_gene_pert_predictions,
    compute_canonical_train_overlap,
    fit_response_program_basis,
    select_signed_validation_checkpoint,
    validate_training_de_mask_coverage,
)


def _make_model(
    *, learn_alpha: bool = False, signed_retrieval_mode: str = "none"
) -> RetrievalComposedDeltaEntmaxModel:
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
        signed_retrieval_mode=signed_retrieval_mode,
        signed_head_dim=4,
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


def test_signed_score_split_has_normalized_branches_and_bounded_ratio():
    model = _make_model(signed_retrieval_mode="score_split")
    similarity = torch.tensor([0.8, -0.4, 0.0])
    retrieved, _, debug = model._retrieve_signed_delta_prior(
        similarity=similarity,
        gene_embs=[torch.randn(5, 4)],
        query_gene_pert_idx=torch.tensor([0]),
        bank_gene_pert_idx=torch.tensor([0, 1, 2]),
        bank_deltas=torch.eye(3),
        source_weights=torch.ones(1),
        latent_stack=torch.randn(1, 4),
        bank_valid_mask=torch.ones(3, dtype=torch.bool),
    )
    positive = debug["positive_full_bank_weights"]
    negative = debug["negative_full_bank_weights"]
    torch.testing.assert_close(positive.sum(), torch.tensor(1.0))
    torch.testing.assert_close(negative.sum(), torch.tensor(1.0))
    assert positive[2].item() == 0.0
    assert negative[2].item() == 0.0
    assert 0.0 <= debug["negative_ratio"] <= model.signed_negative_ratio_max
    torch.testing.assert_close(
        retrieved,
        (positive - debug["negative_ratio"] * negative).unsqueeze(0) @ torch.eye(3),
    )


@pytest.mark.parametrize("mode", ["dual_positive", "dual_signed"])
def test_dual_signed_retrieval_forward_and_gradients(mode):
    torch.manual_seed(23)
    model = _make_model(signed_retrieval_mode=mode)
    output = model(
        torch.randn(2, 3),
        [torch.randn(5, 4)],
        torch.tensor([0]),
        bank_gene_pert_idx=torch.tensor([1, 2, 3]),
        bank_deltas=torch.randn(3, 3),
        return_aux=True,
    )
    debug = output["retrieval_debug"]
    assert output["pred"].shape == (2, 3)
    assert torch.isfinite(output["pred"]).all()
    assert 0.0 <= debug["negative_ratio"] <= model.signed_negative_ratio_max
    output["pred"].square().mean().backward()
    assert any(
        parameter.grad is not None
        for parameter in model.signed_positive_queries.parameters()
    )
    if mode == "dual_signed":
        assert any(
            parameter.grad is not None
            for parameter in model.signed_negative_queries.parameters()
        )
    else:
        assert debug["negative_support_size"] == 0


def test_signed_overlap_penalty_is_differentiable_and_metric_params_include_heads():
    model = _make_model(signed_retrieval_mode="dual_signed")
    metric_ids = {id(parameter) for parameter in model.metric_learning_parameters()}
    assert id(next(model.signed_negative_ratio_gate.parameters())) in metric_ids
    assert id(next(model.signed_positive_queries.parameters())) in metric_ids
    assert id(next(model.signed_negative_queries.parameters())) in metric_ids
    output = model(
        torch.randn(1, 3),
        [torch.randn(5, 4)],
        torch.tensor([0]),
        bank_gene_pert_idx=torch.tensor([1, 2, 3]),
        bank_deltas=torch.randn(3, 3),
        return_aux=True,
    )
    penalty = output["retrieval_debug"]["signed_overlap_penalty"]
    assert torch.isfinite(penalty)
    penalty.backward()
    assert any(parameter.grad is not None for parameter in model.signed_negative_ratio_gate.parameters())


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


def test_signed_inference_diagnostics_include_branch_coefficients():
    model = _make_model(signed_retrieval_mode="score_split")
    _, diagnostics = collect_ot_gene_pert_predictions(
        model,
        test_loader=[
            (torch.randn(1, 3), torch.tensor([0]), torch.randn(1, 3), None, "gene0")
        ],
        gene_embs=[torch.randn(5, 4)],
        device=torch.device("cpu"),
        gene2num={"gene0": 0},
        bank_gene_pert_idx=torch.tensor([1, 2, 3]),
        bank_deltas=torch.randn(3, 3),
        bank_condition_names=["gene1", "gene2", "gene3"],
        bank_primary_pert_names=["gene1", "gene2", "gene3"],
        return_retrieval_diagnostics=True,
    )
    row = diagnostics[0]
    assert row["retrieval_mode"] == "score_split"
    assert len(row["full_bank_coefficients"]) == 3
    assert len(row["positive_full_bank_weights"]) == 3
    assert len(row["negative_full_bank_weights"]) == 3
    assert isinstance(row["negative_branch_empty"], bool)


def test_leave_one_out_mask_excludes_equivalent_primary_conditions():
    mask = _build_bank_valid_mask(
        current_condition_name="gene0+ctrl",
        bank_condition_names=["gene0+ctrl", "gene0+gene1", "gene2+ctrl"],
        bank_primary_pert_names=["gene0", "gene0", "gene2"],
        device=torch.device("cpu"),
    )
    assert mask.tolist() == [False, False, True]


def test_ensembl_de_masks_are_expression_ordered_and_coverage_checked():
    adata = SimpleNamespace(
        var=pd.DataFrame(
            {"ensembl_id": ["ENSG1.1", "ENSG2", "ENSG3.7"]},
            index=["symbol_a", "symbol_b", "symbol_c"],
        ),
        obs=pd.DataFrame(
            {
                "condition": ["a", "a", "b"],
                "condition_name": ["A", "A", "B"],
            }
        ),
        uns={"top_non_zero_de_20": {"A": ["ENSG3", "ENSG1.99"], "B": ["ENSG2"]}},
    )
    masks, metadata = _build_de_gene_masks(
        adata, list(adata.var.index), return_metadata=True
    )
    assert masks["a"].tolist() == [True, False, True]
    assert masks["b"].tolist() == [False, True, False]
    assert metadata["identifier_source"] == "ensembl_id"
    assert metadata["num_nonempty_conditions"] == 2
    assert metadata["mask_size_min"] == 1
    assert metadata["mask_size_max"] == 2

    with pytest.raises(ValueError, match="positive DE-loss coefficient"):
        validate_training_de_mask_coverage(torch.zeros(2, 3, dtype=torch.bool), 1.0)
    validate_training_de_mask_coverage(torch.zeros(2, 3, dtype=torch.bool), 0.0)


def test_multigene_bank_aggregation_is_permutation_invariant():
    model = _make_model()
    embeddings = torch.tensor([[1.0, 0.0], [0.0, 1.0], [2.0, 2.0]])
    adapter = torch.nn.Identity()
    first = model._aggregate_bank_latents(
        adapter,
        embeddings,
        torch.tensor([[0, 1, -1], [0, 2, -1]]),
        torch.tensor([[True, True, False], [True, True, False]]),
    )
    permuted = model._aggregate_bank_latents(
        adapter,
        embeddings,
        torch.tensor([[1, 0, -1], [2, 0, -1]]),
        torch.tensor([[True, True, False], [True, True, False]]),
    )
    torch.testing.assert_close(first, permuted)
    assert not torch.allclose(first[0], first[1])


def test_residual_disabled_matches_c0_and_signed_modules_train_separately():
    torch.manual_seed(41)
    kwargs = dict(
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
    )
    c0 = RetrievalComposedDeltaEntmaxModel(**kwargs)
    signed = RetrievalComposedDeltaEntmaxModel(
        **kwargs,
        signed_retrieval_mode="residual_dual_signed",
        signed_negative_ratio_max=1.0,
        signed_negative_ratio_init=1e-3,
    )
    signed.load_state_dict(c0.state_dict(), strict=False)
    signed.set_signed_correction_enabled(False)
    c0.eval()
    signed.eval()
    control = torch.randn(2, 3)
    embeddings = [torch.randn(6, 4)]
    bank_idx = torch.tensor([[0, 0], [1, 0], [2, 3]])
    bank_mask = torch.tensor([[True, False], [True, False], [True, True]])
    deltas = torch.randn(3, 3)
    c0_out = c0(
        control,
        embeddings,
        torch.tensor([2]),
        bank_gene_pert_idx=bank_idx,
        bank_gene_pert_mask=bank_mask,
        bank_deltas=deltas,
        return_aux=True,
    )
    signed_out = signed(
        control,
        embeddings,
        torch.tensor([2]),
        bank_gene_pert_idx=bank_idx,
        bank_gene_pert_mask=bank_mask,
        bank_deltas=deltas,
        return_aux=True,
    )
    torch.testing.assert_close(c0_out["pred"], signed_out["pred"], atol=1e-6, rtol=0)
    torch.testing.assert_close(
        c0_out["retrieval_debug"]["full_bank_weights"],
        signed_out["retrieval_debug"]["positive_full_bank_weights"],
        atol=1e-6,
        rtol=0,
    )

    signed.set_signed_correction_enabled(True)
    for parameter in list(signed.source_adapters.parameters()) + list(signed.source_scores.parameters()):
        parameter.requires_grad_(False)
    signed_out = signed(
        control,
        embeddings,
        torch.tensor([2]),
        bank_gene_pert_idx=bank_idx,
        bank_gene_pert_mask=bank_mask,
        bank_deltas=deltas,
    )
    signed_out.square().mean().backward()
    assert any(p.grad is not None for p in signed.signed_negative_scorer.parameters())
    assert any(p.grad is not None for p in signed.signed_negative_ratio_gate.parameters())
    assert all(p.grad is None for p in signed.source_adapters.parameters())


def test_signed_oracle_is_deterministic_leave_one_out_and_top_ten_percent():
    names = [f"condition_{idx}" for idx in range(15)]
    deltas = torch.randn(15, 6, generator=torch.Generator().manual_seed(9))
    first = build_signed_retrieval_oracle_cache(
        bank_condition_names=names, bank_deltas=deltas
    )
    second = build_signed_retrieval_oracle_cache(
        bank_condition_names=names, bank_deltas=deltas
    )
    assert first["settings"] == second["settings"]
    assert first["fold_ids"] == second["fold_ids"]
    for name in names:
        record = first["records"][name]
        assert record["query_index"] not in record["donor_indices"]
        if record["donor_indices"]:
            assert record["retained_count"] == max(
                1, math.ceil(0.10 * len(record["donor_indices"]))
            )
        assert torch.equal(record["negative_target"], second["records"][name]["negative_target"])


def test_signed_checkpoint_selection_honors_de_lexicographic_policy():
    c0 = {"val/mse": 1.0, "val/pseudo_bulked_delta_pcc": 0.5}
    candidates = [
        {"val/mse": 1.01, "val/pseudo_bulked_delta_pcc": 0.5, "val/pseudo_bulked_delta_pcc_de": 0.61, "val/de_mse": 0.8},
        {"val/mse": 1.02, "val/pseudo_bulked_delta_pcc": 0.51, "val/pseudo_bulked_delta_pcc_de": 0.60, "val/de_mse": 0.2},
        {"val/mse": 1.10, "val/pseudo_bulked_delta_pcc": 0.5, "val/pseudo_bulked_delta_pcc_de": 0.99, "val/de_mse": 0.1},
    ]
    selected = select_signed_validation_checkpoint(candidates, c0)
    assert selected is candidates[1]


def test_canonical_condition_identity_is_order_invariant():
    assert canonical_condition_identity("GENE+ctrl") == canonical_condition_identity("ctrl+GENE")
    assert canonical_condition_identity("GENEA+GENEB") == canonical_condition_identity("GENEB+GENEA")
    assert canonical_condition_identity("GENEA+GENEB") != canonical_condition_identity("GENEA+GENEC")
    assert canonical_condition_identity("ctrl") == "ctrl"


def test_leave_one_out_mask_excludes_reordered_combinatorial_duplicate():
    # "GENEA+GENEB" and "GENEB+GENEA" are the same intervention. The
    # first-token-only `same_primary` check alone would miss this because
    # neither bank row's primary ("GENEA" and "GENEB" respectively) matches
    # the query's primary ("GENEA") for row 1.
    mask = _build_bank_valid_mask(
        current_condition_name="GENEA+GENEB",
        bank_condition_names=["GENEB+GENEA", "GENEC+ctrl"],
        bank_primary_pert_names=["GENEB", "GENEC"],
        device=torch.device("cpu"),
    )
    assert mask.tolist() == [False, True]


def test_signed_oracle_split_agrees_for_reordered_combinatorial_duplicate():
    assert _signed_oracle_split("GENEA+GENEB", num_folds=5) == _signed_oracle_split(
        "GENEB+GENEA", num_folds=5
    )
    assert _signed_oracle_split("GENE+ctrl", num_folds=5) == _signed_oracle_split(
        "ctrl+GENE", num_folds=5
    )


def test_canonical_train_overlap_flags_only_reordered_duplicates():
    overlap = compute_canonical_train_overlap(
        train_condition_names=["GENEA+GENEB", "GENEC+ctrl"],
        evaluated_condition_names=["GENEB+GENEA", "GENED+ctrl", "GENEC+ctrl"],
    )
    assert overlap["num_evaluated_conditions"] == 3
    assert overlap["num_canonical_overlap"] == 1
    assert overlap["overlaps"] == {"GENEB+GENEA": "GENEA+GENEB"}


def test_response_program_basis_reconstructs_a_low_rank_bank():
    generator = torch.Generator().manual_seed(0)
    names = [f"condition_{idx}" for idx in range(40)]
    basis_truth = torch.randn(50, 3, generator=generator)
    coeffs_truth = torch.randn(40, 3, generator=generator)
    deltas = coeffs_truth @ basis_truth.T + 5.0

    result = fit_response_program_basis(deltas, names, candidate_ranks=(1, 2, 3, 8, 20))

    assert result["basis"].shape[0] == 50
    assert result["coefficients"].shape == (40, result["basis"].shape[1])
    assert result["metadata"]["selected_rank"] <= 8
    torch.testing.assert_close(result["mu"], deltas.mean(dim=0))
    reconstructed = result["mu"] + result["coefficients"] @ result["basis"].T
    assert F.mse_loss(reconstructed, deltas).item() < 0.5


def test_response_program_basis_is_invariant_to_bank_item_reordering():
    generator = torch.Generator().manual_seed(1)
    names = [f"condition_{idx}" for idx in range(20)]
    deltas = torch.randn(20, 10, generator=generator)
    forward = fit_response_program_basis(deltas, names, candidate_ranks=(2, 4, 8))
    permutation = torch.randperm(20, generator=torch.Generator().manual_seed(2))
    permuted_names = [names[i] for i in permutation.tolist()]
    permuted = fit_response_program_basis(deltas[permutation], permuted_names, candidate_ranks=(2, 4, 8))
    assert forward["metadata"]["selected_rank"] == permuted["metadata"]["selected_rank"]


def test_pairwise_rank_consistency_loss_prefers_aligned_scores():
    reference_similarity = torch.tensor([0.9, 0.5, -0.2, -0.8])
    aligned_scores = torch.tensor([4.0, 2.0, 1.0, -3.0])
    reversed_scores = -aligned_scores

    torch.manual_seed(0)
    aligned_loss = _pairwise_rank_consistency_loss(aligned_scores, reference_similarity, num_pairs=256)
    torch.manual_seed(0)
    reversed_loss = _pairwise_rank_consistency_loss(reversed_scores, reference_similarity, num_pairs=256)

    assert aligned_loss.item() < reversed_loss.item()
    assert _pairwise_rank_consistency_loss(
        torch.tensor([1.0]), torch.tensor([1.0]), num_pairs=8
    ).item() == 0.0


def test_retrieval_confidence_gain_disabled_is_identity_and_enabled_is_bounded():
    disabled = _make_model()
    assert disabled._retrieval_confidence_gain({"support_size": 5}) == 1.0

    enabled = RetrievalComposedDeltaEntmaxModel(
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
        retrieval_confidence_gain_enabled=True,
        retrieval_confidence_gain_min=0.5,
        retrieval_confidence_gain_max=1.5,
    )
    # Zero-initialized gate: sigmoid(0)=0.5, so the gain starts at the exact
    # midpoint of [min, max] regardless of the input features.
    gain = enabled._retrieval_confidence_gain(
        {"support_size": 12, "effective_neighbor_count": 4.0, "response_disagreement": 0.3}
    )
    torch.testing.assert_close(gain, torch.tensor(1.0))
    for parameter in enabled.retrieval_confidence_gain_head.parameters():
        torch.nn.init.constant_(parameter, 10.0)
    high_gain = enabled._retrieval_confidence_gain({"support_size": 1, "effective_neighbor_count": 1.0, "response_disagreement": 0.0})
    assert 0.5 <= float(high_gain.item()) <= 1.5


# --- S3: negative-branch rank-consistency pretraining (root-cause fix for
# S1/S2's rank-1 support collapse, agent a98c7a7c128e7e440) ----------------


def _make_signed_model(
    *, negative_alpha: float | None = None, negative_temperature: float | None = None
) -> RetrievalComposedDeltaEntmaxModel:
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
        retrieval_temperature=0.2,
        retrieval_alpha=1.5,
        signed_retrieval_mode="residual_dual_signed",
        signed_negative_ratio_max=1.0,
        signed_negative_ratio_init=1e-3,
        signed_negative_retrieval_alpha=negative_alpha,
        signed_negative_retrieval_temperature=negative_temperature,
    )


def test_signed_negative_alpha_temperature_default_to_legacy_shared_scale():
    """None (the default) must reproduce the exact pre-S3 shared-scale
    behavior, so every existing S1/S2 alias stays reproducible."""
    torch.manual_seed(5)
    model = _make_signed_model()
    model.eval()
    control = torch.randn(1, 3)
    embeddings = [torch.randn(6, 4)]
    bank_idx = torch.tensor([1, 2, 3, 4])
    deltas = torch.randn(4, 3)
    out = model(
        control,
        embeddings,
        torch.tensor([0]),
        bank_gene_pert_idx=bank_idx,
        bank_deltas=deltas,
        return_aux=True,
    )
    debug = out["retrieval_debug"]
    assert debug["negative_retrieval_alpha"] == pytest.approx(debug["retrieval_alpha"])
    assert debug["negative_retrieval_temperature"] == pytest.approx(model.retrieval_temperature)


def test_signed_negative_alpha_temperature_decouple_from_positive_branch():
    """A dense (alpha~1) negative branch must broaden support relative to a
    sparse one, independent of the (unchanged) positive branch's alpha."""
    torch.manual_seed(7)
    dense = _make_signed_model(negative_alpha=1.0001, negative_temperature=1.0)
    torch.manual_seed(7)
    sparse = _make_signed_model(negative_alpha=2.0, negative_temperature=0.2)
    sparse.load_state_dict(dense.state_dict(), strict=False)
    dense.eval()
    sparse.eval()

    control = torch.randn(1, 3)
    embeddings = [torch.randn(6, 4)]
    bank_idx = torch.tensor([1, 2, 3, 4, 5])
    deltas = torch.randn(5, 3)
    dense_debug = dense(
        control, embeddings, torch.tensor([0]), bank_gene_pert_idx=bank_idx, bank_deltas=deltas, return_aux=True
    )["retrieval_debug"]
    sparse_debug = sparse(
        control, embeddings, torch.tensor([0]), bank_gene_pert_idx=bank_idx, bank_deltas=deltas, return_aux=True
    )["retrieval_debug"]

    assert dense_debug["negative_retrieval_alpha"] == pytest.approx(1.0001)
    assert sparse_debug["negative_retrieval_alpha"] == pytest.approx(2.0)
    # Positive branch is untouched by the negative-branch override.
    assert dense_debug["retrieval_alpha"] == pytest.approx(sparse_debug["retrieval_alpha"])
    assert dense_debug["positive_support_size"] == sparse_debug["positive_support_size"]
    # A dense (alpha~1) map cannot be sparser than a sparsemax (alpha=2) map
    # over the same underlying raw scores.
    assert dense_debug["negative_support_size"] >= sparse_debug["negative_support_size"]
    assert dense_debug["negative_weight_entropy"] >= sparse_debug["negative_weight_entropy"] - 1e-6


def test_negative_weight_entropy_tensor_is_differentiable_and_nonnegative():
    torch.manual_seed(11)
    model = _make_signed_model(negative_alpha=1.2, negative_temperature=0.5)
    control = torch.randn(1, 3)
    embeddings = [torch.randn(6, 4)]
    bank_idx = torch.tensor([1, 2, 3, 4])
    deltas = torch.randn(4, 3)
    out = model(
        control, embeddings, torch.tensor([0]), bank_gene_pert_idx=bank_idx, bank_deltas=deltas, return_aux=True
    )
    entropy = out["retrieval_debug"]["negative_weight_entropy_tensor"]
    assert torch.is_tensor(entropy)
    assert entropy.requires_grad
    assert entropy.item() >= 0.0
    entropy.backward()
    assert any(p.grad is not None for p in model.signed_negative_scorer.parameters())


def test_signed_oracle_cache_full_coefficients_align_with_donor_indices():
    """New S3 field: a full (non-top-k) per-donor coefficient vector, used as
    the leave-one-out rank-consistency reference. Must align 1:1 with
    donor_indices and the retained top-k must be a subset of it by value."""
    names = [f"condition_{idx}" for idx in range(12)]
    deltas = torch.randn(12, 5, generator=torch.Generator().manual_seed(3))
    cache = build_signed_retrieval_oracle_cache(
        bank_condition_names=names, bank_deltas=deltas, num_internal_folds=2
    )
    for name in names:
        record = cache["records"][name]
        donor_indices = record["donor_indices"]
        full_coefficients = record["full_coefficients"]
        assert full_coefficients.numel() == len(donor_indices)
        if not donor_indices:
            continue
        retained = record["retained_coefficients"]
        retained_positions = [
            donor_indices.index(idx) for idx in record["retained_donor_indices"]
        ]
        torch.testing.assert_close(full_coefficients[retained_positions], retained, atol=1e-5, rtol=1e-5)


def test_pretrain_signed_negative_prior_noop_at_zero_epochs():
    torch.manual_seed(17)
    model = _make_signed_model(negative_alpha=1.0001, negative_temperature=1.0)
    before = {name: param.clone() for name, param in model.named_parameters()}
    names = [f"condition_{idx}" for idx in range(5)]
    deltas = torch.randn(5, 3)
    cache = build_signed_retrieval_oracle_cache(
        bank_condition_names=names, bank_deltas=deltas, num_internal_folds=2
    )
    stats = _pretrain_signed_negative_prior(
        model=model,
        gene_embs=[torch.randn(6, 4)],
        bank_gene_pert_idx=torch.tensor([0, 1, 2, 3, 4]),
        bank_gene_pert_mask=None,
        bank_deltas=deltas,
        bank_condition_names=names,
        bank_primary_pert_names=names,
        global_ctrl_mean=torch.randn(3),
        device=torch.device("cpu"),
        epochs=0,
        lr=1e-2,
        oracle_cache=cache,
    )
    assert stats == {}
    for name, param in model.named_parameters():
        torch.testing.assert_close(param, before[name])


def test_pretrain_signed_negative_prior_updates_only_negative_branch_params():
    torch.manual_seed(19)
    model = _make_signed_model(negative_alpha=1.0001, negative_temperature=1.0)
    names = [f"condition_{idx}" for idx in range(6)]
    deltas = torch.randn(6, 3, generator=torch.Generator().manual_seed(23))
    global_ctrl_mean = torch.randn(3)
    gene_embs = [torch.randn(8, 4)]
    cache = build_signed_retrieval_oracle_cache(
        bank_condition_names=names, bank_deltas=deltas, num_internal_folds=2
    )

    before_negative_scorer = [p.clone() for p in model.signed_negative_scorer.parameters()]
    before_response_encoder = [p.clone() for p in model.signed_response_encoder.parameters()]
    before_ratio_gate = [p.clone() for p in model.signed_negative_ratio_gate.parameters()]
    before_source_adapters = [p.clone() for p in model.source_adapters.parameters()]
    requires_grad_before = {name: p.requires_grad for name, p in model.named_parameters()}

    stats = _pretrain_signed_negative_prior(
        model=model,
        gene_embs=gene_embs,
        bank_gene_pert_idx=torch.tensor([0, 1, 2, 3, 4, 5]),
        bank_gene_pert_mask=None,
        bank_deltas=deltas,
        bank_condition_names=names,
        bank_primary_pert_names=names,
        global_ctrl_mean=global_ctrl_mean,
        device=torch.device("cpu"),
        epochs=2,
        lr=5e-2,
        oracle_cache=cache,
        rank_consistency_coeff=1.0,
        rank_consistency_num_pairs=16,
    )

    assert "signed_negative_pretrain_rank_loss_initial" in stats
    assert "signed_negative_pretrain_rank_loss_final" in stats

    after_negative_scorer = list(model.signed_negative_scorer.parameters())
    after_response_encoder = list(model.signed_response_encoder.parameters())
    after_ratio_gate = list(model.signed_negative_ratio_gate.parameters())
    after_source_adapters = list(model.source_adapters.parameters())

    assert any(
        not torch.allclose(a, b) for a, b in zip(before_negative_scorer, after_negative_scorer)
    ) or any(not torch.allclose(a, b) for a, b in zip(before_response_encoder, after_response_encoder))
    # Ratio gate and positive retrieval are deliberately left frozen by this
    # pretraining phase (see _pretrain_signed_negative_prior's docstring).
    for a, b in zip(before_ratio_gate, after_ratio_gate):
        torch.testing.assert_close(a, b)
    for a, b in zip(before_source_adapters, after_source_adapters):
        torch.testing.assert_close(a, b)
    # requires_grad flags must be restored exactly as they were before.
    for name, p in model.named_parameters():
        assert p.requires_grad == requires_grad_before[name]


def test_pretrain_signed_negative_prior_empty_cache_and_missing_modules_are_safe():
    model = _make_signed_model()
    # No records at all: safe no-op.
    stats = _pretrain_signed_negative_prior(
        model=model,
        gene_embs=[torch.randn(6, 4)],
        bank_gene_pert_idx=torch.tensor([0, 1, 2]),
        bank_gene_pert_mask=None,
        bank_deltas=torch.randn(3, 3),
        bank_condition_names=["a", "b", "c"],
        bank_primary_pert_names=["a", "b", "c"],
        global_ctrl_mean=torch.randn(3),
        device=torch.device("cpu"),
        epochs=3,
        lr=1e-2,
        oracle_cache={"records": {}},
    )
    assert stats == {}

    # A model with no signed modules at all (signed_retrieval_mode="none")
    # must also no-op rather than error.
    plain_model = _make_model()
    stats_plain = _pretrain_signed_negative_prior(
        model=plain_model,
        gene_embs=[torch.randn(6, 4)],
        bank_gene_pert_idx=torch.tensor([0, 1, 2]),
        bank_gene_pert_mask=None,
        bank_deltas=torch.randn(3, 3),
        bank_condition_names=["a", "b", "c"],
        bank_primary_pert_names=["a", "b", "c"],
        global_ctrl_mean=torch.randn(3),
        device=torch.device("cpu"),
        epochs=3,
        lr=1e-2,
        oracle_cache={"records": {"a": {"donor_indices": [1, 2], "full_coefficients": torch.tensor([0.1, -0.2])}}},
    )
    assert stats_plain == {}
