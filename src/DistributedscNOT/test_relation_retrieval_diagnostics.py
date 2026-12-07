import torch

from benchmark_runs.diagnose_relation_retrieval import (
    entmax15,
    pairwise_difference_denominators,
    prediction_metrics,
    relation_from_sparse_weights,
    relation_score_matrix,
    sparse_entmax15,
)
from models import entmax_bisect


def test_closed_form_and_sparse_entmax_match_existing_bisection():
    torch.manual_seed(11)
    logits = torch.randn(200)
    expected = entmax_bisect(logits, alpha=1.5, n_iter=80)
    actual = entmax15(logits)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)

    indices, weights = sparse_entmax15(logits, initial_candidates=8)
    reconstructed = torch.zeros_like(logits).scatter(0, indices, weights)
    torch.testing.assert_close(reconstructed, actual, atol=1e-6, rtol=1e-6)


def test_relation_scores_and_weighted_response_use_directed_pairs():
    keys = torch.tensor([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])
    _, denominators = pairwise_difference_denominators(keys)
    scores = relation_score_matrix(torch.tensor([1.0, 0.0]), keys, denominators)
    assert torch.isneginf(scores.diagonal()).all()
    assert scores[0, 1] > 0.999
    assert scores[1, 0] < -0.999

    deltas = torch.tensor([[1.0, 2.0], [4.0, 8.0], [2.0, 3.0]])
    flat = torch.tensor([1, 5])  # 0->1 and 1->2 for n=3
    weights = torch.tensor([0.25, 0.75])
    actual = relation_from_sparse_weights(flat, weights, deltas)
    expected = 0.25 * (deltas[1] - deltas[0]) + 0.75 * (deltas[2] - deltas[1])
    torch.testing.assert_close(actual, expected)


def test_zero_length_bank_relations_are_never_retrieved():
    keys = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    _, denominators = pairwise_difference_denominators(keys)
    scores = relation_score_matrix(torch.tensor([-1.0, 1.0]), keys, denominators)
    assert torch.isneginf(scores[0, 1])
    assert torch.isneginf(scores[1, 0])
    assert torch.isfinite(scores[0, 2])


def test_de_metrics_are_separately_averaged_and_empty_safe():
    pred_delta = torch.tensor([1.0, -2.0, 3.0, -4.0])
    true_delta = torch.tensor([1.0, 2.0, 1.0, -2.0])
    control = torch.tensor([5.0, 5.0, 5.0, 5.0])
    metrics = prediction_metrics(
        pred_delta, true_delta, control, torch.tensor([False, True, False, True])
    )
    assert metrics["mse"] == 6.0
    assert metrics["de_mse"] == 10.0
    assert metrics["de_signflip_percentage"] == 0.5

    empty = prediction_metrics(pred_delta, true_delta, control, torch.zeros(4, dtype=torch.bool))
    assert empty["de_mse"] != empty["de_mse"]
