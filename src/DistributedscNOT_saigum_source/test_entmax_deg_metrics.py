import numpy as np

from benchmark_runs.entmax_deg_metrics import (
    aggregate_rows,
    set_metrics,
    top_k_pcc_metrics,
    top_welch_genes,
)


def test_top_welch_genes_ranks_effective_gene_first():
    control = np.zeros((8, 4), dtype=np.float32)
    perturbed = control.copy()
    perturbed[:, 2] = 5.0
    perturbed[:, 0] = np.arange(8, dtype=np.float32)
    ranked = top_welch_genes(perturbed, control, 2)
    assert ranked.tolist() == [2, 0]


def test_set_metrics_counts_and_empty_prediction_are_safe():
    metrics = set_metrics([0, 1], [1, 2], n_genes=4)
    assert metrics["test/deg_overlap"] == 1.0
    assert metrics["test/deg_true_count"] == 2.0
    assert metrics["test/deg_predicted_count"] == 2.0
    assert metrics["test/deg_precision"] == 0.5
    assert metrics["test/deg_recall"] == 0.5
    assert metrics["test/deg_f1"] == 0.5
    assert metrics["test/deg_jaccard"] == 1.0 / 3.0


def test_top_k_pcc_uses_centered_delta_and_empty_rank_is_zero():
    predicted = np.array([1.0, 3.0, 5.0, 7.0])
    observed = np.array([2.0, 4.0, 6.0, 8.0])
    control = np.ones(4)
    metrics = top_k_pcc_metrics(predicted, observed, control, [0, 1, 2])
    assert metrics["pcc"] > 0.99
    assert metrics["delta_pcc"] > 0.99
    assert top_k_pcc_metrics(predicted, observed, control, [])["pcc"] == 0.0


def test_aggregate_rows_keeps_empty_input_and_scored_count():
    empty = aggregate_rows([])
    assert empty["test/deg_scored_conditions"] == 0.0
    row = set_metrics([0], [0], n_genes=2)
    row.update(
        {
            "test/deg100_delta_pcc": 0.75,
            "test/deg_100_pcc": 0.8,
            "test/deg200delta_pcc": 0.7,
            "test/deg_200delta_pcc": 0.9,
            "test/deg_200_pcc": 0.9,
        }
    )
    aggregate = aggregate_rows([row])
    assert aggregate["test/deg_scored_conditions"] == 1.0
    assert aggregate["test/deg_200delta_pcc"] == 0.9
