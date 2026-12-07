import numpy as np
import pandas as pd
import torch

from benchmark_runs.diagnose_delta_bank_representability import (
    _fit_mse_mixture,
    _metrics,
    _project_l1_at_most_one,
    _project_simplex,
    _signed_projection,
)


def test_simplex_projection_is_feasible_and_preserves_mass():
    values = torch.tensor([[2.0, -1.0, 0.5], [-2.0, -3.0, -4.0]])
    projected = _project_simplex(values)
    assert torch.all(projected >= 0)
    assert torch.allclose(projected.sum(dim=1), torch.ones(2), atol=1e-6)


def test_mse_simplex_recovers_exact_convex_composition():
    bank = torch.tensor([[1.0, 0.0], [0.0, 1.0], [2.0, 2.0]])
    target = torch.tensor([[0.25, 0.75]])
    weights, prediction = _fit_mse_mixture(bank, target, constraint="simplex", iterations=500)
    assert torch.allclose(prediction, target, atol=1e-4)
    assert torch.isclose(weights.sum(), torch.tensor(1.0), atol=1e-6)


def test_signed_span_recovers_signed_target_outside_convex_hull():
    bank = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    target = torch.tensor([[-1.0, 2.0]])
    weights, prediction = _signed_projection(bank, target, ridge=None)
    assert torch.allclose(prediction, target, atol=1e-5)
    assert weights[0, 0] < 0 and weights[0, 1] > 0


def test_metrics_include_de_fields_without_recursive_duplicate_names():
    row = _metrics(
        np.asarray([1.0, -1.0, 2.0]),
        np.asarray([1.0, 1.0, 0.0]),
        np.asarray([False, True, True]),
    )
    assert "de_mse" in row
    assert "de_de_mse" not in row
    assert np.isfinite(row["de_mse"])
