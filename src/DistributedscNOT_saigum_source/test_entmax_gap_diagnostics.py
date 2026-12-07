import numpy as np
import pandas as pd
import torch

from benchmark_runs.diagnose_entmax_performance_gaps import (
    _metric_row,
    _paired_attribution,
)


def test_paired_attribution_has_expected_sign_and_win_count():
    rows = []
    for fold in range(2):
        for variant, mse, de_mse, delta, de_delta in (
            ("E0", 0.20, 0.30, 0.40, 0.50),
            ("E1", 0.18, 0.25, 0.45, 0.55),
            ("E2", 0.19, 0.20, 0.42, 0.60),
        ):
            rows.append(
                {
                    "dataset": "norman",
                    "fold": fold,
                    "variant": variant,
                    "mse": mse,
                    "de_mse": de_mse,
                    "pcc": 0.9,
                    "de_pcc": 0.8,
                    "delta_pcc": delta,
                    "de_delta_pcc": de_delta,
                    "signflip_percentage": 0.2,
                    "de_signflip_percentage": 0.3,
                }
            )
    paired, summary = _paired_attribution(pd.DataFrame(rows))
    objective = paired[paired["contrast"] == "E2_minus_E0_objective"].iloc[0]
    assert objective["de_delta_pcc_E2_minus_E0"] > 0
    assert objective["mse_E2_minus_E0"] < 0
    summary_row = summary[summary["contrast"] == "E2_minus_E0_objective"].iloc[0]
    assert summary_row["de_delta_pcc_E2_minus_E0_wins"] == 2


def test_metric_row_uses_separate_de_mask_and_is_finite():
    row = _metric_row(
        dataset="adamson",
        variant="E0",
        fold=0,
        condition="GENE+ctrl",
        method="full",
        pred_delta=np.asarray([1.0, -1.0, 0.0, 2.0]),
        true_delta=np.asarray([1.0, 1.0, 0.0, -2.0]),
        control=np.asarray([2.0, 2.0, 2.0, 2.0]),
        de_mask=np.asarray([False, True, False, True]),
    )
    assert row["mse"] > 0
    assert row["de_mse"] > 0
    assert np.isclose(row["de_delta_pcc"], -1.0)


def test_metric_row_empty_de_mask_is_explicit_nan():
    row = _metric_row(
        dataset="adamson",
        variant="E0",
        fold=0,
        condition="GENE+ctrl",
        method="full",
        pred_delta=np.asarray([1.0, -1.0]),
        true_delta=np.asarray([1.0, 1.0]),
        control=np.asarray([2.0, 2.0]),
        de_mask=np.asarray([False, False]),
    )
    assert np.isnan(row["de_mse"])
