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

from models import RetrievalComposedDeltaEntmaxModel  # noqa: E402
from finnish_model import build_ot_gene_pert_model, target_align_bank_deltas  # noqa: E402


def _model():
    torch.manual_seed(0)
    return RetrievalComposedDeltaEntmaxModel(
        n_genes=3, pert_input_dims=[4], hidden_dim=8, latent_dim=5, pert_latent_dim=4,
        noise_dim=0, low_rank=2, lora_rank=2, dropout=0.0, retrieval_temperature=1.0,
    )


# pert genes 0..4; bank rows target pert genes 1, 2, 3
GENE_EMBS = [torch.randn(5, 4, generator=torch.Generator().manual_seed(1))]
BANK_IDX = torch.tensor([[1], [2], [3]])
BANK_MASK = torch.ones(3, 1, dtype=torch.bool)
BANK_DELTAS = torch.tensor([[-0.9, 0.1, 0.2], [0.3, -0.5, 0.1], [0.0, 0.2, -0.4]])
EXPR_IDX = torch.tensor([2, 0, 1, -1, -1])  # pert gene 0 -> expression col 2; 3, 4 unmeasured
RHO = torch.tensor([-0.9, -0.5, -0.1])
CTRL = torch.tensor([1.0, 1.0, 2.0])


def _retrieve(model, query):
    _, weights, _, _ = model._source_components(torch.zeros(1, 3), GENE_EMBS, query)
    return model._retrieve_delta_prior(
        gene_embs=GENE_EMBS, query_gene_pert_idx=query, bank_gene_pert_idx=BANK_IDX,
        bank_deltas=BANK_DELTAS, source_weights=weights, bank_gene_pert_mask=BANK_MASK,
    )


def test_default_model_is_unchanged():
    model = _model()
    assert not getattr(model, "target_self_knockdown", False)
    base, _, _ = model._retrieve_delta_prior_untargeted(
        gene_embs=GENE_EMBS, query_gene_pert_idx=[0], bank_gene_pert_idx=BANK_IDX, bank_deltas=BANK_DELTAS,
        source_weights=model._source_components(torch.zeros(1, 3), GENE_EMBS, [0])[1], bank_gene_pert_mask=BANK_MASK,
    )
    wrapped, _, _ = _retrieve(model, [0])
    torch.testing.assert_close(wrapped, base)


def test_self_knockdown_written_only_at_query_target_and_differentiable():
    model = _model()
    base, _, _ = _retrieve(model, [0])
    weights = model._last_full_bank_weights.detach()
    model.enable_target_self_knockdown(pert_gene_expr_idx=EXPR_IDX, bank_self_rho=RHO, ctrl_mean=CTRL)
    out, _, debug = _retrieve(model, [0])
    expected = float(torch.dot(weights, RHO)) * 2.0  # scale 1.0 * rho * ctrl[2]
    assert out[0, 2].item() == pytest.approx(expected, rel=1e-5)
    torch.testing.assert_close(out[0, :2], base[0, :2])
    assert debug["target_self_knockdown_rho"] == pytest.approx(float(torch.dot(weights, RHO)), rel=1e-5)
    out[0, 2].backward()
    assert model.ta_self_scale.grad is not None and model.ta_self_scale.grad.abs().item() > 0


def test_unmeasured_query_target_is_left_unchanged():
    model = _model()
    base, _, _ = _retrieve(model, [3])
    model.enable_target_self_knockdown(pert_gene_expr_idx=EXPR_IDX, bank_self_rho=RHO, ctrl_mean=CTRL)
    out, _, debug = _retrieve(model, [3])
    torch.testing.assert_close(out, base)
    assert "target_self_knockdown_rho" not in debug


def test_self_excluded_bank_row_gets_zero_weight_in_rho():
    model = _model()
    model.enable_target_self_knockdown(pert_gene_expr_idx=EXPR_IDX, bank_self_rho=RHO, ctrl_mean=CTRL)
    _, weights, _, _ = model._source_components(torch.zeros(1, 3), GENE_EMBS, [1])
    valid = torch.tensor([False, True, True])  # query is bank row 0 (leave-one-out)
    model._retrieve_delta_prior(
        gene_embs=GENE_EMBS, query_gene_pert_idx=[1], bank_gene_pert_idx=BANK_IDX, bank_deltas=BANK_DELTAS,
        source_weights=weights, bank_gene_pert_mask=BANK_MASK, bank_valid_mask=valid,
    )
    assert model._last_full_bank_weights[0].item() == 0.0


def test_target_align_bank_removes_self_spike_and_returns_rho():
    conds = ["A+ctrl", "B+ctrl", "C+ctrl", "X+ctrl"]
    gene_to_idx = {"A": 0, "B": 1, "C": 2}  # X unmeasured
    deltas = torch.tensor([[-0.9, 0.1, 0.2], [0.3, -0.5, 0.1], [0.0, 0.2, -0.4], [0.1, 0.1, 0.1]])
    ctrl = torch.tensor([1.0, 0.5, 2.0])
    out, rho, meta = target_align_bank_deltas(deltas, conds, gene_to_idx, ctrl)
    assert meta["num_aligned_rows"] == 3 and meta["num_bank_rows"] == 4
    assert out[0, 0].item() == pytest.approx((0.3 + 0.0 + 0.1) / 3)
    assert out[1, 1].item() == pytest.approx((0.1 + 0.2 + 0.1) / 3)
    torch.testing.assert_close(out[3], deltas[3])
    torch.testing.assert_close(rho[:3], torch.tensor([-0.9, -1.0, -0.2]))
    assert rho[3].item() == pytest.approx(-0.9)  # median fill
    torch.testing.assert_close(deltas[0, 0], torch.tensor(-0.9))  # input not modified


def test_factory_rejects_self_knockdown_without_aligned_bank():
    artifacts = SimpleNamespace(modules={"model": object()}, gene_embs_list=[torch.randn(5, 4)],
                                bank_self_rho=None, pert_gene_expr_idx=None, train_ctrl_mean=None)
    with pytest.raises(ValueError, match="target_aligned_bank"):
        build_ot_gene_pert_model(
            artifacts, target_self_knockdown=True, n_genes=3, ablation_model=None,
            model_type="retrieval_composed_delta_entmax", hidden_dim=8, latent_dim=5, noise_dim=0,
            low_rank=2, lora_rank=2, dropout=0.0, retrieval_mode="entmax",
        )
