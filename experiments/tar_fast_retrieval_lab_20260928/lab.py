"""Fast pseudobulk-level harness for delta-retrieval screening.

Metric functions are numpy ports of utils.MeanAggregatedPseduoBulkMSE,
PseudoBulkDeltaPearson (mean-based), PseudoBulkPearson (mean-based) and
PseudoBulkSignFlipPercentage, evaluated with pred_mean = eval_ctrl_mean + delta.
"""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
DATASETS = ["adamson", "replogle_k562_essential", "replogle_rpe1_essential"]


class Fold:
    def __init__(self, ds, fold):
        z = np.load(CACHE / f"{ds}_fold{fold}.npz", allow_pickle=True)
        self.ds, self.fold = ds, fold
        self.z = z
        self.genes = z["genes"]
        self.gene_idx = {g: i for i, g in enumerate(self.genes)}
        self.pert_genes = list(z["pert_genes"])
        self.pert_idx = {g: i for i, g in enumerate(self.pert_genes)}
        self.bank_conds = list(z["bank_conds"])
        self.bank = z["bank_deltas"]
        self.tr_ctrl = z["tr_ctrl_mean"]
        self.ctrl_sub = z["ctrl_sub"]
        self.embs = {k[4:]: z[k] for k in z.files if k.startswith("emb_")}
        self.bank_genes = [c.split("+")[0] for c in self.bank_conds]
        for split in ("train", "val", "test"):
            conds = list(z[f"{split}_conds"])
            setattr(self, f"{split}_conds", conds)
            setattr(self, f"{split}_genes", [c.split("+")[0] for c in conds])
            setattr(self, f"{split}_means", z[f"{split}_means"])
            setattr(self, f"{split}_de", z[f"{split}_de"])
            setattr(self, f"{split}_ctrl", z[f"{split}_ctrl_mean"])
            setattr(self, f"{split}_ncell", z[f"{split}_ncell"])
        # train eval-side deltas aligned to bank order (for LOO scoring)
        tr_pos = {c: i for i, c in enumerate(self.train_conds)}
        self.bank_eval_rows = np.array([tr_pos.get(c, -1) for c in self.bank_conds])

    def split(self, name):
        return (getattr(self, f"{name}_genes"), getattr(self, f"{name}_means"),
                getattr(self, f"{name}_de"), getattr(self, f"{name}_ctrl"))


def _pearson_rows(a, b):
    a = a - a.mean(-1, keepdims=True)
    b = b - b.mean(-1, keepdims=True)
    den = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    out = np.where(den > 1e-12, (a * b).sum(-1) / np.maximum(den, 1e-12), 0.0)
    return out


def metrics(pred_delta, true_means, de, ctrl):
    """pred_delta: (n, G) predicted delta vs eval control mean."""
    pred = ctrl[None] + pred_delta
    td = true_means - ctrl[None]
    pdl = pred - ctrl[None]
    n = len(pred)
    rows = np.arange(n)[:, None]
    de_ok = de >= 0
    # all DE lists here are fully valid (checked when building the cache)
    assert de_ok.all()
    mse = ((pred - true_means) ** 2).mean(1)
    de_mse = ((pred[rows, de] - true_means[rows, de]) ** 2).mean(1)
    dpcc = _pearson_rows(td, pdl)
    dpcc_de = _pearson_rows(td[rows, de], pdl[rows, de])
    pcc_de = _pearson_rows(true_means[rows, de], pred[rows, de])
    flip = (np.sign(td) != np.sign(pdl))
    flip_de = flip[rows, de].mean(1)
    return {
        "mse": float(mse.mean()), "de_mse": float(de_mse.mean()),
        "dpcc": float(dpcc.mean()), "dpcc_de": float(dpcc_de.mean()),
        "pcc_de": float(pcc_de.mean()), "flip_de": float(flip_de.mean()),
        "flip": float(flip.mean(1).mean()),
        "_per": {"dpcc_de": dpcc_de, "de_mse": de_mse, "dpcc": dpcc, "mse": mse,
                 "pcc_de": pcc_de, "flip_de": flip_de, "flip": flip.mean(1)},
    }


def fmt(m):
    return " ".join(f"{k}={m[k]:.4f}" for k in ("mse", "de_mse", "dpcc", "dpcc_de", "pcc_de", "flip_de"))
