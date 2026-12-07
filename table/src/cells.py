"""Build table cells (mean ± population SD over folds) in the style of ~/comparison_full.tex."""
import json
import math

import numpy as np
import pandas as pd

ROWS = [  # table row label prefix -> metric key (None = not reported by the run)
    ("MSE $", "test/mse"),
    ("DE MSE $", "test/de_mse"),
    ("Average $p$-value", None),
    ("PCC $", "test/pseudo_bulked_pcc"),
    ("DE PCC $", "test/pseudo_bulked_pcc_de"),
    ("$\\Delta$PCC $", "test/pseudo_bulked_delta_pcc"),
    ("DE $\\Delta$PCC $", "test/pseudo_bulked_delta_pcc_de"),
    ("Sign-flip fraction $", "test/signflip_percentage"),
    ("DE sign-flip fraction $", "test/singflip_percentage_de"),
    ("Wasserstein-2 $", "test/wass2_dist"),
    ("EMD $", "test/emd_dist"),
    ("Sinkhorn $", "test/sinkhorn_dist"),
    ("Sliced Wasserstein $", "test/sliced_wasserstein_dist"),
    ("MMD $", "test/mmd"),
    ("DEG overlap $", "test/deg_overlap"),
    ("DEG accuracy $", "test/deg_accuracy"),
    ("DEG precision $", "test/deg_precision"),
    ("DEG recall $", "test/deg_recall"),
    ("DEG F1 $", "test/deg_f1"),
    ("DEG Jaccard $", "test/deg_jaccard"),
]


def _sci(x):
    e = int(math.floor(math.log10(abs(x))))
    m = x / 10**e
    if round(m, 2) >= 10:
        m, e = m / 10, e + 1
    return f"{m:.2f}\\times10^{{{e}}}"


def _dec(x):
    a = abs(x)
    if a >= 100:
        return f"{x:.1f}"
    if a >= 1:
        return f"{x:.2f}"
    if a >= 0.01:
        return f"{x:.3f}"
    return f"{x:.4f}"


def fmt_mean(x):
    return _sci(x) if abs(x) >= 1e4 else _dec(x)


def fmt_sd(x):
    if x == 0:
        return "0"
    return _sci(x) if abs(x) < 1e-4 else _dec(x)


def cell(values):
    v = np.asarray(values, float)
    return f"${fmt_mean(v.mean())}\\pm{fmt_sd(v.std())}$"


def column(fold_metrics, blank=()):
    """fold_metrics: list of per-fold dicts. Returns {row_prefix: cell}."""
    out = {}
    for label, key in ROWS:
        if key is None or key in blank or any(m.get(key) is None for m in fold_metrics):
            out[label] = "--"
        else:
            out[label] = cell([m[key] for m in fold_metrics])
    return out


DS = ["replogle_k562_essential", "replogle_rpe1_essential"]
STATE_REF = "/scratch/finish/reference/state_replogle_results/runs/{ds}/fold_{k}/state/metrics/metrics.json"
PTRAG = "/scratch/saigum_2/runs/ptrag_replogle_20261014/results/runs/{ds}/fold_{k}/ptrag/metrics/metrics.json"
OTGP = "/scratch/saigum_2/runs/otgenepert_replogle_20261014/infer/otgenepert/{ds}/fold_{k}/"
NORMAN = "/scratch/finish/3_norman_w2emd_state_ptrag/copied_from_gnode074/runs/norman/fold_{k}/{m}/metrics/per_condition.csv"


def load_json(p):
    return json.load(open(p))


def state_ref(ds):
    return [load_json(STATE_REF.format(ds=ds, k=k)) for k in range(5)]


def ptrag(ds):
    return [load_json(PTRAG.format(ds=ds, k=k)) for k in range(5)]


def otgp(ds):
    out = []
    for k in range(5):
        d = OTGP.format(ds=ds, k=k)
        m = load_json(d + "txpert_convention_metrics.json")
        deg = load_json(d + "deg_mean_based.json")
        m.update({x: y for x, y in deg.items() if x.startswith("test/deg_")})
        m["_n_deg"] = deg["n_conditions"]
        m["_split"] = deg["split"]
        out.append(m)
    return out


def norman_w2emd(model, folds):
    rows = [pd.read_csv(NORMAN.format(k=k, m=model)) for k in folds]
    assert all(len(r) == 21 for r in rows)
    return [{"test/wass2_dist": r["test/wass2_dist"].mean(), "test/emd_dist": r["test/emd_dist"].mean()} for r in rows]
