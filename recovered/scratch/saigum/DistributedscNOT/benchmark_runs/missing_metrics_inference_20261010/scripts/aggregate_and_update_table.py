# RECOVERED from transcript /home2/saigum/.claude/projects/-scratch-saigum-DistributedscNOT/03a0c672-5b10-4e09-9985-8d32a9784ae4.jsonl at 2026-10-10T12:43:46.621Z; original path /scratch/saigum/DistributedscNOT/benchmark_runs/missing_metrics_inference_20261010/scripts/aggregate_and_update_table.py on gnode071; history replayed in order: Write@2026-10-10T12:43:46.621Z; python-patch@2026-10-10T12:43:54.668Z; sed-i@2026-10-10T13:37:53.333Z; python-patch@2026-10-10T13:38:04.752Z; python-patch@2026-10-10T13:38:12.608Z; python-patch@2026-10-10T13:38:28.635Z; python-patch@2026-10-10T13:38:35.765Z; may differ from final version if later edited outside the transcripts. 8 lines spot-checked against gnode071 rg output in Codex session 2026-10-16 (all match)
"""Aggregate the inference-only gap fills and write them into ~/comparison_full.tex.

Only cells currently shown as "--" are filled, except the Norman TxPert column, which is
replaced wholesale (old split -> new split), and the new Norman OTGenePert column.
Every value = mean ± np.std over the 5 folds. Writes out/new_cells.json (provenance) and
backs up the table to out/comparison_full.before_20261010.tex.
"""
import json
import math
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
BR = ROOT.parent
import os
TEX = Path(os.environ.get("TEX", Path.home() / "comparison_full.tex"))
DS3 = ["adamson", "replogle_k562_essential", "replogle_rpe1_essential"]
DEG = ["overlap", "accuracy", "precision", "recall", "f1", "jaccard"]
ROW = {"mse": "MSE", "de_mse": "DE MSE", "pval": "Average $p$-value", "pcc": "PCC", "pcc_de": "DE PCC",
       "dpcc": "$\\Delta$PCC", "dpcc_de": "DE $\\Delta$PCC", "flip": "Sign-flip fraction",
       "flip_de": "DE sign-flip fraction", "w2": "Wasserstein-2", "emd": "EMD", "sinkhorn": "Sinkhorn",
       "sw": "Sliced Wasserstein", "mmd": "MMD",
       **{f"deg_{m}": f"DEG {'F1' if m == 'f1' else 'Jaccard' if m == 'jaccard' else m}" for m in DEG}}
KEYMAP = {"test/mse": "mse", "test/de_mse": "de_mse", "test/avg_pvalue": "pval", "test/pseudo_bulked_pcc": "pcc",
          "test/pseudo_bulked_pcc_de": "pcc_de", "test/pseudo_bulked_delta_pcc": "dpcc",
          "test/pseudo_bulked_delta_pcc_de": "dpcc_de", "test/signflip_percentage": "flip",
          "test/singflip_percentage_de": "flip_de", "test/wass2_dist": "w2", "test/emd_dist": "emd",
          "test/sinkhorn_dist": "sinkhorn", "test/sliced_wasserstein_dist": "sw", "test/mmd": "mmd",
          **{f"test/deg_{m}": f"deg_{m}" for m in DEG}}


def J(p):
    return json.load(open(p))


def sci(x):
    e = int(math.floor(math.log10(abs(x))))
    return f"{x / 10 ** e:.2f}\\times10^{{{e}}}"


def fmt_mean(x):
    a = abs(x)
    if a >= 1e4:
        return sci(x)
    if a >= 10:
        return f"{x:.2f}" if a < 1000 else f"{x:.1f}"
    if a >= 1:
        return f"{x:.{2 - int(math.floor(math.log10(a)))}f}"
    if a >= 0.01:
        return f"{x:.3f}"
    return f"{x:.4f}"


def fmt_sd(s):
    if s == 0:
        return "0"
    if s < 1e-4:
        return sci(s)
    if s < 0.01:
        return f"{s:.4f}"
    if s < 1:
        return f"{s:.3f}"
    if s < 100:
        return f"{s:.2f}"
    return f"{s:.1f}"


def cell(vals):
    v = np.asarray(vals, dtype=float)
    assert len(v) == 5 and np.all(np.isfinite(v)), vals
    return f"${fmt_mean(v.mean())}\\pm{fmt_sd(v.std())}$"


new = {}  # (dataset, model) -> {metric: [5 fold values]}
src = {}


def put(ds, model, metric, vals, source):
    new.setdefault((ds, model), {})[metric] = list(map(float, vals))
    src[f"{ds}|{model}|{metric}"] = source


def from_jsons(ds, model, paths, keymap=KEYMAP, only=None, source=None):
    rows = [J(p) for p in paths]
    for k, m in keymap.items():
        if (only is None or m in only) and all(k in r for r in rows):
            put(ds, model, m, [r[k] for r in rows], source or str(paths[0]).replace("fold_0", "fold_k").replace("fold0", "foldk"))


# ---------------- Adamson / K562 / RPE1 ----------------
tmm = {}
for f in (ROOT / "out/tar").glob("tar_mean_metrics_*.json"):
    tmm.update(J(f))
for ds in DS3:
    # TAR: PCC from deterministic predicted means (the construction that reproduces the table's TAR column)
    put(ds, "TAR", "pcc", [tmm[f"{ds}_fold{k}"]["test/pseudo_bulked_pcc"] for k in range(5)],
        "out/tar/tar_mean_metrics_*.json (ctrl mean + delta, TxPert convention)")
    # TAR: W2/EMD need cells -> shrink0.3 generator (same as Norman TAR column)
    rows = [J(BR / f"tar_missing_metrics_20261010/out/{ds}_fold{k}.json")["shrink0.3"] for k in range(5)]
    for k, m in (("test/wass2_dist", "w2"), ("test/emd_dist", "emd")):
        put(ds, "TAR", m, [r[k] for r in rows], "tar_missing_metrics_20261010/out (shrink0.3 cells, TxPert convention)")
    from_jsons(ds, "TAR", [ROOT / f"out/tar/{ds}_fold{k}_mean.json" for k in range(5)], only={f"deg_{m}" for m in DEG})
    from_jsons(ds, "C0-TA", [ROOT / f"out/c0ta/{ds}/fold_{k}/deg_mean_based.json" for k in range(5)], only={f"deg_{m}" for m in DEG})
    sl = J(BR / "sclambda_inference_20261010/out/summary.json")["summary"][ds]
    put(ds, "scLAMBDA", "flip_de", sl["signflip_de"]["per_fold"], "sclambda_inference_20261010/out/summary.json")
    for m in DEG:
        put(ds, "scLAMBDA", f"deg_{m}", sl[f"deg_{m}"]["per_fold"], "sclambda_inference_20261010/out/summary.json")
from_jsons("adamson", "OTGenePert", [ROOT / f"out/otgenepert/adamson/fold_{k}/deg_mean_based_v2.json" for k in range(5)],
           only={f"deg_{m}" for m in DEG})
from_jsons("adamson", "TxPert", [ROOT / f"out/txpert/adamson/fold_{k}/metrics.json" for k in range(5)],
           only={f"deg_{m}" for m in DEG})

# ---------------- Norman (new split) ----------------
N = "norman"
from_jsons(N, "TAR", [ROOT / f"out/tar/norman_fold{k}_shrink0.3.json" for k in range(5)], only={f"deg_{m}" for m in DEG})
from_jsons(N, "C0-TA", [ROOT / f"out/c0ta/norman/fold_{k}/deg_mean_based_v2.json" for k in range(5)], only={f"deg_{m}" for m in DEG})
from_jsons(N, "GEARS", [ROOT / f"out/gears/norman/fold_{k}.json" for k in range(5)], only={f"deg_{m}" for m in DEG})
G = BR / "gears_norman_newsplit_inference_20261010/inputs/runs/norman/gears"
gd = [pd.read_csv(G / f"fold_{k}/per_pert_deeper_metrics.csv") for k in range(5)]
put(N, "GEARS", "flip", [1 - d["frac_correct_direction_all"].mean() for d in gd], "gears .../fold_k/per_pert_deeper_metrics.csv: 1 - frac_correct_direction_all")
put(N, "GEARS", "flip_de", [1 - d["frac_correct_direction_20"].mean() for d in gd], "gears .../fold_k/per_pert_deeper_metrics.csv: 1 - frac_correct_direction_20")
T = BR / "txpert_norman_newsplit_eval_20261010"
from_jsons(N, "TxPert", [T / f"sensitivity_de_xctrl_pref/runs/norman/txpert/fold_{k}/ot_gene_pert_metrics.json" for k in range(5)],
           only={"mse", "de_mse", "pval", "pcc", "pcc_de", "dpcc", "dpcc_de", "flip", "flip_de", "w2", "emd", "sinkhorn", "sw", "mmd"})
for m in DEG:
    put(N, "TxPert", f"deg_{m}", [J(T / f"deg_mean/fold_{k}/metrics.json")["aggregate"][f"test/deg_{m}"] for k in range(5)],
        str(T / "deg_mean/fold_k/metrics.json"))
O = ROOT / "out/otgenepert/norman"
from_jsons(N, "OTGenePert", [O / f"fold_{k}/ot_gene_pert_metrics.json" for k in range(5)],
           only={"mse", "de_mse", "pcc", "pcc_de", "dpcc", "dpcc_de", "flip", "flip_de", "w2", "emd", "sinkhorn", "sw", "mmd"})
from_jsons(N, "OTGenePert", [O / f"fold_{k}/deg_mean_based_v2.json" for k in range(5)], only={f"deg_{m}" for m in DEG})
ncond = {
    "TxPert": [J(T / f"deg_mean/fold_{k}/metrics.json")["aggregate"]["test/deg_scored_conditions"] for k in range(5)],
    "OTGenePert": [J(O / f"fold_{k}/deg_mean_based_v2.json")["n_conditions"] for k in range(5)],
    "GEARS": [J(ROOT / f"out/gears/norman/fold_{k}.json")["n_conditions"] for k in range(5)],
}

# ---------------- write table ----------------
tex = TEX.read_text()
shutil.copy(TEX, ROOT / "out/comparison_full.before_20261010.tex")
blocks = re.split(r"(?=\\begin\{table\})", tex)
filled, replaced = [], []


def split_row(line):
    body = line.rstrip()
    assert body.endswith("\\\\"), line
    return [c.strip() for c in body[:-2].split(" & ")]


for bi, b in enumerate(blocks):
    cap = re.search(r"\\caption\{([^}]*)", b)
    if not cap:
        continue
    c = cap.group(1)
    ds = "adamson" if c.startswith("Adamson") else "replogle_k562_essential" if "K562" in c else \
        "replogle_rpe1_essential" if "RPE1" in c else "norman" if c.startswith("Norman") else None
    if ds is None:
        continue
    lines = b.split("\n")
    hdr_i = next(i for i, l in enumerate(lines) if l.startswith("Metric &"))
    cols = split_row(lines[hdr_i])[1:]
    if ds == "norman" and "OTGenePert" not in cols:
        cols.append("OTGenePert")
        lines[hdr_i] = lines[hdr_i].rstrip()[:-2].rstrip() + " & OTGenePert \\\\"
        b_tab = [i for i, l in enumerate(lines) if l.startswith("\\begin{tabular}")][0]
        lines[b_tab] = lines[b_tab].replace("{lrrrrrr}", "{lrrrrrrr}")
        for i, l in enumerate(lines):
            if l.startswith("\\multicolumn{7}"):
                lines[i] = l.replace("\\multicolumn{7}", "\\multicolumn{8}")
            elif " & " in l and i != hdr_i and l.rstrip().endswith("\\\\"):
                lines[i] = l.rstrip()[:-2].rstrip() + " & -- \\\\"
    for i, l in enumerate(lines):
        if " & " not in l or i == hdr_i:
            continue
        cells = split_row(l)
        label = re.sub(r"\s*\$\\(up|down)arrow\$", "", cells[0]).strip()
        if label == "Folds" and ds == "norman":
            cells[1 + cols.index("OTGenePert")] = "5"
        if label == "Test conditions per fold" and ds == "norman":
            for m, v in ncond.items():
                cells[1 + cols.index(m)] = f"{min(v)}--{max(v)}"
        metric = next((k for k, v in ROW.items() if v == label), None)
        if metric is None:
            lines[i] = " & ".join(cells) + " \\\\"
            continue
        for (d, model), mets in new.items():
            if d != ds or metric not in mets or model not in cols:
                continue
            j = 1 + cols.index(model)
            val = cell(mets[metric])
            if cells[j] == "--":
                cells[j] = val
                filled.append(f"{ds}|{model}|{metric}")
            elif (ds, model) in (("norman", "TxPert"), ("norman", "OTGenePert")):
                replaced.append(f"{ds}|{model}|{metric}: {cells[j]} -> {val}")
                cells[j] = val
            else:
                print("NOT OVERWRITING existing", ds, model, metric, cells[j], "new", val)
        lines[i] = " & ".join(cells) + " \\\\"
    blocks[bi] = "\n".join(lines)

TEX.write_text("".join(blocks))
json.dump({"filled": filled, "replaced_norman_txpert_otgenepert": replaced, "sources": src,
           "per_fold": {f"{d}|{m}": v for (d, m), v in new.items()}}, open(ROOT / "out/new_cells.json", "w"), indent=1)
print("filled", len(filled)); print("\n".join(sorted(filled)))
print("replaced", len(replaced))
