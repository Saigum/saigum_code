"""C0-TA vs competitor models on Adamson, Replogle K562, Replogle RPE1.
Competitor rows: final_resultset/complete_metrics_table.md (fold means), with TxPert DE metrics
from the 2026-09-18 recompute (AGENTS.md / txpert_metric_updates.csv) and scLAMBDA DE metrics
from sclambda_de_metrics.json. C0 / C0-TA: native main.py scores. TAR: fast-harness (provisional)."""
import json, re, sys
from pathlib import Path
import numpy as np
D = Path("/scratch/saigum/DistributedscNOT")
FR = D / "final_resultset"
COLS = ["dpcc_de", "de_mse", "pcc_de", "flip_de", "mse", "dpcc", "w2", "sinkhorn"]
MD_COL = {"MSE ↓": "mse", "DE MSE ↓": "de_mse", "DE PCC ↑": "pcc_de", "Delta PCC ↑": "dpcc", "DE delta PCC ↑": "dpcc_de",
          "DE direction-flip percentage ↓": "flip_de", "Wasserstein-2 distance ↓": "w2", "Sinkhorn distance ↓": "sinkhorn"}
DSNAME = {"Adamson": "adamson", "Replogle K562 Essential": "replogle_k562_essential", "Replogle RPE1 Essential": "replogle_rpe1_essential"}
KEEP = {"OTGenePert", "GEARS", "TxPert", "TxPert-native", "scLAMBDA", "State", "PT-RAG"}
rows = {}  # (ds, model) -> dict

def num(s):
    s = s.replace("*", "").strip()
    if s in ("--", ""): return None
    return float(s.split("±")[0].strip())

lines = (FR / "complete_metrics_table.md").read_text().splitlines()
hdr = None
for l in lines:
    if l.startswith("| Dataset |"): hdr = [c.strip() for c in l.strip("|").split("|")]; continue
    if hdr and l.startswith("| ") and not l.startswith("| ---"):
        c = [x.strip() for x in l.strip("|").split("|")]
        ds, model = DSNAME.get(c[0]), c[1]
        if ds and model in KEEP:
            r = {MD_COL[h]: num(v) for h, v in zip(hdr, c) if h in MD_COL}
            r["folds"] = c[2]; r["scope"] = "own pipeline"
            rows[(ds, "TxPert" if model == "TxPert-native" else model)] = r
# TxPert recomputed DE (all held-out conditions with saved predictions; AGENTS.md table)
TX = {"adamson": (0.009996, 0.310039, 23.914284, 0.958279, 0.745276, 0.138860),
      "replogle_rpe1_essential": (0.010205, 0.104932, 29.020413, 0.729173, 0.681574, 0.184036),
      "replogle_k562_essential": (0.005299, 0.114176, 29.544217, 0.930550, 0.641849, 0.206268)}
for ds, (mse, de_mse, w2, pcc_de, dpcc_de, flip_de) in TX.items():
    rows[(ds, "TxPert")].update(mse=mse, de_mse=de_mse, w2=w2, pcc_de=pcc_de, dpcc_de=dpcc_de, flip_de=flip_de,
                                scope="all held-out (recomputed)")
sd = json.load(open(FR / "sclambda_de_metrics.json"))["dataset_summaries"]
for s in sd:
    r = rows[(s["dataset"], "scLAMBDA")]
    r.update(de_mse=s["test/de_mse_mean"], pcc_de=s["test/pseudo_bulked_pcc_de_mean"], dpcc_de=s["test/pseudo_bulked_delta_pcc_de_mean"],
             scope="all held-out (DE recomputed)")
MK = {"dpcc_de": "test/pseudo_bulked_delta_pcc_de", "de_mse": "test/de_mse", "pcc_de": "test/pseudo_bulked_pcc_de",
      "flip_de": "test/singflip_percentage_de", "mse": "test/mse", "dpcc": "test/pseudo_bulked_delta_pcc",
      "w2": "test/wass2_dist", "sinkhorn": "test/sinkhorn_dist"}
c0 = json.load(open(D / "benchmark_runs/fast_retrieval_lab_20260928/c0_folds.json"))
for ds in DSNAME.values():
    fs = [c0[f"{ds}_{k}"] for k in range(5) if f"{ds}_{k}" in c0]
    rows[(ds, "C0 (ours)")] = {c: (np.mean([f[MK[c]] for f in fs if MK[c] in f]) if any(MK[c] in f for f in fs) else None) for c in COLS} | {"folds": f"{len(fs)}", "scope": "measured targets"}
    ms = [json.load(open(p)) for k in range(5) if (p := D / f"benchmark_runs/c0_target_aligned_20260928/runs/{ds}/c0_target_aligned/fold_{k}/ot_gene_pert_metrics.json").exists()]
    rows[(ds, "C0-TA (ours)")] = {c: np.mean([m[MK[c]] for m in ms]) for c in COLS} | {"folds": f"{len(ms)}", "scope": "measured targets"}
tar = {t["dataset"]: t for t in json.load(open(FR / "tar_fused/tar_metrics.json"))["tar_summary"]}
for ds, t in tar.items():
    if ds in DSNAME.values():
        rows[(ds, "TAR (ours, provisional)")] = {c: t.get(MK[c] + "_mean") for c in COLS} | {"folds": str(t["num_completed_folds"]), "scope": "measured targets, fast harness"}

HIGH = {"dpcc_de", "pcc_de", "dpcc"}
out = ["# C0-TA vs competitors (fold means)", "",
       "Bold = best per column within a dataset. `–` = not reported. Scope differs by row (see column); "
       "see the matched-condition table for an apples-to-apples comparison.", ""]
order = ["C0-TA (ours)", "C0 (ours)", "TAR (ours, provisional)", "TxPert", "scLAMBDA", "GEARS", "OTGenePert", "State", "PT-RAG"]
for ds in DSNAME.values():
    out += [f"## {ds}", "", "| Model | Folds | DE-Δ-PCC ↑ | DE-MSE ↓ | PCC-DE ↑ | DE flip ↓ | MSE ↓ | Δ-PCC ↑ | W2 ↓ | Sinkhorn ↓ | Scope |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    present = [m for m in order if (ds, m) in rows]
    best = {}
    for c in COLS:
        v = [(rows[(ds, m)].get(c), m) for m in present if rows[(ds, m)].get(c) is not None]
        if v: best[c] = (max if c in HIGH else min)(v)[1]
    for m in present:
        r = rows[(ds, m)]
        cells = []
        for c in COLS:
            v = r.get(c)
            s = "–" if v is None else (f"{v:.0f}" if c == "sinkhorn" else f"{v:.2f}" if c == "w2" else f"{v:.4f}" if c == "mse" else f"{v:.3f}")
            cells.append(f"**{s}**" if best.get(c) == m and v is not None else s)
        out.append(f"| {m} | {r['folds']} | " + " | ".join(cells) + f" | {r['scope']} |")
    out.append("")
text = "\n".join(out)
print(text)
if len(sys.argv) > 1: Path(sys.argv[1]).write_text(text + "\n")
