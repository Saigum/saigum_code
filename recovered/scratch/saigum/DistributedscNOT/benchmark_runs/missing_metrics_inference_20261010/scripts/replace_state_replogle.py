# RECOVERED from transcript /home2/saigum/.claude/projects/-scratch-saigum-DistributedscNOT/03a0c672-5b10-4e09-9985-8d32a9784ae4.jsonl at 2026-10-12T04:21:06.271Z; original path /scratch/saigum/DistributedscNOT/benchmark_runs/missing_metrics_inference_20261010/scripts/replace_state_replogle.py on gnode071; history replayed in order: Write@2026-10-12T04:21:06.271Z; python-patch@2026-10-12T04:21:28.726Z; may differ from final version if later edited outside the transcripts. 
"""Replace the State column of the K562/RPE1 tables with the 2026-10-11 retrain.

Source: /scratch/saigum_2/runs/state_replogle_20261010 (run_state_replogle_array.sbatch,
canonical five-fold splits, 6000 steps, compute_ptrag_metrics.py: TxPert-convention top-20
DE, mean-based DEG, exact all-cell W2/EMD). Every State cell in those two tables is
replaced so the column comes from one run; the average p-value was not computed by that
run (pvalue_skipped) and is set to "--". MMD is also set to "--": the retrain computes it over
all cells, and the sample-size-biased MMD estimator is not comparable with the bounded-sample
MMD of the other columns (W2/EMD/Sinkhorn/sliced W agree across the two protocols). Writes out/state_replogle_cells.json.
"""
import json
import math
import os
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TEX = Path(os.environ.get("TEX", Path.home() / "comparison_full.tex"))
RUNS = Path("/scratch/saigum_2/runs/state_replogle_20261010/results/runs")
DEG = ["overlap", "accuracy", "precision", "recall", "f1", "jaccard"]
ROW = {"test/mse": "MSE", "test/de_mse": "DE MSE", "test/pseudo_bulked_pcc": "PCC",
       "test/pseudo_bulked_pcc_de": "DE PCC", "test/pseudo_bulked_delta_pcc": "$\\Delta$PCC",
       "test/pseudo_bulked_delta_pcc_de": "DE $\\Delta$PCC", "test/signflip_percentage": "Sign-flip fraction",
       "test/singflip_percentage_de": "DE sign-flip fraction", "test/wass2_dist": "Wasserstein-2",
       "test/emd_dist": "EMD", "test/sinkhorn_dist": "Sinkhorn", "test/sliced_wasserstein_dist": "Sliced Wasserstein",
       "test/mmd": "MMD",
       **{f"test/deg_{m}": f"DEG {'F1' if m == 'f1' else 'Jaccard' if m == 'jaccard' else m}" for m in DEG}}
CAPTION = {"replogle_k562_essential": "Replogle K562 Essential", "replogle_rpe1_essential": "Replogle RPE1 Essential"}


# formatting identical to aggregate_and_update_table.py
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


def split_row(line):
    body = line.rstrip()
    assert body.endswith("\\\\"), line
    return [c.strip() for c in body[:-2].split(" & ")]


tex = TEX.read_text()
report = {"source": str(RUNS), "per_fold": {}, "replaced": []}
for ds, cap in CAPTION.items():
    rows = []
    for k in range(5):
        m = json.load(open(RUNS / ds / f"fold_{k}/state/metrics/metrics.json"))
        assert m["dataset"] == ds and int(m["fold"]) == k and m["model"] == "state", (ds, k)
        assert m["test/de_gene_source"] == "rank_genes_groups_cov_all top 20" and m["test/deg_method"].startswith("mean-based")
        assert not m["test/distribution_metrics_approximate"] and m["test/n_de_missing_conditions"] == 0
        rows.append(m)
    vals = {lab: [r[k] for r in rows] for k, lab in ROW.items()}
    vals["Test conditions per fold"] = [r["test/n_test_conditions"] for r in rows]
    report["per_fold"][ds] = {k: [r[k] for r in rows] for k in [*ROW, "test/n_test_conditions"]}

    start = tex.index(f"\\caption{{{cap}")
    end = tex.index("\\end{tabular}", start)
    lines = tex[start:end].split("\n")
    hdr_i = next(i for i, l in enumerate(lines) if l.startswith("Metric &"))
    j = 1 + split_row(lines[hdr_i])[1:].index("State")
    for i, l in enumerate(lines):
        if " & " not in l or i == hdr_i:
            continue
        cells = split_row(l)
        label = re.sub(r"\s*\$\\(up|down)arrow\$", "", cells[0]).strip()
        if label in ("Average $p$-value", "MMD"):
            val = "--"
        elif label in vals:
            v = vals[label]
            val = f"{min(v)}--{max(v)}" if label == "Test conditions per fold" else cell(v)
        else:
            continue
        if cells[j] != val:
            report["replaced"].append(f"{ds}|{label}: {cells[j]} -> {val}")
            cells[j] = val
        lines[i] = " & ".join(cells) + " \\\\"
    tex = tex[:start] + "\n".join(lines) + tex[end:]

TEX.write_text(tex)
json.dump(report, open(ROOT / "out/state_replogle_cells.json", "w"), indent=1)
print("\n".join(report["replaced"]))
print("replaced", len(report["replaced"]))
