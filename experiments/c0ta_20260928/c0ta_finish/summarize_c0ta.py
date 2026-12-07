"""Collect C0-TA scores into tables: native main.py scores (measured-target subset)
and TxPert-convention rescoring (all embeddable held-out perturbations), plus C0 rescored
for reference. Writes CSV (per fold + mean/std) and a markdown summary to OUT."""
import csv, json, sys
from pathlib import Path
import numpy as np
B = Path("/scratch/saigum/DistributedscNOT/benchmark_runs")
RUNS = B / "c0_target_aligned_20260928/runs"
RS = B / "fast_retrieval_lab_20260928/c0_rescore"
C0 = "retrieval_composed_delta_entmax_retrieval_pretrain_deweighted_v2"
OUT = Path(sys.argv[1])
DS = ["adamson", "replogle_k562_essential", "replogle_rpe1_essential"]
K = ["test/pseudo_bulked_delta_pcc_de", "test/de_mse", "test/pseudo_bulked_pcc_de", "test/singflip_percentage_de",
     "test/mse", "test/pseudo_bulked_delta_pcc", "test/signflip_percentage", "test/wass2_dist", "test/sinkhorn_dist"]

def table(name, path_fn, extra=()):
    rows, md = [], [f"\n## {name}\n", "| dataset | folds | " + " | ".join(k.split('/')[-1] for k in K + list(extra)) + " |",
                    "|---|---|" + "---|" * (len(K) + len(extra))]
    for ds in DS:
        got = []
        for k in range(5):
            f = path_fn(ds, k)
            if f.exists():
                m = json.load(open(f)); got.append(m)
                rows.append({"dataset": ds, "fold": k, **{c: m.get(c) for c in K + list(extra)}})
        if got:
            cells = []
            for c in K + list(extra):
                v = np.array([g[c] for g in got if isinstance(g.get(c), (int, float))], float)
                cells.append(f"{v.mean():.4f} ± {v.std():.4f}" if v.size else "–")
            md.append(f"| {ds} | {len(got)}/5 | " + " | ".join(cells) + " |")
        else:
            md.append(f"| {ds} | 0/5 | " + " | ".join("MISSING" for _ in K + list(extra)) + " |")
    with open(OUT / f"{name}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["dataset", "fold"] + K + list(extra)); w.writeheader(); w.writerows(rows)
    return md

OUT.mkdir(parents=True, exist_ok=True)
md = ["# C0-TA (C0 + target-aligned bank + retrieved self-knockdown) results",
      "mean ± std over available folds (population std). Lower better: mse, de_mse, flips, W2, Sinkhorn."]
md += table("c0ta_native_scores", lambda ds, k: RUNS / ds / "c0_target_aligned" / f"fold_{k}" / "ot_gene_pert_metrics.json",
            extra=("test/deg_scored_conditions",))
md += table("c0ta_txpert_convention_rescored", lambda ds, k: RS / "c0_target_aligned" / ds / f"fold_{k}" / "txpert_convention_metrics.json",
            extra=("test/n_scored_conditions", "test/n_heldout_conditions"))
md += table("c0_txpert_convention_rescored_reference", lambda ds, k: RS / C0 / ds / f"fold_{k}" / "txpert_convention_metrics.json",
            extra=("test/n_scored_conditions", "test/n_heldout_conditions"))
(OUT / "SUMMARY.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
