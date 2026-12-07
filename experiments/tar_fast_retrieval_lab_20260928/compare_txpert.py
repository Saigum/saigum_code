"""Paired TAR vs TxPert comparison on identical held-out conditions.

Both sides use the TxPert-recomputation conventions (raw h5ad, all control
cells, evaluator DE-20). Per-condition rows are joined on (fold, condition);
fold means are taken over the intersection, then summarized over folds.
"""
import argparse
import csv
from collections import defaultdict

import numpy as np

from lab import ROOT

KEYS = ["mse", "de_mse", "dpcc", "dpcc_de", "pcc_de", "flip_de"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--tag", default="tar_base")
    p.add_argument("--folds", default="0,1,2,3,4")
    a = p.parse_args()
    tx = defaultdict(dict)
    for r in csv.DictReader(open(ROOT / "txpert_percond" / f"{a.dataset}.csv")):
        tx[int(r["fold"])][r["condition"]] = r
    rows = []
    for fold in [int(f) for f in a.folds.split(",")]:
        z = np.load(ROOT / "preds" / a.tag / f"{a.dataset}_fold{fold}.npz", allow_pickle=True)
        conds = list(z["test_all_conds"])
        for i, c in enumerate(conds):
            if c not in tx[fold]:
                continue
            t = tx[fold][c]
            rows.append({
                "fold": fold, "condition": c, "measured": t["target_measured"] == "True",
                **{f"tar_{k}": float(z[f"test_all_per_{k}"][i]) for k in KEYS},
                **{f"tx_{k}": float(t[k]) for k in KEYS},
            })
    print(f"== {a.dataset} tag={a.tag}: {len(rows)} paired conditions")
    for subset, sel in (("all", lambda r: True), ("measured", lambda r: r["measured"]), ("unmeasured", lambda r: not r["measured"])):
        R = [r for r in rows if sel(r)]
        if not R:
            continue
        folds = sorted({r["fold"] for r in R})
        line = [f"{subset:10s} n={len(R):4d}"]
        for k in KEYS:
            tar = [np.mean([r[f"tar_{k}"] for r in R if r["fold"] == f]) for f in folds]
            txp = [np.mean([r[f"tx_{k}"] for r in R if r["fold"] == f]) for f in folds]
            d = np.array(tar) - np.array(txp)
            line.append(f"{k}: TAR {np.mean(tar):.4f}±{np.std(tar):.4f} TxP {np.mean(txp):.4f}±{np.std(txp):.4f} Δ {d.mean():+.4f} (fold wins {int(((d > 0) if k in ('dpcc', 'dpcc_de', 'pcc_de') else (d < 0)).sum())}/{len(d)})")
        print("\n   ".join(line))
    with open(ROOT / "preds" / a.tag / f"{a.dataset}_vs_txpert_percond.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
