"""Four-way paired comparison (C0, C0-TA, TAR, TxPert) under TxPert scoring
conventions, on the per-fold intersection of scored conditions.
Fold means over the intersection, then mean over available folds."""
import csv, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
L = Path(__file__).resolve().parent
KEYS = ["dpcc_de", "de_mse", "pcc_de", "flip_de", "mse", "dpcc"]
HIGHER = {"dpcc_de", "pcc_de", "dpcc"}
C0 = "retrieval_composed_delta_entmax_retrieval_pretrain_deweighted_v2"

def percond_rescore(alias, ds, k):
    f = L / "c0_rescore" / alias / ds / f"fold_{k}" / "txpert_convention_percond.json"
    return {r["condition"]: r for r in json.load(open(f))} if f.exists() else None

def fold_dist(alias, ds, k):
    f = L / "c0_rescore" / alias / ds / f"fold_{k}" / "txpert_convention_metrics.json"
    if not f.exists(): return None
    m = json.load(open(f)); return m["test/wass2_dist"], m["test/sinkhorn_dist"], m["test/n_scored_conditions"]

for ds in sys.argv[1:]:
    tx = defaultdict(dict)
    for r in csv.DictReader(open(L / "txpert_percond" / f"{ds}.csv")):
        tx[int(r["fold"])][r["condition"]] = {k: float(r[k]) for k in KEYS} | {"measured": r["target_measured"] == "True"}
    res = defaultdict(lambda: defaultdict(list)); folds = []; ns = []
    for k in range(5):
        a, b = percond_rescore(C0, ds, k), percond_rescore("c0_target_aligned", ds, k)
        tp = L / "preds" / "tar_base" / f"{ds}_fold{k}.npz"
        if a is None or b is None or not tp.exists(): continue
        z = np.load(tp, allow_pickle=True)
        if "test_all_conds" not in z: continue
        tar = {c: {kk: (float(z[f"test_all_per_{kk}"][i]) if f"test_all_per_{kk}" in z else np.nan) for kk in KEYS} for i, c in enumerate(z["test_all_conds"])}
        common = sorted(set(a) & set(b) & set(tar) & set(tx[k]))
        folds.append(k)
        for sub, sel in (("all", lambda c: True), ("measured", lambda c: tx[k][c]["measured"]), ("unmeasured", lambda c: not tx[k][c]["measured"])):
            cs = [c for c in common if sel(c)]
            if not cs: continue
            ns.append((k, sub, len(cs)))
            for name, src in (("C0", a), ("C0-TA", b), ("TAR", tar), ("TxPert", tx[k])):
                res[sub][name].append({kk: np.mean([src[c][kk] for c in cs]) for kk in KEYS})
    print(f"\n#### {ds}: folds {folds}; paired n per fold/subset {ns}")
    for sub in ("all", "measured", "unmeasured"):
        if sub not in res: continue
        print(f"-- {sub}")
        print(f"{'model':8s} " + " ".join(f"{k:>9s}" for k in KEYS))
        for name in ("C0", "C0-TA", "TAR", "TxPert"):
            rows = res[sub][name]
            print(f"{name:8s} " + " ".join(f"{np.mean([r[k] for r in rows]):9.4f}" for k in KEYS)
                  + "   per-fold dpcc_de " + " ".join(f"{r['dpcc_de']:.3f}" for r in rows))
    for name, alias in (("C0", C0), ("C0-TA", "c0_target_aligned")):
        d = [fold_dist(alias, ds, k) for k in folds]
        print(f"{name} W2/Sinkhorn (all scored, folds {folds}): W2 {np.mean([x[0] for x in d]):.3f}  Sinkhorn {np.mean([x[1] for x in d]):.1f}  n_scored {[x[2] for x in d]}")
