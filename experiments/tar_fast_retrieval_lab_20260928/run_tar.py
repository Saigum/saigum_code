"""Fit TAR on one (dataset, fold) and save val/test predicted deltas.

Outputs preds/<tag>/<dataset>_fold<k>.npz with pipeline-native (measured-
target) conditions and, when the *_all cache exists, all embeddable held-out
conditions under the TxPert evaluation conventions.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from lab import CACHE, ROOT, Fold, metrics
from tar import TAR

CONFIGS = {
    # all similarity sources, entmax-1.5, retrieved target-aligned self term
    "tar_base": dict(agg="entmax", self_mode="retrieved"),
    "tar_soft": dict(agg="soft", self_mode="retrieved"),
    "tar_noself": dict(agg="entmax", self_mode="none"),
    "tar_prf": dict(agg="entmax", self_mode="retrieved", prf=True),
}


def all_sources(F):
    return ["hig2vec", "llm", "string"] + (["go"] if "go" in F.embs else []) + ["coexp", "resp", "eoq"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--folds", default="0,1,2,3,4")
    p.add_argument("--tag", default="tar_base")
    a = p.parse_args()
    out_dir = ROOT / "preds" / a.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    for fold in [int(f) for f in a.folds.split(",")]:
        F = Fold(a.dataset, fold)
        t = TAR(F, sources=all_sources(F), **CONFIGS[a.tag]).fit()
        payload, summary = {}, {"describe": t.describe()}
        for split in ("val", "test"):
            genes = getattr(F, f"{split}_genes")
            P, W = t.predict(genes)
            payload[f"{split}_conds"] = np.asarray(getattr(F, f"{split}_conds"))
            payload[f"{split}_delta"] = P.astype(np.float32)
            m = metrics(P, *F.split(split)[1:])
            summary[split] = {k: v for k, v in m.items() if not k.startswith("_")}
            allp = CACHE / f"{a.dataset}_fold{fold}_all.npz"
            if allp.exists():
                z = np.load(allp, allow_pickle=True)
                assert list(z["genes"]) == list(F.genes), "feature space mismatch"
                conds = list(z[f"{split}_conds"])
                Pa, _ = t.predict([c.split("+")[0] for c in conds])
                payload[f"{split}_all_conds"] = np.asarray(conds)
                payload[f"{split}_all_delta"] = Pa.astype(np.float32)
                ma = metrics(Pa, z[f"{split}_means"], z[f"{split}_de"], z["ctrl_mean"])
                summary[f"{split}_all"] = {k: v for k, v in ma.items() if not k.startswith("_")}
                summary[f"{split}_all"]["n"] = len(conds)
                for k, v in ma["_per"].items():
                    payload[f"{split}_all_per_{k}"] = v
        np.savez_compressed(out_dir / f"{a.dataset}_fold{fold}.npz", **payload)
        json.dump(summary, open(out_dir / f"{a.dataset}_fold{fold}.json", "w"), indent=1)
        print(a.dataset, fold, json.dumps({k: {kk: round(vv, 4) for kk, vv in v.items()} if k != "describe" else v for k, v in summary.items()}), flush=True)


if __name__ == "__main__":
    main()
