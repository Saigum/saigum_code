"""Derived Norman h5ad + splits for C0-TA on the orientation-fixed split.

The source h5ad labels every single-gene condition ``ctrl+X``; the pipeline
expects ``X+ctrl``. Relabel ``condition`` to ``X+ctrl`` and point
``condition_name`` at the existing precomputed DE key (``A549_X+ctrl_1+1``,
or ``A549_ctrl+X_1+1`` when only that exists). X, var and uns are unchanged.
Split membership is unchanged; only names are rewritten.
"""
import json
import anndata as ad

ROOT = "/scratch/saigum/DistributedscNOT"
OUT = f"{ROOT}/benchmark_runs/c0_target_aligned_norman_newsplit_20261004"
SRC = f"{ROOT}/datasets/norman/norman/perturb_processed_embeddings.h5ad"


def flip(c):
    return f"{c[5:]}+ctrl" if c.startswith("ctrl+") else c


a = ad.read_h5ad(SRC)
de_keys = set(a.uns["rank_genes_groups_cov_all"].keys())
cond = a.obs["condition"].astype(str)
name = a.obs["condition_name"].astype(str)
mapping = {}
for c in sorted(set(cond[cond.str.startswith("ctrl+")])):
    g = c[5:]
    key = f"A549_{g}+ctrl_1+1" if f"A549_{g}+ctrl_1+1" in de_keys else f"A549_ctrl+{g}_1+1"
    assert key in de_keys, c
    mapping[c] = (f"{g}+ctrl", key)
mask = cond.str.startswith("ctrl+")
a.obs["condition"] = cond.where(~mask, cond.map(lambda c: mapping.get(c, (c,))[0])).astype("category")
a.obs["condition_name"] = name.where(~mask, cond.map(lambda c: mapping.get(c, (None, None))[1])).astype("category")
assert not a.obs["condition"].astype(str).str.startswith("ctrl+").any()
a.write_h5ad(f"{OUT}/data/norman_xctrl_relabelled.h5ad")
json.dump({k: {"condition": v[0], "de_key": v[1]} for k, v in mapping.items()},
          open(f"{OUT}/data/relabel_mapping.json", "w"), indent=1)

for k in range(5):
    s = json.load(open(f"{ROOT}/norman/fold_{k}.json"))
    json.dump({key: [flip(c) for c in v] for key, v in s.items()},
              open(f"{OUT}/splits/fold_{k}.json", "w"), indent=4)
print("relabelled", int(mask.sum()), "cells,", len(mapping), "conditions")
