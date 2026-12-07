# RECOVERED from transcript 57fb4e23-b414-4d3a-bc01-a19ff04e58aa.jsonl at 2026-10-15T08:14:31.807Z (tool_use toolu_01Rs1PyAWe6jfsmBzCX4hacv); ran on gnode074 as an inline Bash command. TABLE EDIT: writes PT-RAG + OTGenePert K562/RPE1 columns and Norman State/PT-RAG W2/EMD into ~/comparison_full.tex and ~/updated_comparison_full.tex (imports cells.py from old scratchpad).
# Original shell wrapper:
#   cd /tmp/claude-3339/-scratch-finish/57fb4e23-b414-4d3a-bc01-a19ff04e58aa/scratchpad && B=~/comparison_full.before_ptrag_otgp_norman_20261015.tex && test ! -e $B && cp -p ~/comparison_full.tex $B && cmp $B ~/comparison_full.tex && echo "backup: $B" && /home2/saigum/envs/gts/bin/python - <<'EOF'
#   <python body below>
#   
#   EOF

import json
from cells import *
src = open("/home2/saigum/comparison_full.tex").read()
lines = src.split("\n")

# --- verify inputs (rule 10) ---
cov = {}
for ds in DS:
    P, O = ptrag(ds), otgp(ds)
    for k in range(5):
        sp = json.load(open(f"/scratch/finish/1_ptrag_replogle_de/splits/{ds}/fold_{k}.json"))
        nsplit = len([c for c in sp["test_conds"] if c != "ctrl"])
        assert P[k]["dataset"] == ds and int(P[k]["fold"]) == k, (ds, k)
        assert O[k]["_split"].endswith(f"{ds}/fold_{k}.json"), O[k]["_split"]
        assert P[k]["test/n_test_conditions"] == O[k]["test/n_scored_conditions"] == O[k]["_n_deg"] == P[k]["test/deg_scored_conditions"]
        assert O[k]["test/n_heldout_conditions"] == nsplit
        for M in (P[k], O[k]):
            assert M["test/de_mse"] != M["test/mse"] and M["test/pseudo_bulked_pcc_de"] != M["test/pseudo_bulked_pcc"]
        cov.setdefault(ds, []).append((P[k]["test/n_test_conditions"], nsplit))
print("coverage", cov)

new = {}
for ds in DS:
    new[(ds, 7)] = column(ptrag(ds), blank=("test/mmd",))   # MMD: all-cell estimate, as for State
    new[(ds, 8)] = column(otgp(ds))                          # p-value: not computed (None in ROWS)
nst = column(norman_w2emd("state", [0, 1, 2, 3, 4]))
npt = column(norman_w2emd("ptrag", [0, 1, 3]))

bounds = {"replogle_k562_essential": (47, 88), "replogle_rpe1_essential": (89, 130)}
changed = []
def setcell(i, col, val):
    parts = lines[i].rstrip()[:-2].split("&")   # strip trailing \\
    old = parts[col].strip()
    parts[col] = " " + val + (" " if col < len(parts) - 1 else " ")
    lines[i] = "&".join(parts).rstrip() + " \\\\"
    changed.append((i + 1, col, old, val))

for ds, (a, b) in bounds.items():
    hit = 0
    for i in range(a, b):
        for lab, _ in ROWS:
            if lines[i].startswith(lab):
                setcell(i, 7, new[(ds, 7)][lab]); setcell(i, 8, new[(ds, 8)][lab]); hit += 1
    assert hit == 20, (ds, hit)
nb = lines.index("% BEGIN NORMAN TABLE")
for i in range(nb, len(lines)):
    for lab in ("Wasserstein-2 $", "EMD $"):
        if lines[i].startswith(lab):
            assert lines[i].split("&")[5].strip() == "--" and lines[i].split("&")[6].strip() == "--"
            setcell(i, 5, nst[lab]); setcell(i, 6, npt[lab])

# --- captions ---
def rng(xs): lo, hi = min(xs), max(xs); return f"{lo}" if lo == hi else f"{lo}--{hi}"
for ds, name in [("replogle_k562_essential", "K562"), ("replogle_rpe1_essential", "RPE1")]:
    a, b = bounds[ds]
    ci = next(i for i in range(a, b) if lines[i].startswith("\\caption{"))
    n = [c[0] for c in cov[ds]]; s = [c[1] for c in cov[ds]]
    add = (f" PT-RAG and OTGenePert are retrained on the same five folds (2026-10-14; PT-RAG 6000 steps); PT-RAG's MMD and average $p$-value are not reported, as for State, and OTGenePert's average $p$-value was not computed. "
           f"PT-RAG and OTGenePert score only perturbations whose target has a GenePT embedding: {rng(n)} of {rng(s)} test conditions per fold.}}")
    assert lines[ci].endswith("}")
    lines[ci] = lines[ci][:-1] + add
ci = next(i for i in range(nb, len(lines)) if lines[i].startswith("\\caption{"))
lines[ci] = lines[ci][:-1] + " State and PT-RAG W2/EMD are exact all-cell distances, averaged over the 21 test conditions of each fold.}"

out = "\n".join(lines)
open("/home2/saigum/comparison_full.tex", "w").write(out)
open("/home2/saigum/updated_comparison_full.tex", "w").write(out)
json.dump({"changed": changed, "coverage": cov}, open("changed_cells.json", "w"), indent=1)
print(len(changed), "cells changed")
for c in changed: print(" line %d col %d: %s -> %s" % c)
