# RECOVERED inline code from transcript /home2/saigum/.claude/projects/-scratch-finish/57fb4e23-b414-4d3a-bc01-a19ff04e58aa.jsonl
# tool_use id toolu_01Rs1PyAWe6jfsmBzCX4hacv at 2026-10-15T08:14:31.807Z (UTC); ran on gnode074 unless noted
# Purpose: TABLE EDIT: replace PT-RAG and OTGenePert columns on K562/RPE1, fill Norman State/PT-RAG W2/EMD; writes ~/comparison_full.tex, ~/updated_comparison_full.tex, changed_cells.json
# Full original Bash command (shell context) is reproduced below as comments; the python heredoc body follows.
#
# | cd /tmp/claude-3339/-scratch-finish/57fb4e23-b414-4d3a-bc01-a19ff04e58aa/scratchpad && B=~/comparison_full.before_ptrag_otgp_norman_20261015.tex && test ! -e $B && cp -p ~/comparison_full.tex $B && cmp $B ~/comparison_full.tex && echo "backup: $B" && /home2/saigum/envs/gts/bin/python - <<'EOF'
# |    [python body below]
# | EOF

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

# ---- recorded output (truncated) ----
# > backup: /home2/saigum/comparison_full.before_ptrag_otgp_norman_20261015.tex
# > coverage {'replogle_k562_essential': [(213, 219), (215, 219), (212, 218), (212, 218), (215, 218)], 'replogle_rpe1_essential': [(300, 309), (304, 309), (304, 309), (302, 308), (297, 308)]}
# > 84 cells changed
# >  line 62 col 7: $0.0088\pm0.0010$ -> $0.0093\pm0.0011$
# >  line 62 col 8: $0.0059\pm0.0006$ -> $0.0059\pm0.0003$
# >  line 63 col 7: -- -> $0.157\pm0.021$
# >  line 63 col 8: $0.158\pm0.0082$ -> $0.129\pm0.011$
# >  line 64 col 7: $0.420\pm0.046$ -> --
# >  line 64 col 8: $1.000\pm2.67\times10^{-6}$ -> --
# >  line 65 col 7: $0.985\pm0.0018$ -> $0.983\pm0.0017$
# >  line 65 col 8: $0.989\pm0.0011$ -> $0.989\pm0.0005$
# >  line 66 col 7: -- -> $0.920\pm0.0015$
# >  line 66 col 8: $0.917\pm0.0033$ -> $0.927\pm0.0043$
# >  line 67 col 7: $0.222\pm0.047$ -> $0.216\pm0.041$
# >  line 67 col 8: $0.468\pm0.015$ -> $0.466\pm0.020$
# >  line 68 col 7: -- -> $0.365\pm0.059$
# >  line 68 col 8: $0.488\pm0.043$ -> $0.560\pm0.034$
# >  line 69 col 7: $0.429\pm0.017$ -> $0.430\pm0.015$
# >  line 69 col 8: $0.372\pm0.010$ -> $0.377\pm0.0082$
# >  line 70 col 7: -- -> $0.314\pm0.030$
# >  line 70 col 8: $0.257\pm0.021$ -> $0.262\pm0.013$
# >  line 71 col 7: $41.08\pm0.468$ -> $41.35\pm0.531$
# >  line 71 col 8: $29.16\pm0.222$ -> $29.04\pm0.113$
# >  line 72 col 7: $40.79\pm0.457$ -> $41.06\pm0.515$
# >  line 72 col 8: $28.86\pm0.214$ -> $28.75\pm0.108$
# >  line 73 col 7: $9690.5\pm16.01$ -> $9696.6\pm16.45$
# >  line 73 col 8: $9708.9\pm17.72$ -> $9658.3\pm27.26$
# >  line 74 col 7: $0.129\pm0.0049$ -> $0.131\pm0.0049$
# >  line 74 col 8: $0.343\pm0.0046$ -> $0.343\pm0.0054$
# >  line 75 col 7: $0.022\pm0.0010$ -> --
# >  line 75 col 8: $0.073\pm0.0079$ -> $0.069\pm0.0031$
# >  line 78 col 7: $2.09\pm0.206$ -> $1.84\pm0.413$
# >  line 78 col 8: -- -> $3.22\pm0.135$
# >  line 79 col 7: $0.993\pm8.25\times10^{-5}$ -> $0.993\pm0.0002$
# >  line 79 col 8: -- -> $0.993\pm5.42\times10^{-5}$
# >  line 80 col 7: $0.104\pm0.010$ -> $0.092\pm0.021$
# >  line 80 col 8: -- -> $0.161\pm0.0068$
# >  line 81 col 7: $0.104\pm0.010$ -> $0.092\pm0.021$
# >  line 81 col 8: -- -> $0.161\pm0.0068$
# >  line 82 col 7: $0.104\pm0.010$ -> $0.092\pm0.021$
# >  line 82 col 8: -- -> $0.161\pm0.0068$
# >  line 83 col 7: $0.060\pm0.0057$ -> $0.053\pm0.013$
# >  line 83 col 8: -- -> $0.097\pm0.0049$
# >  line 104 col 7: $0.016\pm0.0023$ -> $0.015\pm0.0025$
# >  line 104 col 8: $0.011\pm0.0008$ -> $0.011\pm0.0003$
# >  line 105 col 7: -- -> $0.128\pm0.0047$
# >  line 105 col 8: $0.128\pm0.0088$ -> $0.121\pm0.0042$
# >  line 106 col 7: $0.448\pm0.060$ -> --
# >  line 106 col 8: $1.000\pm1.95\times10^{-6}$ -> --
# >  line 107 col 7: $0.969\pm0.0034$ -> $0.970\pm0.0040$
# >  line 107 col 8: $0.978\pm0.0017$ -> $0.978\pm0.0007$
# >  line 108 col 7: -- -> $0.714\pm0.025$
# >  line 108 col 8: $0.703\pm0.032$ -> $0.721\pm0.022$
# >  line 109 col 7: $0.403\pm0.022$ -> $0.375\pm0.069$
# >  line 109 col 8: $0.623\pm0.014$ -> $0.604\pm0.017$
# >  line 110 col 7: -- -> $0.417\pm0.057$
# >  line 110 col 8: $0.622\pm0.043$ -> $0.630\pm0.025$
# >  line 111 col 7: $0.380\pm0.0067$ -> $0.388\pm0.022$
# >  line 111 col 8: $0.333\pm0.0065$ -> $0.342\pm0.0058$
# >  line 112 col 7: -- -> $0.240\pm0.012$
# >  line 112 col 8: $0.207\pm0.012$ -> $0.209\pm0.0039$
# >  line 113 col 7: $39.60\pm0.707$ -> $39.34\pm0.590$
# >  line 113 col 8: $28.07\pm0.174$ -> $28.24\pm0.083$
# >  line 114 col 7: $39.39\pm0.686$ -> $39.14\pm0.592$
# >  line 114 col 8: $27.77\pm0.172$ -> $27.94\pm0.076$
# >  line 115 col 7: $9639.3\pm31.06$ -> $9626.8\pm44.28$
# >  line 115 col 8: $9528.2\pm12.25$ -> $9471.2\pm21.44$
# >  line 116 col 7: $0.161\pm0.0098$ -> $0.157\pm0.0091$
# >  line 116 col 8: $0.318\pm0.0034$ -> $0.321\pm0.0035$
# >  line 117 col 7: $0.035\pm0.0017$ -> --
# >  line 117 col 8: $0.068\pm0.0052$ -> $0.064\pm0.0040$
# >  line 120 col 7: $1.13\pm0.099$ -> $1.07\pm0.122$
# >  line 120 col 8: -- -> $1.11\pm0.074$
# >  line 121 col 7: $0.992\pm3.97\times10^{-5}$ -> $0.992\pm4.88\times10^{-5}$
# >  line 121 col 8: -- -> $0.992\pm2.94\times10^{-5}$
# >  line 122 col 7: $0.057\pm0.0050$ -> $0.054\pm0.0061$
# >  line 122 col 8: -- -> $0.055\pm0.0037$
# >  line 123 col 7: $0.057\pm0.0050$ -> $0.054\pm0.0061$
# >  line 123 col 8: -- -> $0.055\pm0.0037$
# >  line 124 col 7: $0.057\pm0.0050$ -> $0.054\pm0.0061$
# >  line 124 col 8: -- -> $0.055\pm0.0037$
# >  line 125 col 7: $0.031\pm0.0029$ -> $0.029\pm0.0034$
# >  line 125 col 8: -- -> $0.030\pm0.0021$
# >  line 157 col 5: -- -> $18.51\pm0.168$
# >  line 157 col 6: -- -> $18.27\pm0.222$
# >  line 158 col 5: -- -> $18.23\pm0.166$
# >  line 158 col 6: -- -> $18.02\pm0.217$
# > Shell cwd was reset to /scratch/finish
