#!/usr/bin/env python3
# RECOVERED from transcript /home2/saigum/.claude/projects/-scratch-saigum-DistributedscNOT/03a0c672-5b10-4e09-9985-8d32a9784ae4/subagents/agent-a4aa9423e32b734bd.jsonl at 2026-10-10T11:42:33.144Z; original path /scratch/saigum/DistributedscNOT/benchmark_runs/txpert_norman_newsplit_eval_20261010/score_with_orientation_fallback.py on gnode071; history replayed in order: heredoc-cat@2026-10-10T11:42:33.144Z; may differ from final version if later edited outside the transcripts. 
"""Run benchmark_runs/evaluate_saved_txpert_checkpoints.py unchanged except for the
Norman DE-key orientation fallback.

The Norman H5AD labels single-gene conditions ``ctrl+X`` but
``uns['rank_genes_groups_cov_all']`` keeps the original per-orientation keys
(``A549_X+ctrl_1+1`` for 104 genes, ``A549_ctrl+X_1+1`` for 48; 47 have both).
Convention (``--de-key-preference``):
  * ``exact`` (default): the key matching the obs label (ctrl+X) wins, else the
    reversed X+ctrl key. Same rule as the 2026-10-05 Norman bundle evaluator and
    the implicit rule in scLAMBDA's evaluate_prediction_artifact_lowmem.py.
  * ``xctrl``: prefer the X+ctrl key (C0-TA relabelled-H5AD convention).
All other evaluator code paths and metric definitions are untouched.
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/scratch/saigum/DistributedscNOT")
import benchmark_runs.evaluate_saved_txpert_checkpoints as ev

pref = "exact"
if "--de-key-preference" in sys.argv:
    i = sys.argv.index("--de-key-preference")
    pref = sys.argv[i + 1]
    del sys.argv[i : i + 2]
assert pref in {"exact", "xctrl"}

_orig = ev.build_condition_to_de_idx


def build_condition_to_de_idx(adata, n_genes=20):
    out = _orig(adata, n_genes=n_genes)
    singles = {}
    for cond in list(out):
        parts = cond.split("+")
        if len(parts) == 2 and "ctrl" in parts and parts != ["ctrl", "ctrl"]:
            gene = parts[0] if parts[1] == "ctrl" else parts[1]
            singles.setdefault(gene, {})[cond] = out[cond]
    for gene, d in singles.items():
        cx, xc = f"ctrl+{gene}", f"{gene}+ctrl"
        if pref == "exact":
            chosen = d.get(cx, d.get(xc))
        else:
            chosen = d.get(xc, d.get(cx))
        out[cx] = chosen
        out[xc] = chosen
    return out


ev.build_condition_to_de_idx = build_condition_to_de_idx
print(f"[wrapper] DE key preference = {pref}", flush=True)
raise SystemExit(ev.main())
