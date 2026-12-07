# RECOVERED inline code from transcript /home2/saigum/.claude/projects/-scratch-finish/57fb4e23-b414-4d3a-bc01-a19ff04e58aa.jsonl
# tool_use id toolu_013FHCYk9653dpwhaMuK3kkM at 2026-10-18T13:28:20.029Z (UTC); ran on gnode074 unless noted
# Purpose: Update incomplete_metric_triples.md after GEARS Replogle edit
# Full original Bash command (shell context) is reproduced below as comments; the python heredoc body follows.
#
# | cd /scratch/finish/reference && /home2/saigum/envs/gts/bin/python - <<'EOF'
# |    [python body below]
# | EOF
# | grep -n 'GEARS column added' incomplete_metric_triples.md

p='incomplete_metric_triples.md'; t=open(p).read()
add='''## GEARS column added to K562 and RPE1 (2026-10-18)

- New column (no slots were open; the inventory stays at 0). Trained on the canonical five folds on gnode074 (`/scratch/saigum_2/runs/gears_replogle_20261016`; jobs 24323_0 for K562 fold 0, 25067 for the rest): the GEARS runner's worker mode from `/scratch/saigum/source/DistributedscNOT` (read-only), default hyperparameters (20 epochs), local canonical h5ads and GO priors (the 2026-10-07 attempt, job 10447, failed downloading `gene2go`), DE metadata not recomputed. GEARS' own per-perturbation test analyses were disabled (`scripts/train_gears_fold.py`; ~9.5 h per call on Replogle, output unused).
- Scored by `scripts/score_gears_fold.py`: reloads the saved model, predicts every test cell, and applies the TxPert-convention evaluator (as for OTGenePert) plus `deg_mean.py`. Average p-value is `--` (not computed).
- Coverage: perturbations whose target is not in GEARS' GO graph are dropped (C7orf26, C14orf178, RPS10-NUDT3, SEM1, FAU, FAM102B, AC118549.1, GNB1L, ALG1L): 216–218 of 218–219 K562 and 306–308 of 308–309 RPE1 test conditions per fold.
- Previous table: `~/comparison_full.before_gears_replogle_20261018.tex`.

'''
t=t.replace('## Changes on 2026-10-16, PT-RAG Adamson', add+'## Changes on 2026-10-16, PT-RAG Adamson',1)
t=t.replace('Rechecked on 2026-10-16 (State and PT-RAG Adamson columns','Rechecked on 2026-10-18 (GEARS K562/RPE1 column added), on 2026-10-16 (State and PT-RAG Adamson columns',1)
open(p,'w').write(t)

# ---- recorded output (truncated) ----
# > 20:## GEARS column added to K562 and RPE1 (2026-10-18)
