# RECOVERED inline code from transcript /home2/saigum/.claude/projects/-scratch-finish/57fb4e23-b414-4d3a-bc01-a19ff04e58aa.jsonl
# tool_use id toolu_012VUeusBYEzhDR1qZV5n5xg at 2026-10-16T15:49:46.053Z (UTC); ran on gnode074 unless noted
# Purpose: Update incomplete_metric_triples.md after PT-RAG Adamson edit
# Full original Bash command (shell context) is reproduced below as comments; the python heredoc body follows.
#
# | cd /scratch/finish/reference && cp -n incomplete_metric_triples.md incomplete_metric_triples.before_20261016_ptrag.md && /home2/saigum/envs/gts/bin/python - <<'EOF'
# |    [python body below]
# | EOF
# | sed -n 1,30p incomplete_metric_triples.md | cut -c1-160; grep -n -E '\b4\b.*(slot|remain|gap)|remaining' AGENTS.md | head

p='incomplete_metric_triples.md'; t=open(p).read()
s=t.index('| Adamson | DE MSE; DE PCC'); e=t.index('| **Total')
t=t[:s]+'| (none) | | | 0 | |\n'+t[e:]
t=t.replace('| **Total in displayed model columns** | | | **4** | (was 139, then 38, then 30, then 8) |','| **Total in displayed model columns** | | | **0** | (was 139, then 38, then 30, then 8, then 4) |')
t=t.replace('Rechecked on 2026-10-16 (State Adamson column','Rechecked on 2026-10-16 (State and PT-RAG Adamson columns')
add='''## Changes on 2026-10-16, PT-RAG Adamson (last 4 slots filled)

- **PT-RAG, Adamson: whole column replaced** by a retrain on the canonical five folds (job 24061, `/scratch/saigum_2/runs/state_ptrag_adamson_20261014` on gnode074; 6000 steps, `--in-memory-x`, `compute_ptrag_metrics.py`). The retrieval bank holds only training perturbations (checked against each fold's `train_conds`; the only val/test overlap is `ctrl`). Top-20 DE genes, mean-based DEG, exact all-cell W2/EMD. Average p-value (not computed) and MMD (all-cell estimate) are `--`, as for State. This also replaces the previous column, which likely came from the pre-2026-10-05 leaky runs.
- **Coverage:** 12 Adamson targets have no GenePT embedding (AARS, ATP5B, CARS, DARS, ...), so PT-RAG scores 14/15/13/16/17 of the 18/17/17/17/17 test conditions. The caption notes this.
- Previous table: `~/comparison_full.before_ptrag_adamson_20261016.tex`. Per-fold values: the scratchpad `ptrag_adamson_changed.json`.

'''
t=t.replace('## Changes on 2026-10-16 (4 slots filled)',add+'## Changes on 2026-10-16 (4 slots filled)')
open(p,'w').write(t)

# ---- recorded output (truncated) ----
# > # Incomplete comparison metrics
# > 
# > Rechecked on 2026-10-16 (State and PT-RAG Adamson columns, see "Changes on 2026-10-16") and on 2026-10-15 against `~/comparison_full.tex`, after the PT-RAG and 
# > 
# > This is the **(dataset, metric, model)** inventory. The required metrics are:
# > - MSE, DE MSE, PCC, DE PCC, ΔPCC, DE ΔPCC;
# > - sign-flip fraction and DE sign-flip fraction;
# > - one W2/EMD distance;
# > - six DEG recovery metrics: overlap, accuracy, precision, recall, F1 and Jaccard.
# > 
# > A W2/EMD slot counts as complete when **either** W2 or EMD is reported; the two values are not assumed equal. Average p-value, Sinkhorn, sliced Wasserstein and 
# > 
# > Each row means **every combination** of the listed datasets, metrics and models is incomplete. "All three" means Adamson, Replogle K562 Essential and Replogle R
# > 
# > | Dataset(s) | Metric(s) | Model(s) | Incomplete triples | Why still open |
# > |---|---|---|---:|---|
# > | (none) | | | 0 | |
# > | **Total in displayed model columns** | | | **0** | (was 139, then 38, then 30, then 8, then 4) |
# > 
# > ## Changes on 2026-10-16, PT-RAG Adamson (last 4 slots filled)
# > 
# > - **PT-RAG, Adamson: whole column replaced** by a retrain on the canonical five folds (job 24061, `/scratch/saigum_2/runs/state_ptrag_adamson_20261014` on gnode
# > - **Coverage:** 12 Adamson targets have no GenePT embedding (AARS, ATP5B, CARS, DARS, ...), so PT-RAG scores 14/15/13/16/17 of the 18/17/17/17/17 test condition
# > - Previous table: `~/comparison_full.before_ptrag_adamson_20261016.tex`. Per-fold values: the scratchpad `ptrag_adamson_changed.json`.
# > 
# > ## Changes on 2026-10-16 (4 slots filled)
# > 
# > - **State, Adamson: whole column replaced** by re-evaluating the original step-6000 checkpoints (`/scratch/saigum/state_ptrag_checkpoints/adamson_fold_k_state.c
# > 
# > ## Changes on 2026-10-15 (22 slots filled; run on gnode074 from the `/scratch/finish` copy)
# > 21:This row expands to every dataset × metric × model combination listed. There are **4 incomplete slots among displayed model columns** (down from 139, then 30, then 8). The State Adamson column was re-evaluated from its checkpoints on 2026-10-16.
