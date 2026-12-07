# RECOVERED inline code from transcript /home2/saigum/.claude/projects/-scratch-finish/57fb4e23-b414-4d3a-bc01-a19ff04e58aa.jsonl
# tool_use id toolu_01LmdGD2PSRLCQLSKzwLu9Uu at 2026-10-16T11:03:20.621Z (UTC); ran on gnode074 unless noted
# Purpose: Update incomplete_metric_triples.md/AGENTS.md after State Adamson edit
# Full original Bash command (shell context) is reproduced below as comments; the python heredoc body follows.
#
# | cd /scratch/finish/reference && /home2/saigum/envs/gts/bin/python - <<'EOF'
# |    [python body below]
# | EOF
# | sed -n 15,19p incomplete_metric_triples.md | cut -c1-160; grep -n "incomplete slots" AGENTS.md | cut -c1-160

p="incomplete_metric_triples.md"; s=open(p).read()
old=s[s.index("| Adamson | DE MSE; DE PCC; DE ΔPCC; DE sign-flip fraction | State, PT-RAG | 8 |"):s.index("| **Total in displayed model columns**")]
s=s.replace(old,"| Adamson | DE MSE; DE PCC; DE ΔPCC; DE sign-flip fraction | PT-RAG | 4 | The only checkpoints (`/scratch/saigum/state_ptrag_checkpoints` on gnode074, Sep 5) predate the 2026-10-05 fix: their training retrieval bank included val/test perturbations, so they cannot give held-out values. Needs a retrain (setup ready: `/scratch/saigum_2/runs/state_ptrag_adamson_20261014` on gnode074). The rest of this PT-RAG column likely comes from the same leaky runs. |\n")
s=s.replace("| **Total in displayed model columns** | | | **8** | (was 139, then 38, then 30) |","| **Total in displayed model columns** | | | **4** | (was 139, then 38, then 30, then 8) |")
s=s.replace("Rechecked on 2026-10-15 against","Rechecked on 2026-10-16 (State Adamson column, see \"Changes on 2026-10-16\") and on 2026-10-15 against",1)
s=s.replace("## Changes on 2026-10-15","""## Changes on 2026-10-16 (4 slots filled)

- **State, Adamson: whole column replaced** by re-evaluating the original step-6000 checkpoints (`/scratch/saigum/state_ptrag_checkpoints/adamson_fold_k_state.ckpt`, gnode074) with the current pipeline (`/scratch/saigum_2/runs/state_adamson_ckpteval_20261016`): resumed at step 6000 with zero further steps (weights verified identical), current canonical-fold setup, top-20 DE genes, mean-based DEG, exact all-cell W2/EMD, 18/17/17/17/17 test conditions. Average p-value and MMD are `--`, as on Replogle. The non-DE metrics agree with the previous column within one SD but not exactly (e.g. W2 30.70 vs 30.95), most likely because the old predictions used the best-validation checkpoint; replacing the whole column keeps it to one evaluation. Previous table: `~/comparison_full.before_state_adamson_20261016.tex`.

## Changes on 2026-10-15""",1)
open(p,"w").write(s)
p="AGENTS.md"; s=open(p).read()
s=s.replace("As of 2026-10-15 the incomplete entries are:","As of 2026-10-16 the incomplete entries are:")
s=s.replace("| Adamson | DE MSE; DE PCC; DE ΔPCC; DE sign-flip fraction | State, PT-RAG |","| Adamson | DE MSE; DE PCC; DE ΔPCC; DE sign-flip fraction | PT-RAG (Sep 5 checkpoints trained with a leaky retrieval bank; needs a retrain) |")
s=s.replace("There are **8 incomplete slots among displayed model columns** (down from 139, then 30).","There are **4 incomplete slots among displayed model columns** (down from 139, then 30, then 8). The State Adamson column was re-evaluated from its checkpoints on 2026-10-16.")
open(p,"w").write(s)

# ---- recorded output (truncated) ----
# > | Dataset(s) | Metric(s) | Model(s) | Incomplete triples | Why still open |
# > |---|---|---|---:|---|
# > | Adamson | DE MSE; DE PCC; DE ΔPCC; DE sign-flip fraction | PT-RAG | 4 | The only checkpoints (`/scratch/saigum/state_ptrag_checkpoints` on gnode074, Sep 5) p
# > | **Total in displayed model columns** | | | **4** | (was 139, then 38, then 30, then 8) |
# > 
# > 21:This row expands to every dataset × metric × model combination listed. There are **4 incomplete slots among displayed model columns** (down from 139, then
