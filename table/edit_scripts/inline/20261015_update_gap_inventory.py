# RECOVERED inline code from transcript /home2/saigum/.claude/projects/-scratch-finish/57fb4e23-b414-4d3a-bc01-a19ff04e58aa.jsonl
# tool_use id toolu_018snKCYmbofS533mGK28qZh at 2026-10-15T08:15:08.635Z (UTC); ran on gnode074 unless noted
# Purpose: Update /scratch/finish/reference/incomplete_metric_triples.md and AGENTS.md after 2026-10-15 edit
# Full original Bash command (shell context) is reproduced below as comments; the python heredoc body follows.
#
# | cd /scratch/finish/reference && cp -n incomplete_metric_triples.md incomplete_metric_triples.before_20261015.md && cp -n AGENTS.md AGENTS.before_20261015.md && /home2/saigum/envs/gts/bin/python - <<'EOF'
# |    [python body below]
# | EOF
# | sed -n 13,20p incomplete_metric_triples.md; grep -n "incomplete slots" AGENTS.md

p="incomplete_metric_triples.md"; s=open(p).read()
s=s.replace("Rechecked on 2026-10-12 against `~/comparison_full.tex`, after",
 "Rechecked on 2026-10-15 against `~/comparison_full.tex`, after the PT-RAG and OTGenePert K562/RPE1 column replacements and the Norman State/PT-RAG W2/EMD fill (see \"Changes on 2026-10-15\" below). Before that, rechecked on 2026-10-12 after",1)
old_rows=s[s.index("| Replogle K562, Replogle RPE1 | DE MSE; DE PCC"):s.index("| **Total in displayed model columns**")]
s=s.replace(old_rows,"")
s=s.replace("| **Total in displayed model columns** | | | **30** | (was 139, then 38) |",
            "| **Total in displayed model columns** | | | **8** | (was 139, then 38, then 30) |")
s=s.replace("## Filled on 2026-10-10", """## Changes on 2026-10-15 (22 slots filled; run on gnode074 from the `/scratch/finish` copy)

The pre-update table is `~/comparison_full.before_ptrag_otgp_norman_20261015.tex`.

- **PT-RAG, K562/RPE1: whole column replaced** by a retrain on the canonical five folds (`/scratch/saigum_2/runs/ptrag_replogle_20261014` on gnode074; 6000 steps, `--in-memory-x`, `compute_ptrag_metrics.py`). Its DE metrics use the top-20 `rank_genes_groups_cov_all` genes, DEG is mean-based, and W2/EMD are exact all-cell. Average p-value (not computed) and MMD (all-cell estimate) are shown as `--`, as for State. Fills 8 DE slots.
- **OTGenePert, K562/RPE1: whole column replaced** by a retrain from the baseline template configs (only the h5ad, split, `go_root_path` and `output_dir` paths changed; the DE-weighted loss stays inert), scored with `ckpt_infer.py --scope txpert` and `deg_mean.py` (`/scratch/saigum_2/runs/otgenepert_replogle_20261014` on gnode074). Average p-value is `--` (not computed). Fills 12 DEG slots.
- **Coverage:** PT-RAG and OTGenePert score only perturbations whose target has a GenePT embedding: 212–215 of 218–219 K562 and 297–304 of 308–309 RPE1 test conditions per fold. Both models drop the same conditions (legacy symbols such as AARS, KARS, CD3EAP and ZNRD1). PT-RAG's alias map covers only 5 Norman symbols. Both captions note this.
- **Norman, State and PT-RAG W2/EMD:** the per-condition exact all-cell values (21 conditions per fold) averaged per fold; State uses folds 0–4 and PT-RAG folds 0, 1 and 3. Fills 2 slots. The caption notes that these are exact all-cell distances.

## Filled on 2026-10-10""",1)
open(p,"w").write(s)

p="AGENTS.md"; s=open(p).read()
a=s.index("As of 2026-10-12 the incomplete entries are:"); b=s.index("On K562 and RPE1, the whole State column")
s=s[:a]+"""As of 2026-10-15 the incomplete entries are:

| Dataset(s) | Metric(s) | Model(s) |
|---|---|---|
| Adamson | DE MSE; DE PCC; DE ΔPCC; DE sign-flip fraction | State, PT-RAG |

This row expands to every dataset × metric × model combination listed. There are **8 incomplete slots among displayed model columns** (down from 139, then 30).

"""+s[b:]
s=s.replace("its average p-value and MMD are shown as `--`.",
 "its average p-value and MMD are shown as `--`. Since 2026-10-15 the whole PT-RAG column (same treatment of p-value and MMD) and the whole OTGenePert column (p-value `--`) also come from retrains, run on gnode074; both score only GenePT-covered perturbations (212–215 K562 and 297–304 RPE1 conditions per fold).",1)
s=s.replace("- PT-RAG is missing folds 2 and 4.","- PT-RAG is missing folds 2 and 4.\n- State and PT-RAG W2/EMD (exact all-cell) were filled on 2026-10-15.",1)
open(p,"w").write(s)

# ---- recorded output (truncated) ----
# > Each row means **every combination** of the listed datasets, metrics and models is incomplete. "All three" means Adamson, Replogle K562 Essential and Replogle RPE1 Essential.
# > 
# > | Dataset(s) | Metric(s) | Model(s) | Incomplete triples | Why still open |
# > |---|---|---|---:|---|
# > | Adamson | DE MSE; DE PCC; DE ΔPCC; DE sign-flip fraction | State, PT-RAG | 8 | The original predictions are on gnode075 (rijulsaigal scratch), which is not accessible; their stored DE fields equal the global values (top-20 truncation bug). |
# > | **Total in displayed model columns** | | | **8** | (was 139, then 38, then 30) |
# > 
# > ## Changes on 2026-10-15 (22 slots filled; run on gnode074 from the `/scratch/finish` copy)
# > 21:This row expands to every dataset × metric × model combination listed. There are **8 incomplete slots among displayed model columns** (down from 139, then 30).
