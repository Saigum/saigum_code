# RECOVERED inline code from transcript /home2/saigum/.claude/projects/-scratch-saigum-DistributedscNOT/03a0c672-5b10-4e09-9985-8d32a9784ae4.jsonl
# tool_use id toolu_01FfH5bUUQ2PrSqtAsaRTWY4 at 2026-10-12T04:22:08.584Z (UTC); ran on gnode071
# Purpose: Update incomplete_metric_triples.md + AGENTS_incomplete_helper.md after State Replogle replacement and sync to ~ and /scratch/saigum
# Full original Bash command (shell context) is reproduced below as comments; the python heredoc body follows.
#
# | cd /scratch/saigum/DistributedscNOT; python3 - <<'EOF'
# |    [python body below]
# | EOF
# | cp incomplete_metric_triples.md ~/incomplete_metric_triples.md; cp incomplete_metric_triples.md /scratch/saigum/incomplete_metric_triples.md; cp AGENTS_incomplete_helper.md ~/AGENTS.md; cp AGENTS_incomplete_helper.md /scratch/saigum/AGENTS.md; echo synced

from pathlib import Path
p=Path("incomplete_metric_triples.md"); s=p.read_text()
rep=[
("Rechecked on 2026-10-10 (evening) against `~/comparison_full.tex`, after the inference-only gap fill in `/scratch/saigum/DistributedscNOT/benchmark_runs/missing_metrics_inference_20261010/`.",
 "Rechecked on 2026-10-12 against `~/comparison_full.tex`, after the inference-only gap fill in `/scratch/saigum/DistributedscNOT/benchmark_runs/missing_metrics_inference_20261010/` and the State K562/RPE1 column replacement (see below)."),
("| All three | DE MSE; DE PCC; DE ΔPCC; DE sign-flip fraction | State, PT-RAG | 24 | Held at the user's request (\"leave state, pt-rag for now\"). Predictions are on gnode075, which is not accessible. |",
 "| Adamson | DE MSE; DE PCC; DE ΔPCC; DE sign-flip fraction | State, PT-RAG | 8 | The original predictions are on gnode075 (rijulsaigal scratch), which is not accessible; their stored DE fields equal the global values (top-20 truncation bug). |\n| Replogle K562, Replogle RPE1 | DE MSE; DE PCC; DE ΔPCC; DE sign-flip fraction | PT-RAG | 8 | Never run on Replogle with a valid DE evaluator. Launcher ready, not yet run: `/scratch/saigum_2/run_ptrag_replogle_array.sbatch` (run root `/scratch/saigum_2/runs/ptrag_replogle_20261012`, setup generated). |"),
("| **Total in displayed model columns** | | | **38** | (was 139) |","| **Total in displayed model columns** | | | **30** | (was 139, then 38) |"),
("## Other changes to the Norman table",
"""## State column replaced on K562 and RPE1 (2026-10-12)

Every State cell in the K562 and RPE1 tables now comes from the 2026-10-11 retrain in `/scratch/saigum_2/runs/state_replogle_20261010` (`run_state_replogle_array.sbatch`: canonical five-fold splits identical to the other columns', 6000 steps, `compute_ptrag_metrics.py`). Its metrics use top-20 `rank_genes_groups_cov_all` DE genes (TxPert convention), mean-based DEG, and exact all-cell W2/EMD; 219/218 (K562) and 309/308 (RPE1) test conditions per fold. Replacing the whole column keeps it to one run. Average p-value (not computed) and MMD (all-cell estimate, not comparable with the bounded-sample MMD of other columns) are shown as `--`. Script: `scripts/replace_state_replogle.py`; per-fold values in `out/state_replogle_cells.json`; previous table at `~/comparison_full.before_state_replogle_20261012.tex`.

## Other changes to the Norman table"""),
("- **Possible lowmem evaluator bug:** `evaluate_prediction_artifact_lowmem.py` does not truncate `rank_genes_groups_cov_all` to the top 20, so its \"DE\" MSE/PCC/sign-flip equal the global values. Only its DEG fields (which use `top_non_dropout_de_20`) were used here. Check whether the table's TxPert K562/RPE1 DE metrics came from that script.",
 "- **Lowmem evaluator bug:** `evaluate_prediction_artifact_lowmem.py` does not truncate `rank_genes_groups_cov_all` to the top 20, so its \"DE\" MSE/PCC/sign-flip equal the global values. Only its DEG fields (which use `top_non_dropout_de_20`) were used here. The table's TxPert K562/RPE1 DE values differ from their global values, so they are not affected.\n- **PT-RAG GenePT coverage on Replogle:** 25 of 1092 K562 and 36 of 1543 RPE1 perturbation genes have no GenePT entry and will drop out of PT-RAG scoring when it is run."),
]
for a,b in rep:
    assert a in s, a[:60]; s=s.replace(a,b)
p.write_text(s)
h=Path("AGENTS_incomplete_helper.md"); t=h.read_text()
rep2=[("As of 2026-10-10 the incomplete entries are:","As of 2026-10-12 the incomplete entries are:"),
("| Adamson, Replogle K562 Essential, Replogle RPE1 Essential | DE MSE; DE PCC; DE ΔPCC; DE sign-flip fraction | State, PT-RAG |",
 "| Adamson | DE MSE; DE PCC; DE ΔPCC; DE sign-flip fraction | State, PT-RAG |\n| Replogle K562 Essential, Replogle RPE1 Essential | DE MSE; DE PCC; DE ΔPCC; DE sign-flip fraction | PT-RAG (launcher `/scratch/saigum_2/run_ptrag_replogle_array.sbatch`, not yet run) |"),
("There are **38 incomplete slots among displayed model columns** (down from 139).","There are **30 incomplete slots among displayed model columns** (down from 139).\n\nOn K562 and RPE1, the whole State column comes from the 2026-10-11 retrain in `/scratch/saigum_2/runs/state_replogle_20261010`; its average p-value and MMD are shown as `--`.")]
for a,b in rep2:
    assert a in t, a[:60]; t=t.replace(a,b)
h.write_text(t)

# ---- recorded output (truncated) ----
# > synced
