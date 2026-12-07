# RECOVERED inline code from transcript /home2/saigum/.claude/projects/-scratch-saigum-DistributedscNOT/03a0c672-5b10-4e09-9985-8d32a9784ae4.jsonl
# tool_use id toolu_01NuybCn7g6r7fpKNuUNZ3F4 at 2026-10-10T13:38:46.395Z (UTC); ran on gnode071
# Purpose: Caption edits after aggregate_and_update_table.py gap fill (2026-10-10, gnode071)
# Full original Bash command (shell context) is reproduced below as comments; the python heredoc body follows.
#
# | cd ~; python3 - <<'EOF'
# |    [python body below]
# | EOF
# | grep -n "caption" comparison_full.tex | cut -c1-150; which pdflatex && (mkdir -p /tmp/claude-3339/-scratch-saigum-DistributedscNOT/03a0c672-5b10-4e09-9985-8d32a9784ae4/scratchpad/tex && cd /tmp/claude-3339/-scratch-saigum-DistributedscNOT/03a0c672-5b10-4e09-9985-8d32a9784ae4/scratchpad/tex && pdflatex -interaction=nonstopmode ~/comparison_full.tex >/dev/null; echo rc=$?; grep -E "^!" comparison_full.log | head)

from pathlib import Path
p=Path.home()/'comparison_full.tex'; s=p.read_text()
note=" DEG recovery is mean-based (truth: \\texttt{top\\_non\\_dropout\\_de\\_20}; predicted: the 20 genes with largest $|$predicted mean $-$ control mean$|$), except Entmax + retrieval pretraining (Welch-based). TAR W2/EMD use shrink-0.3 generated cells."
for ds in ["Adamson","Replogle K562 Essential","Replogle RPE1 Essential"]:
    old=f"\\caption{{{ds}: held-out test metrics; TAR and C0-TA use the TxPert-convention scope.}}"
    assert old in s, ds
    s=s.replace(old, old[:-2]+"."+note+"}")
old="\\caption{Norman}"
assert old in s
s=s.replace(old,"\\caption{Norman, new split: held-out test metrics. TxPert is rescored from the new-split checkpoints; OTGenePert is rescored from its new-split checkpoints (the original artifacts held placeholder test metrics). DEG recovery is mean-based with the X+ctrl DE key for single genes that have both orientations. TAR uses shrink-0.3 generated cells.}")
p.write_text(s)

# ---- recorded output (truncated) ----
# > Exit code 2
# > 10:\caption{Adamson: held-out test metrics; TAR and C0-TA use the TxPert-convention scope. DEG recovery is mean-based (truth: \texttt{top\_non\_dropou
# > 52:\caption{Replogle K562 Essential: held-out test metrics; TAR and C0-TA use the TxPert-convention scope. DEG recovery is mean-based (truth: \texttt{
# > 94:\caption{Replogle RPE1 Essential: held-out test metrics; TAR and C0-TA use the TxPert-convention scope. DEG recovery is mean-based (truth: \texttt{
# > 137:\caption{Norman, new split: held-out test metrics. TxPert is rescored from the new-split checkpoints; OTGenePert is rescored from its new-split ch
# > Illegal option --
# > Usage: /usr/bin/which [-a] args
