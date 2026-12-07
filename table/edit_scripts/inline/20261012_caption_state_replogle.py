# RECOVERED inline code from transcript /home2/saigum/.claude/projects/-scratch-saigum-DistributedscNOT/03a0c672-5b10-4e09-9985-8d32a9784ae4.jsonl
# tool_use id toolu_0136PJwQmjK3x3asJsjhYkxA at 2026-10-12T04:21:37.185Z (UTC); ran on gnode071
# Purpose: Caption note after replace_state_replogle.py (2026-10-12)
# Full original Bash command (shell context) is reproduced below as comments; the python heredoc body follows.
#
# | cd ~; python3 - <<'EOF'
# |    [python body below]
# | EOF
# | grep -n "caption{Replogle" ~/comparison_full.tex | cut -c1-80; grep -o "generated cells. State is retrained[^}]*}" ~/comparison_full.tex | head -1

from pathlib import Path
p=Path.home()/"comparison_full.tex"; s=p.read_text()
note=" State is retrained on the same five folds (2026-10-11, 6000 steps); its MMD and average $p$-value are not reported because that run computed them under a different protocol."
n=0
for cap in ("Replogle K562 Essential: held-out test metrics;","Replogle RPE1 Essential: held-out test metrics;"):
    i=s.index("\\caption{"+cap); j=s.index("}\n",s.index("shrink-0.3 generated cells.",i))
    if note not in s[i:j]:
        s=s[:j]+note+s[j:]; n+=1
p.write_text(s); print("captions updated",n)

# ---- recorded output (truncated) ----
# > captions updated 2
# > 52:\caption{Replogle K562 Essential: held-out test metrics; TAR and C0-TA use th
# > 94:\caption{Replogle RPE1 Essential: held-out test metrics; TAR and C0-TA use th
# > generated cells. State is retrained on the same five folds (2026-10-11, 6000 steps); its MMD and average $p$-value are not reported because that run computed them under a different protocol.}
# > Shell cwd was reset to /scratch/saigum/DistributedscNOT
