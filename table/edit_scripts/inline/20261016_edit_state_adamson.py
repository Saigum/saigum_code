# RECOVERED inline code from transcript /home2/saigum/.claude/projects/-scratch-finish/57fb4e23-b414-4d3a-bc01-a19ff04e58aa.jsonl
# tool_use id toolu_01RNrTTYVPjLdTv3ZS5K8FLf at 2026-10-16T11:02:58.431Z (UTC); ran on gnode074 unless noted
# Purpose: TABLE EDIT: replace State column in Adamson table from state_adamson_cells.json; writes state_adamson_changed.json
# Full original Bash command (shell context) is reproduced below as comments; the python heredoc body follows.
#
# | cd /tmp/claude-3339/-scratch-finish/57fb4e23-b414-4d3a-bc01-a19ff04e58aa/scratchpad && B=~/comparison_full.before_state_adamson_20261016.tex && test ! -e $B && cp -p ~/comparison_full.tex $B && cmp -s $B ~/updated_comparison_full.tex && echo "backup $B (both files identical before edit)" && /home2/saigum/envs/gts/bin/python - <<'EOF'
# |    [python body below]
# | EOF
# | cmp ~/comparison_full.tex ~/updated_comparison_full.tex && echo "both files identical"; diff <(cat ~/comparison_full.before_state_adamson_20261016.tex) ~/comparison_full.tex | grep -c '^>'

import json
from cells import column, ROWS
d=json.load(open("state_adamson_cells.json"))
new=column(d["folds"], blank=("test/mmd",))
L=open("/home2/saigum/comparison_full.tex").read().split("\n")
end=L.index("\\label{tab:comparison_adamson}")+40
changed=[]; hit=0
for i in range(0,end):
    for lab,_ in ROWS:
        if L[i].startswith(lab) and i<45:
            p=L[i].rstrip()[:-2].split("&"); old=p[6].strip(); p[6]=" "+new[lab]+" "
            L[i]="&".join(p).rstrip()+" \\\\"; changed.append((i+1,old,new[lab])); hit+=1
assert hit==20, hit
ci=next(i for i in range(0,15) if L[i].startswith("\\caption{Adamson"))
L[ci]=L[ci][:-1]+" State is re-evaluated from its original step-6000 checkpoints on the same five folds (2026-10-16) with top-20 DE genes; its MMD and average $p$-value are not reported because that evaluation computed them under a different protocol.}"
out="\n".join(L)
open("/home2/saigum/comparison_full.tex","w").write(out); open("/home2/saigum/updated_comparison_full.tex","w").write(out)
json.dump(changed,open("state_adamson_changed.json","w"),indent=1)
for c in changed: print(" line %d: %s -> %s"%c)

# ---- recorded output (truncated) ----
# > backup /home2/saigum/comparison_full.before_state_adamson_20261016.tex (both files identical before edit)
# >  line 20: $0.0063\pm0.0021$ -> $0.0057\pm0.0019$
# >  line 21: -- -> $0.185\pm0.072$
# >  line 22: $0.306\pm0.060$ -> --
# >  line 23: $0.989\pm0.0035$ -> $0.991\pm0.0030$
# >  line 24: -- -> $0.949\pm0.020$
# >  line 25: $0.583\pm0.084$ -> $0.616\pm0.068$
# >  line 26: -- -> $0.551\pm0.080$
# >  line 27: $0.342\pm0.022$ -> $0.334\pm0.030$
# >  line 28: -- -> $0.107\pm0.032$
# >  line 29: $30.95\pm0.559$ -> $30.70\pm0.462$
# >  line 30: $30.67\pm0.558$ -> $30.42\pm0.473$
# >  line 31: $8946.5\pm109.3$ -> $8523.7\pm148.5$
# >  line 32: $0.091\pm0.012$ -> $0.081\pm0.013$
# >  line 33: $0.0079\pm8.14\times10^{-5}$ -> --
# >  line 36: $6.26\pm1.81$ -> $7.11\pm1.38$
# >  line 37: $0.995\pm0.0007$ -> $0.995\pm0.0005$
# >  line 38: $0.313\pm0.090$ -> $0.355\pm0.069$
# >  line 39: $0.313\pm0.090$ -> $0.355\pm0.069$
# >  line 40: $0.313\pm0.090$ -> $0.355\pm0.069$
# >  line 41: $0.192\pm0.061$ -> $0.223\pm0.052$
# > both files identical
# > 21
# > Shell cwd was reset to /scratch/finish
