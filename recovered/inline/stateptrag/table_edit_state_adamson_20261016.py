# RECOVERED from transcript 57fb4e23-b414-4d3a-bc01-a19ff04e58aa.jsonl at 2026-10-16T11:02:58.431Z (tool_use toolu_01RNrTTYVPjLdTv3ZS5K8FLf); ran on gnode074 as an inline Bash command. TABLE EDIT: replaces State Adamson column + caption.
# Original shell wrapper:
#   cd /tmp/claude-3339/-scratch-finish/57fb4e23-b414-4d3a-bc01-a19ff04e58aa/scratchpad && B=~/comparison_full.before_state_adamson_20261016.tex && test ! -e $B && cp -p ~/comparison_full.tex $B && cmp -s $B ~/updated_comparison_full.tex && echo "backup $B (both files identical before edit)" && /home2/saigum/envs/gts/bin/python - <<'EOF'
#   <python body below>
#   
#   EOF
#   cmp ~/comparison_full.tex ~/updated_comparison_full.tex && echo "both files identical"; diff <(cat ~/comparison_full.before_state_adamson_20261016.tex) ~/comparison_full.tex | grep -c '^>'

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
