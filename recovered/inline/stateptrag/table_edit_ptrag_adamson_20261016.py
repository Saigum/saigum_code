# RECOVERED from transcript 57fb4e23-b414-4d3a-bc01-a19ff04e58aa.jsonl at 2026-10-16T15:48:57.579Z (tool_use toolu_01J4LmTNU9BjDKoPoa9LakWS); ran on gnode074 as an inline Bash command. TABLE EDIT: replaces PT-RAG Adamson column + caption from state_ptrag_adamson_20261014 (job 24061).
# Original shell wrapper:
#   cd /tmp/claude-3339/-scratch-finish/57fb4e23-b414-4d3a-bc01-a19ff04e58aa/scratchpad && cp -n ~/comparison_full.tex ~/comparison_full.before_ptrag_adamson_20261016.tex && /home2/saigum/envs/gts/bin/python - <<'EOF'
#   <python body below>
#   
#   EOF
#   cmp ~/comparison_full.tex ~/updated_comparison_full.tex && echo identical

import json, sys
sys.path.insert(0,'.')
from cells import column, ROWS
R="/scratch/saigum_2/runs/state_ptrag_adamson_20261014/results/runs/adamson/fold_{k}/ptrag/metrics/metrics.json"
fm=[json.load(open(R.format(k=k))) for k in range(5)]
col=column(fm, blank=("test/mmd",))
P=__import__('os').path.expanduser('~/comparison_full.tex')
lines=open(P).read().split('\n')
changed={}
for i in range(19,41):
    L=lines[i]
    for lab,_ in ROWS:
        if L.startswith(lab):
            body,end=L.rsplit('\\\\',1)
            parts=[p.strip() for p in body.split('&')]
            assert len(parts)==9, (i,len(parts))
            changed[lab]=(parts[7],col[lab]); parts[7]=col[lab]
            lines[i]=' & '.join(parts)+' \\\\'+end
            break
assert len(changed)==20, len(changed)
old="State is re-evaluated from its original step-6000 checkpoints on the same five folds (2026-10-16) with top-20 DE genes; its MMD and average $p$-value are not reported because that evaluation computed them under a different protocol."
new=old+" PT-RAG is retrained on the same five folds (2026-10-16, 6000 steps, retrieval bank restricted to training perturbations); its MMD and average $p$-value are not reported, as for State. PT-RAG scores only perturbations whose target has a GenePT embedding: 13--17 of 17--18 test conditions per fold."
t='\n'.join(lines); assert t.count(old)==1; t=t.replace(old,new)
open(P,'w').write(t); open(__import__('os').path.expanduser('~/updated_comparison_full.tex'),'w').write(t)
json.dump({"folds":fm,"cells":changed},open('ptrag_adamson_changed.json','w'),indent=1,default=str)
for k,(o,n) in changed.items(): print(f"{k:28s} {o:28s} -> {n}")
