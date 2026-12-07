# INLINE heredoc from ~/.claude/projects/-scratch-finish/57fb4e23-b414-4d3a-bc01-a19ff04e58aa.jsonl at 2026-10-18T13:27:46Z (gnode074), cwd /tmp/claude-3339/-scratch-finish/57fb4e23-b414-4d3a-bc01-a19ff04e58aa/scratchpad (imports cells.py); inserted the GEARS K562/RPE1 column from gears_replogle_20261016 metrics.json
import json, os, sys
sys.path.insert(0,'.')
from cells import column, ROWS
P=os.path.expanduser('~/comparison_full.tex')
lines=open(P).read().split('\n')
R="/scratch/saigum_2/runs/gears_replogle_20261016/runs/{ds}/gears/fold_{k}/metrics.json"
cov={"replogle_k562_essential":"216--218 of 218--219","replogle_rpe1_essential":"306--308 of 308--309"}
added={}
for ds,label in [("replogle_k562_essential","tab:comparison_replogle_k562_essential"),("replogle_rpe1_essential","tab:comparison_replogle_rpe1_essential")]:
    fm=[json.load(open(R.format(ds=ds,k=k))) for k in range(5)]
    col=column(fm)
    li=next(i for i,L in enumerate(lines) if label in L)
    end=next(i for i in range(li,len(lines)) if lines[i].startswith('\\end{tabular}'))
    cap=li-1; assert lines[cap].startswith('\\caption{')
    lines[cap]=lines[cap][:-1]+f" GEARS is trained on the same five folds (2026-10-17, 20 epochs, default hyperparameters) and scored with the same TxPert-convention evaluator and mean-based DEG; its average $p$-value was not computed. GEARS scores only perturbations whose target is in its GO graph: {cov[ds]} test conditions per fold.}}"
    n=0; cells={}
    for i in range(li,end):
        L=lines[i]
        if L=='\\begin{tabular}{lrrrrrrrr}': lines[i]='\\begin{tabular}{lrrrrrrrrr}'; continue
        if L.startswith('\\multicolumn{9}'): lines[i]=L.replace('\\multicolumn{9}','\\multicolumn{10}'); continue
        if '&' not in L: continue
        body,tail=L.rsplit('\\\\',1)
        parts=[p.strip() for p in body.split('&')]
        assert len(parts)==9,(i,len(parts))
        lab=parts[0]
        if lab=='Metric': new='GEARS'
        elif lab=='Folds': new='5'
        else:
            m=[c for pre,_ in ROWS for c in [col[pre]] if lab.startswith(pre)]
            assert len(m)>=1,(lab)
            new=next(col[pre] for pre,_ in ROWS if lab.startswith(pre))
            cells[lab]=new
        assert parts[4]=='TxPert' or lab!='Metric'
        parts.insert(5,new); n+=1
        lines[i]=' & '.join(parts)+' \\\\'+tail
    added[ds]=cells; print(ds,'rows',n)
    for k,v in cells.items(): print('  ',k[:28].ljust(28),v)
t='\n'.join(lines)
open(P,'w').write(t); open(os.path.expanduser('~/updated_comparison_full.tex'),'w').write(t)
json.dump(added,open('gears_replogle_cells.json','w'),indent=1)
