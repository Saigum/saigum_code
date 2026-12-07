# RECOVERED inline code from transcript /home2/saigum/.claude/projects/-scratch-finish/57fb4e23-b414-4d3a-bc01-a19ff04e58aa.jsonl
# tool_use id toolu_01T2o3Hp9LmQs3XBUK1VDZT3 at 2026-10-18T13:27:46.755Z (UTC); ran on gnode074 unless noted
# Purpose: TABLE EDIT: add GEARS column to K562/RPE1 tables from gears_replogle_20261016 metrics.json; writes gears_replogle_cells.json
# Full original Bash command (shell context) is reproduced below as comments; the python heredoc body follows.
#
# | cd /tmp/claude-3339/-scratch-finish/57fb4e23-b414-4d3a-bc01-a19ff04e58aa/scratchpad && cp -n ~/comparison_full.tex ~/comparison_full.before_gears_replogle_20261018.tex && /home2/saigum/envs/gts/bin/python - <<'EOF'
# |    [python body below]
# | EOF
# | cmp ~/comparison_full.tex ~/updated_comparison_full.tex && echo identical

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

# ---- recorded output (truncated) ----
# > replogle_k562_essential rows 22
# >    MSE $\downarrow$             $0.0086\pm0.0007$
# >    DE MSE $\downarrow$          $0.151\pm0.0085$
# >    Average $p$-value            --
# >    PCC $\uparrow$               $0.985\pm0.0013$
# >    DE PCC $\uparrow$            $0.919\pm0.0063$
# >    $\Delta$PCC $\uparrow$       $0.316\pm0.015$
# >    DE $\Delta$PCC $\uparrow$    $0.436\pm0.019$
# >    Sign-flip fraction $\downarr $0.426\pm0.0038$
# >    DE sign-flip fraction $\down $0.346\pm0.015$
# >    Wasserstein-2 $\downarrow$   $39.12\pm0.124$
# >    EMD $\downarrow$             $38.83\pm0.122$
# >    Sinkhorn $\downarrow$        $9644.5\pm14.80$
# >    Sliced Wasserstein $\downarr $0.124\pm0.0042$
# >    MMD $\downarrow$             $0.0060\pm0.0003$
# >    DEG overlap $\uparrow$       $1.98\pm0.226$
# >    DEG accuracy $\uparrow$      $0.993\pm9.03\times10^{-5}$
# >    DEG precision $\uparrow$     $0.099\pm0.011$
# >    DEG recall $\uparrow$        $0.099\pm0.011$
# >    DEG F1 $\uparrow$            $0.099\pm0.011$
# >    DEG Jaccard $\uparrow$       $0.057\pm0.0069$
# > replogle_rpe1_essential rows 22
# >    MSE $\downarrow$             $0.015\pm0.0008$
# >    DE MSE $\downarrow$          $0.122\pm0.0063$
# >    Average $p$-value            --
# >    PCC $\uparrow$               $0.969\pm0.0017$
# >    DE PCC $\uparrow$            $0.696\pm0.024$
# >    $\Delta$PCC $\uparrow$       $0.512\pm0.021$
# >    DE $\Delta$PCC $\uparrow$    $0.523\pm0.011$
# >    Sign-flip fraction $\downarr $0.376\pm0.0071$
# >    DE sign-flip fraction $\down $0.256\pm0.0068$
# >    Wasserstein-2 $\downarrow$   $38.84\pm0.091$
# >    EMD $\downarrow$             $38.59\pm0.090$
# >    Sinkhorn $\downarrow$        $9602.8\pm16.09$
# >    Sliced Wasserstein $\downarr $0.154\pm0.0050$
# >    MMD $\downarrow$             $0.0042\pm0.0002$
# >    DEG overlap $\uparrow$       $1.11\pm0.169$
# >    DEG accuracy $\uparrow$      $0.992\pm6.76\times10^{-5}$
# >    DEG precision $\uparrow$     $0.055\pm0.0085$
# >    DEG recall $\uparrow$        $0.055\pm0.0085$
# >    DEG F1 $\uparrow$            $0.055\pm0.0085$
# >    DEG Jaccard $\uparrow$       $0.030\pm0.0048$
# > identical
# > Shell cwd was reset to /scratch/finish
