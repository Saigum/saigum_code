# RECOVERED inline code from transcript /home2/saigum/.claude/projects/-scratch-finish/57fb4e23-b414-4d3a-bc01-a19ff04e58aa.jsonl
# tool_use id toolu_01J4LmTNU9BjDKoPoa9LakWS at 2026-10-16T15:48:57.579Z (UTC); ran on gnode074 unless noted
# Purpose: TABLE EDIT: replace PT-RAG column in Adamson table from retrain metrics.json; writes ptrag_adamson_changed.json
# Full original Bash command (shell context) is reproduced below as comments; the python heredoc body follows.
#
# | cd /tmp/claude-3339/-scratch-finish/57fb4e23-b414-4d3a-bc01-a19ff04e58aa/scratchpad && cp -n ~/comparison_full.tex ~/comparison_full.before_ptrag_adamson_20261016.tex && /home2/saigum/envs/gts/bin/python - <<'EOF'
# |    [python body below]
# | EOF
# | cmp ~/comparison_full.tex ~/updated_comparison_full.tex && echo identical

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

# ---- recorded output (truncated) ----
# > MSE $                        $0.0042\pm0.0010$            -> $0.0041\pm0.0013$
# > DE MSE $                     --                           -> $0.125\pm0.050$
# > Average $p$-value            $0.284\pm0.021$              -> --
# > PCC $                        $0.993\pm0.0016$             -> $0.993\pm0.0020$
# > DE PCC $                     --                           -> $0.970\pm0.0091$
# > $\Delta$PCC $                $0.691\pm0.061$              -> $0.690\pm0.068$
# > DE $\Delta$PCC $             --                           -> $0.604\pm0.102$
# > Sign-flip fraction $         $0.315\pm0.024$              -> $0.316\pm0.028$
# > DE sign-flip fraction $      --                           -> $0.098\pm0.045$
# > Wasserstein-2 $              $30.79\pm0.171$              -> $30.52\pm0.206$
# > EMD $                        $30.52\pm0.170$              -> $30.24\pm0.205$
# > Sinkhorn $                   $8704.2\pm87.40$             -> $8438.0\pm75.57$
# > Sliced Wasserstein $         $0.081\pm0.0034$             -> $0.072\pm0.0037$
# > MMD $                        $0.0079\pm8.94\times10^{-5}$ -> --
# > DEG overlap $                $6.96\pm0.938$               -> $8.03\pm0.781$
# > DEG accuracy $               $0.995\pm0.0004$             -> $0.995\pm0.0003$
# > DEG precision $              $0.348\pm0.047$              -> $0.401\pm0.039$
# > DEG recall $                 $0.348\pm0.047$              -> $0.401\pm0.039$
# > DEG F1 $                     $0.348\pm0.047$              -> $0.401\pm0.039$
# > DEG Jaccard $                $0.218\pm0.036$              -> $0.259\pm0.030$
# > identical
# > Shell cwd was reset to /scratch/finish
