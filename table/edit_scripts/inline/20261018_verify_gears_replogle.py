# RECOVERED inline code from transcript /home2/saigum/.claude/projects/-scratch-finish/57fb4e23-b414-4d3a-bc01-a19ff04e58aa.jsonl
# tool_use id toolu_01AhSsBJuTwyWawj8Prnvisq at 2026-10-18T13:28:01.037Z (UTC); ran on gnode074 unless noted
# Purpose: Verify GEARS Replogle table edit
# Full original Bash command (shell context) is reproduced below as comments; the python heredoc body follows.
#
# | /home2/saigum/envs/gts/bin/python - <<'EOF'
# |    [python body below]
# | EOF
# | grep -n -E 'begin\{tabular\}|multicolumn\{1?[0-9]\}' ~/comparison_full.tex | cut -c1-60

import os,json
old=open(os.path.expanduser('~/comparison_full.before_gears_replogle_20261018.tex')).read().split('\n')
new=open(os.path.expanduser('~/comparison_full.tex')).read().split('\n')
assert len(old)==len(new)
cells=lambda L:[p.strip() for p in L.rsplit('\\\\',1)[0].split('&')]
bad=0; changed=0
for i,(a,b) in enumerate(zip(old,new)):
    if a==b: continue
    changed+=1
    if '&' in a:
        pa,pb=cells(a),cells(b)
        if pb[:5]+pb[6:]!=pa: bad+=1; print('UNEXPECTED',i+1)
print('changed lines',changed,'unexpected',bad)
saved=json.load(open('/tmp/claude-3339/-scratch-finish/57fb4e23-b414-4d3a-bc01-a19ff04e58aa/scratchpad/gears_replogle_cells.json'))
mism=0
for L in new:
    if '&' in L and len(cells(L))==10:
        lab=cells(L)[0]
        for ds,c in saved.items():
            pass
REQ=["MSE $","DE MSE $","PCC $","DE PCC $","$\\Delta$PCC $","DE $\\Delta$PCC $","Sign-flip fraction $","DE sign-flip fraction $","DEG overlap","DEG accuracy","DEG precision","DEG recall","DEG F1","DEG Jaccard"]
header=None; gaps=[]; nrows=0; w2={}; table=None
for L in new:
    if L.startswith('\\caption'): table=L[9:30]
    if L.startswith('Metric &'): header=cells(L); w2={}; continue
    if '&' not in L or header is None: continue
    p=cells(L)
    if len(p)!=len(header): print('ROW LEN MISMATCH',table,p[0]); continue
    if any(p[0].startswith(r) for r in REQ):
        nrows+=1; gaps+=[(table,p[0],header[j]) for j,c in enumerate(p[1:],1) if c in('--','')]
    if p[0].startswith(('Wasserstein-2','EMD')):
        for j,c in enumerate(p[1:],1): w2.setdefault(header[j],[]).append(c)
        if p[0].startswith('EMD'): gaps+=[(table,'W2/EMD',m) for m,v in w2.items() if all(x in('--','') for x in v)]
print('required rows',nrows,'gaps',len(gaps),gaps)

# ---- recorded output (truncated) ----
# > changed lines 52 unexpected 0
# > required rows 56 gaps 0 []
# > 13:\begin{tabular}{lrrrrrrrr}
# > 19:\multicolumn{9}{l}{\textit{Prediction and distribution}} 
# > 35:\multicolumn{9}{l}{\textit{DEG recovery}} \\
# > 55:\begin{tabular}{lrrrrrrrrr}
# > 61:\multicolumn{10}{l}{\textit{Prediction and distribution}}
# > 77:\multicolumn{10}{l}{\textit{DEG recovery}} \\
# > 97:\begin{tabular}{lrrrrrrrrr}
# > 103:\multicolumn{10}{l}{\textit{Prediction and distribution}
# > 119:\multicolumn{10}{l}{\textit{DEG recovery}} \\
# > 140:\begin{tabular}{lrrrrrrr}
# > 147:\multicolumn{8}{l}{\textit{Prediction and distribution}}
# > 163:\multicolumn{8}{l}{\textit{DEG recovery}} \\
