# RECOVERED inline code from transcript /home2/saigum/.claude/projects/-scratch-finish/57fb4e23-b414-4d3a-bc01-a19ff04e58aa.jsonl
# tool_use id toolu_01SAwXUZZ66Hai8r2UH8uqfp at 2026-10-16T15:49:11.276Z (UTC); ran on gnode074 unless noted
# Purpose: Verify PT-RAG Adamson table edit
# Full original Bash command (shell context) is reproduced below as comments; the python heredoc body follows.
#
# | diff ~/comparison_full.before_ptrag_adamson_20261016.tex ~/comparison_full.tex | grep -c '^>' ; /home2/saigum/envs/gts/bin/python - <<'EOF'
# |    [python body below]
# | EOF

import os,re
old=open(os.path.expanduser('~/comparison_full.before_ptrag_adamson_20261016.tex')).read().split('\n')
new=open(os.path.expanduser('~/comparison_full.tex')).read().split('\n')
nd=0
for i,(a,b) in enumerate(zip(old,new)):
    if a==b: continue
    if b.startswith('\\caption'): print('caption line',i+1); continue
    pa=[p.strip() for p in a.split('\\\\')[0].split('&')]; pb=[p.strip() for p in b.split('\\\\')[0].split('&')]
    d=[j for j in range(len(pa)) if pa[j]!=pb[j]]
    if d!=[7] or not 20<=i+1<=41: print('UNEXPECTED',i+1,d)
    nd+=1
print('cell rows changed',nd)
REQ=["MSE $","DE MSE $","PCC $","DE PCC $","$\\Delta$PCC $","DE $\\Delta$PCC $","Sign-flip fraction $","DE sign-flip fraction $","DEG overlap","DEG accuracy","DEG precision","DEG recall","DEG F1","DEG Jaccard"]
table=None; header=None; gaps=[]; w2={}
for i,L in enumerate(new):
    if L.startswith('\\caption'): table=L[9:40]
    if L.startswith('Metric &'): header=[p.strip() for p in L.split('\\\\')[0].split('&')]; w2={}
    if '&' not in L or header is None: continue
    parts=[p.strip() for p in L.split('\\\\')[0].split('&')]
    lab=parts[0]
    if any(lab.startswith(r) for r in REQ):
        for j,c in enumerate(parts[1:],1):
            if c in ('--',''): gaps.append((table,lab.split('$')[0].strip() or lab,header[j]))
    if lab.startswith('Wasserstein-2') or lab.startswith('EMD'):
        for j,c in enumerate(parts[1:],1): w2.setdefault(header[j],[]).append(c)
        if lab.startswith('EMD'):
            for m,v in w2.items():
                if all(x in('--','') for x in v): gaps.append((table,'W2/EMD',m))
print('required gaps:',len(gaps)); [print(g) for g in gaps]

# ---- recorded output (truncated) ----
# > Exit code 1
# > 21
# > caption line 10
# > cell rows changed 20
# > Traceback (most recent call last):
# >   File "<stdin>", line 25, in <module>
# > IndexError: list index out of range
