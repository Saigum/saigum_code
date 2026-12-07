# RECOVERED inline code from transcript /home2/saigum/.claude/projects/-scratch-finish/57fb4e23-b414-4d3a-bc01-a19ff04e58aa.jsonl
# tool_use id toolu_01GopK7VLhBNpory5A327vXF at 2026-10-16T15:49:34.088Z (UTC); ran on gnode074 unless noted
# Purpose: Recount empty required cells in the table (after PT-RAG Adamson)
# Full original Bash command (shell context) is reproduced below as comments; the python heredoc body follows.
#
# | /home2/saigum/envs/gts/bin/python - <<'EOF'
# |    [python body below]
# | EOF

import os
new=open(os.path.expanduser('~/comparison_full.tex')).read().split('\n')
REQ=["MSE $","DE MSE $","PCC $","DE PCC $","$\\Delta$PCC $","DE $\\Delta$PCC $","Sign-flip fraction $","DE sign-flip fraction $","DEG overlap","DEG accuracy","DEG precision","DEG recall","DEG F1","DEG Jaccard"]
cells=lambda L:[p.strip() for p in L.rsplit('\\\\',1)[0].split('&')]
table=header=None; gaps=[]; w2={}; nrows=0
for L in new:
    if L.startswith('\\caption'): table=L[9:35]
    if L.startswith('Metric &'): header=cells(L); w2={}; continue
    if '&' not in L or header is None: continue
    parts=cells(L)
    if len(parts)!=len(header): continue
    lab=parts[0]
    if any(lab.startswith(r) for r in REQ):
        nrows+=1; gaps+=[(table,lab,header[j]) for j,c in enumerate(parts[1:],1) if c in('--','')]
    if lab.startswith(('Wasserstein-2','EMD')):
        for j,c in enumerate(parts[1:],1): w2.setdefault(header[j],[]).append(c)
        if lab.startswith('EMD'):
            gaps+=[(table,'W2/EMD',m) for m,v in w2.items() if all(x in('--','') for x in v)]
print('required rows scanned',nrows,'gaps',len(gaps)); [print(g) for g in gaps]

# ---- recorded output (truncated) ----
# > required rows scanned 56 gaps 0
