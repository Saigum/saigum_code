# RECOVERED inline code from transcript /home2/saigum/.claude/projects/-scratch-finish/57fb4e23-b414-4d3a-bc01-a19ff04e58aa.jsonl
# tool_use id toolu_01Jh5SSreqPwtf8c5URWckpB at 2026-10-16T11:03:07.628Z (UTC); ran on gnode074 unless noted
# Purpose: Verify State Adamson table edit
# Full original Bash command (shell context) is reproduced below as comments; the python heredoc body follows.
#
# | cd /tmp/claude-3339/-scratch-finish/57fb4e23-b414-4d3a-bc01-a19ff04e58aa/scratchpad && /home2/saigum/envs/gts/bin/python - <<'EOF'
# |    [python body below]
# | EOF

import json
B=open("/home2/saigum/comparison_full.before_state_adamson_20261016.tex").read().split("\n"); N=open("/home2/saigum/comparison_full.tex").read().split("\n")
ch={l:(o,n) for l,o,n in json.load(open("state_adamson_changed.json"))}; bad=0
for i,(b,n) in enumerate(zip(B,N),1):
    if b==n: continue
    if n.startswith("\\caption{Adamson"): continue
    bc=[c.strip() for c in b.rstrip(" \\").split("&")]; nc=[c.strip() for c in n.rstrip(" \\").split("&")]
    diff=[c for c in range(len(bc)) if bc[c]!=nc[c]]
    if diff!=[6] and not (diff==[] ) or (diff and (bc[6],nc[6])!=ch[i]): bad+=1; print("BAD",i,diff)
    if not diff and ch.get(i,("x","x"))[0]!=ch.get(i,("x","y"))[1]: bad+=1
print("lines",len(B),len(N),"unexpected:",bad)

# ---- recorded output (truncated) ----
# > lines 177 177 unexpected: 0
# > Shell cwd was reset to /scratch/finish
