# RECOVERED from transcript 57fb4e23-b414-4d3a-bc01-a19ff04e58aa.jsonl at 2026-10-15T08:14:44.782Z (tool_use toolu_01YHz68aHYtWQwSd13UQgKAd); ran on gnode074 as an inline Bash command. Post-edit verification of the 2026-10-15 table edit.
# Original shell wrapper:
#   cd /tmp/claude-3339/-scratch-finish/57fb4e23-b414-4d3a-bc01-a19ff04e58aa/scratchpad && cmp ~/comparison_full.tex ~/updated_comparison_full.tex && echo "both files identical" && /home2/saigum/envs/gts/bin/python - <<'EOF'
#   <python body below>
#   
#   EOF
#   diff <(sed -n 62p ~/comparison_full.before_ptrag_otgp_norman_20261015.tex) <(sed -n 62p ~/comparison_full.tex); which pdflatex >/dev/null && (cd /tmp/claude-3339/-scratch-finish/57fb4e23-b414-4d3a-bc01-a19ff04e58aa/scratchpad && cp ~/comparison_full.tex t.tex && pdflatex -interaction=nonstopmode -halt-on-error t.tex >/dev/null 2>&1 && echo "pdflatex OK" || (echo "pdflatex FAILED"; grep -m5 "^!" t.log)) || echo "no pdflatex here"

import json
B=open("/home2/saigum/comparison_full.before_ptrag_otgp_norman_20261015.tex").read().split("\n")
N=open("/home2/saigum/comparison_full.tex").read().split("\n")
ch=json.load(open("changed_cells.json"))["changed"]
assert len(B)==len(N)
exp={}
for ln,col,old,new in ch: exp.setdefault(ln,{})[col]=(old,new)
bad=0; caption_lines=[]
for i,(b,n) in enumerate(zip(B,N),1):
    if b==n: continue
    if n.startswith("\\caption{"): caption_lines.append(i); assert n.startswith(b[:-1]); continue
    bc=[c.strip() for c in b.rstrip(" \\").split("&")]; nc=[c.strip() for c in n.rstrip(" \\").split("&")]
    assert len(bc)==len(nc) and n.endswith(" \\\\"), i
    for c,(x,y) in enumerate(zip(bc,nc)):
        if x!=y:
            if exp.get(i,{}).get(c)!=(x,y): bad+=1; print("UNEXPECTED",i,c,x,y)
    for c,(old,new) in exp.get(i,{}).items():
        if nc[c]!=new: bad+=1; print("NOT WRITTEN",i,c)
print("changed lines ok; unexpected diffs:",bad,"; caption lines changed:",caption_lines)
