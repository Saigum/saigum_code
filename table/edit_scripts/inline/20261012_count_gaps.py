# RECOVERED inline code from transcript /home2/saigum/.claude/projects/-scratch-saigum-DistributedscNOT/03a0c672-5b10-4e09-9985-8d32a9784ae4.jsonl
# tool_use id toolu_01CBc9umxCDSgXfURhMT2Asv at 2026-10-12T04:21:46.232Z (UTC); ran on gnode071
# Purpose: Recount empty required cells after State Replogle replacement
# Full original Bash command (shell context) is reproduced below as comments; the python heredoc body follows.
#
# | python3 - <<'EOF'
# |    [python body below]
# | EOF

import re
s=open("/home2/saigum/comparison_full.tex").read()
req=["MSE","DE MSE","PCC","DE PCC","$\\Delta$PCC","DE $\\Delta$PCC","Sign-flip fraction","DE sign-flip fraction","DEG overlap","DEG accuracy","DEG precision","DEG recall","DEG F1","DEG Jaccard"]
tot=0
for blk in s.split("\\caption{")[1:]:
    name=blk.split(":")[0]; lines=blk.split("\n")
    cols=[c.strip() for c in next(l for l in lines if l.startswith("Metric &")).rstrip(" \\").split(" & ")][1:]
    rows={re.sub(r"\s*\$\\(up|down)arrow\$","",l.split(" & ")[0]).strip():[c.strip() for c in l.rstrip().rstrip("\\").split(" & ")[1:]] for l in lines if " & " in l}
    miss=[]
    for r in req:
        for c,v in zip(cols,rows[r]):
            if v=="--": miss.append(f"{r}/{c}")
    for c,(w,e) in zip(cols,zip(rows["Wasserstein-2"],rows["EMD"])):
        if w=="--" and e=="--": miss.append(f"W2EMD/{c}")
    tot+=len(miss); print(name,len(miss),miss)
print("TOTAL",tot)

# ---- recorded output (truncated) ----
# > Adamson 8 ['DE MSE/State', 'DE MSE/PT-RAG', 'DE PCC/State', 'DE PCC/PT-RAG', 'DE $\\Delta$PCC/State', 'DE $\\Delta$PCC/PT-RAG', 'DE sign-flip fraction/State', 'DE sign-flip fraction/PT-RAG']
# > Replogle K562 Essential 10 ['DE MSE/PT-RAG', 'DE PCC/PT-RAG', 'DE $\\Delta$PCC/PT-RAG', 'DE sign-flip fraction/PT-RAG', 'DEG overlap/OTGenePert', 'DEG accuracy/OTGenePert', 'DEG precision/OTGenePert', 'DEG recall/OTGenePert', 'DEG F1/OTGenePert', 'DEG Jaccard/OTGenePert']
# > Replogle RPE1 Essential 10 ['DE MSE/PT-RAG', 'DE PCC/PT-RAG', 'DE $\\Delta$PCC/PT-RAG', 'DE sign-flip fraction/PT-RAG', 'DEG overlap/OTGenePert', 'DEG accuracy/OTGenePert', 'DEG precision/OTGenePert', 'DEG recall/OTGenePert', 'DEG F1/OTGenePert', 'DEG Jaccard/OTGenePert']
# > Norman, new split 2 ['W2EMD/State', 'W2EMD/PT-RAG']
# > TOTAL 30
