# RECOVERED from transcript 03a0c672-5b10-4e09-9985-8d32a9784ae4.jsonl at 2026-10-12T04:21:46.232Z (tool_use toolu_01CBc9umxCDSgXfURhMT2Asv); ran as an inline Bash command. gnode071. Gap count after State Replogle replacement.
# Original shell wrapper:
#   python3 - <<'EOF'
#   <python body below>
#   
#   EOF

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
