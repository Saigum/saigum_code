# RECOVERED from transcript 57fb4e23-b414-4d3a-bc01-a19ff04e58aa.jsonl at 2026-10-16T11:02:31.079Z (tool_use toolu_01HekmSSDBUjSoBaHNxdf2ff); ran on gnode074 as an inline Bash command. Verifies State Adamson ckpt-eval folds and builds state_adamson_cells.json (cwd = old scratchpad with cells.py).
# Original shell wrapper:
#   cat /tmp/claude-3339/-scratch-finish/57fb4e23-b414-4d3a-bc01-a19ff04e58aa/tasks/bbi4pz2cu.output; cd /tmp/claude-3339/-scratch-finish/57fb4e23-b414-4d3a-bc01-a19ff04e58aa/scratchpad && /home2/saigum/envs/gts/bin/python - <<'EOF' 2>&1 | grep -v Warn
#   <python body below>
#   
#   EOF

import json, torch, subprocess
from cells import column, ROWS
R="/scratch/saigum_2/runs/state_adamson_ckpteval_20261016/results/runs/adamson/fold_{k}/state"
ms=[]
for k in range(5):
    d=R.format(k=k); m=json.load(open(d+"/metrics/metrics.json"))
    sp=json.load(open(f"/scratch/finish/2_state_ptrag_adamson_de/splits/adamson/fold_{k}.json")); n=len([c for c in sp["test_conds"] if c!="ctrl"])
    same=subprocess.run(["cmp","-s",d+"/checkpoints/last.ckpt",f"/scratch/saigum/state_ptrag_checkpoints/adamson_fold_{k}_state.ckpt"]).returncode==0
    log=open(f"/scratch/saigum_2/runs/state_adamson_ckpteval_20261016/results/logs/adamson/fold_{k}_state.log").read()
    print(k, "dataset",m["dataset"],"fold",m["fold"],"n",m["test/n_test_conditions"],"/",n,"ckpt-unchanged",same,"max_steps-reached","max_steps=6000` reached" in log,
          "DE!=global", m["test/de_mse"]!=m["test/mse"], m["test/de_gene_source"])
    assert m["test/n_test_conditions"]==n and same and m["test/de_mse"]!=m["test/mse"]
    ms.append(m)
new=column(ms)
tab={}
for l in open("/home2/saigum/comparison_full.tex").read().split("\n")[19:41]:
    for lab,_ in ROWS:
        if l.startswith(lab): tab[lab]=l.split("&")[6].strip()
print(f"\n{'metric':26}{'table (old run)':>24}{'re-evaluated ckpts':>24}")
for lab,_ in ROWS: print(f"{lab:26}{tab.get(lab,''):>24}{new[lab]:>24}")
json.dump({"folds":ms,"cells":new},open("state_adamson_cells.json","w"),indent=1)
