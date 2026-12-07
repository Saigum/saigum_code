# RECOVERED from transcript 57fb4e23-b414-4d3a-bc01-a19ff04e58aa.jsonl at 2026-10-15T03:53:47.647Z (tool_use toolu_012UtVjTaW2GaXzkutQ7ZMd7); ran on gnode074 as an inline Bash command. Per-fold verification of PT-RAG Replogle metrics.json.
# Original shell wrapper:
#   /home2/saigum/envs/gts/bin/python - <<'EOF'
#   <python body below>
#   
#   EOF

import json, glob, math
R="/scratch/saigum_2/runs/ptrag_replogle_20261014/results/runs"
exp={"replogle_k562_essential":(219,218),"replogle_rpe1_essential":(309,308)}
keys=None
for ds in exp:
  for k in range(5):
    m=json.load(open(f"{R}/{ds}/fold_{k}/ptrag/metrics/metrics.json"))
    if keys is None: keys=sorted(m); print("PT-RAG keys:",keys,"\n")
    sp=json.load(open(f"/scratch/finish/1_ptrag_replogle_de/splits/{ds}/fold_{k}.json"))
    nsp=len([c for c in sp["test_conds"] if c!="ctrl"])
    n=m.get("test/n_test_conditions")
    g=lambda x: m.get(x)
    print(ds[9:13],k,"n=",n,"split=",nsp,"ok" if n in exp[ds] else "N-MISMATCH",
      "| mse %.4f de_mse %.4f | pcc %.4f de %.4f | dpcc %.4f de %.4f | flip %.4f de %.4f | w2 %s | deg_f1 %s" % (
      g("test/mse"),g("test/de_mse"),g("test/pseudo_bulked_pcc"),g("test/pseudo_bulked_pcc_de"),
      g("test/pseudo_bulked_delta_pcc"),g("test/pseudo_bulked_delta_pcc_de"),
      g("test/signflip_percentage"),g("test/singflip_percentage_de"),g("test/wass2_dist"),
      next((g(x) for x in m if "f1" in x.lower()),None)),
      "" if g("test/de_mse")!=g("test/mse") else "DE==GLOBAL!")
