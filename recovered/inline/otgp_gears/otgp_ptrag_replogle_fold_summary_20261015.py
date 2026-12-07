# INLINE heredoc from ~/.claude/projects/-scratch-finish/57fb4e23-b414-4d3a-bc01-a19ff04e58aa.jsonl at 2026-10-15T03:56:12Z (gnode074): printed mean+-SD of PT-RAG and OTGenePert Replogle fold metrics (check before table write)
import json, numpy as np
P="/scratch/saigum_2/runs/ptrag_replogle_20261014/results/runs/{ds}/fold_{k}/ptrag/metrics/metrics.json"
O="/scratch/saigum_2/runs/otgenepert_replogle_20261014/infer/otgenepert/{ds}/fold_{k}/"
K=[("MSE","test/mse"),("DE MSE","test/de_mse"),("PCC","test/pseudo_bulked_pcc"),("DE PCC","test/pseudo_bulked_pcc_de"),
   ("dPCC","test/pseudo_bulked_delta_pcc"),("DE dPCC","test/pseudo_bulked_delta_pcc_de"),("Sign-flip","test/signflip_percentage"),
   ("DE sign-flip","test/singflip_percentage_de"),("W2","test/wass2_dist"),("EMD","test/emd_dist"),
   ("DEG overlap","test/deg_overlap"),("DEG acc","test/deg_accuracy"),("DEG prec","test/deg_precision"),("DEG rec","test/deg_recall"),("DEG F1","test/deg_f1"),("DEG Jacc","test/deg_jaccard")]
for ds in ["replogle_k562_essential","replogle_rpe1_essential"]:
  print(f"\n{ds}{'':8}{'PT-RAG':>22}{'OTGenePert':>24}")
  pr=[json.load(open(P.format(ds=ds,k=k))) for k in range(5)]
  ot=[{**json.load(open(O.format(ds=ds,k=k)+"txpert_convention_metrics.json")),**{x:y for x,y in json.load(open(O.format(ds=ds,k=k)+"deg_mean_based.json")).items() if x.startswith("test/")}} for k in range(5)]
  for lab,key in K:
    f=lambda L: "%.4g ± %.2g"%(np.mean(v:=np.array([m[key] for m in L],float)),v.std()) if all(m.get(key) is not None for m in L) else "missing"
    print(f"  {lab:14}{f(pr):>24}{f(ot):>24}")
