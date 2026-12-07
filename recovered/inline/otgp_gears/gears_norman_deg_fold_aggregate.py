# INLINE heredoc (unquoted; $R=/scratch/saigum/DistributedscNOT/benchmark_runs/gears_norman_newsplit_inference_20261010) from ~/.claude/projects/-scratch-saigum-DistributedscNOT/b23ef22e-079e-428a-861b-96c2eb952279/subagents/agent-a6fb57f7c0a0861af.jsonl at 2026-10-10T11:47:34Z (gnode071): wrote /scratch/saigum/DistributedscNOT/benchmark_runs/gears_norman_newsplit_inference_20261010/outputs/fold_summary.csv and aggregate.json (GEARS-own-truth DEG + sign-flip sanity). Table DEG later came from rescore_gears_norman.py instead
import json,numpy as np,pandas as pd
R="/scratch/saigum/DistributedscNOT/benchmark_runs/gears_norman_newsplit_inference_20261010"; K=["overlap","accuracy","precision","recall","f1","jaccard"]
rows=[]
for f in range(5):
    s=json.load(open(f"{R}/outputs/fold_{f}/summary.json")); sa=s["sanity"]
    r={"fold":f,**{k:s[f"test/deg_{k}"] for k in K},"n_scored":s["test/deg_scored_conditions"],"n_cells":s["n_test_cells"],
       "signflip_new":1-sa["frac_correct_direction_all"]["new"],"signflip_old":1-sa["frac_correct_direction_all"]["old"],
       "de_signflip_new":1-sa["frac_correct_direction_20"]["new"],"de_signflip_old":1-sa["frac_correct_direction_20"]["old"],
       "mse_new":sa["mse"]["new"],"mse_old":sa["mse"]["old"],"mse_de_new":sa["mse_de"]["new"],"mse_de_old":sa["mse_de"]["old"],
       "maxdiff_fcd_all":sa["frac_correct_direction_all"]["max_abs_perpert_diff"],"maxdiff_mse":sa["mse"]["max_abs_perpert_diff"],
       "sets_equal":sa["sets_equal"],"dropped_test":",".join(s["dropped_conditions"]["test"]),"no_truth":len(s["conditions_without_truth"])}
    rows.append(r)
df=pd.DataFrame(rows); pd.set_option("display.width",250); pd.set_option("display.max_columns",40)
print(df.round(4).T)
agg={k:(float(df[k].mean()),float(np.std(df[k]))) for k in K}
print(agg)
df.to_csv(f"{R}/outputs/fold_summary.csv",index=False)
json.dump({"per_fold":rows,"mean_std_np_std":{k:{"mean":m,"sd":sd} for k,(m,sd) in agg.items()}},open(f"{R}/outputs/aggregate.json","w"),indent=2,default=float)
