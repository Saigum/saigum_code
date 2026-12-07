# RECOVERED from transcript 57fb4e23-b414-4d3a-bc01-a19ff04e58aa.jsonl at 2026-10-14T13:35:51.106Z (tool_use toolu_015P3qZhm134FfxznajmiRe6); ran on gnode074 as an inline Bash command. Task 3 - Norman State/PT-RAG W2/EMD fold means from per_condition.csv (copied_from_gnode074); values later written to Norman table.
# Original shell wrapper:
#   cd /scratch/finish/3_norman_w2emd_state_ptrag/copied_from_gnode074 && /home2/saigum/envs/gts/bin/python - <<'EOF'
#   <python body below>
#   
#   EOF

import pandas as pd, numpy as np, json
for m, folds in [("state",[0,1,2,3,4]), ("ptrag",[0,1,3])]:
    w, e = [], []
    for k in folds:
        d = pd.read_csv(f"runs/norman/fold_{k}/{m}/metrics/per_condition.csv")
        mj = json.load(open(f"runs/norman/fold_{k}/{m}/metrics/metrics.json"))
        assert len(d) == 21 and d["test/wass2_dist"].notna().all() and d["test/emd_dist"].notna().all(), (m, k, len(d))
        w.append(d["test/wass2_dist"].mean()); e.append(d["test/emd_dist"].mean())
        print(m, k, "n=", len(d), "n_test(metrics.json)=", mj.get("test/n_test_conditions"), "W2=%.4f EMD=%.4f" % (w[-1], e[-1]))
    w, e = np.array(w), np.array(e)
    print(f"  {m}: W2 {w.mean():.2f} ± {w.std():.2f}   EMD {e.mean():.2f} ± {e.std():.2f}")
