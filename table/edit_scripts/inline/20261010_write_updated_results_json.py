# RECOVERED inline code from transcript /home2/saigum/.claude/projects/-scratch-saigum-DistributedscNOT/03a0c672-5b10-4e09-9985-8d32a9784ae4.jsonl
# tool_use id toolu_01X4hvVFaPLHyyzLPQiXNuEV at 2026-10-10T13:44:07.864Z (UTC); ran on gnode071
# Purpose: Write ~/updated_{co-ta,tar,sclambda}_results.json and copy table/inventory to ~/updated_*
# Full original Bash command (shell context) is reproduced below as comments; the python heredoc body follows.
#
# | cd /scratch/saigum/DistributedscNOT/benchmark_runs/missing_metrics_inference_20261010; source ~/envs/gts/bin/activate; python - <<'EOF'
# |    [python body below]
# | EOF
# | cp ~/comparison_full.tex ~/updated_comparison_full.tex; cp /scratch/saigum/DistributedscNOT/incomplete_metric_triples.md ~/updated_incomplete_metric_triples.md; cp out/new_cells.json ~/updated_new_cells.json; ls -la ~/updated_*

import json, copy
from pathlib import Path
import numpy as np
H=Path.home(); R=Path('.').resolve(); BR=R.parent
DEG=[f"test/deg_{m}" for m in ("overlap","accuracy","precision","recall","f1","jaccard")]
def agg(rows, keys):
    out={"folds":{str(k):{kk:rows[k][kk] for kk in keys if kk in rows[k]} for k in range(5)}}
    for kk in keys:
        v=[rows[k][kk] for k in range(5) if kk in rows[k]]
        if len(v)==5: out[kk]={"mean":float(np.mean(v)),"std":float(np.std(v))}
    return out
note="Added 2026-10-10 by inference-only gap fill (benchmark_runs/missing_metrics_inference_20261010). DEG is mean-based: truth=top_non_dropout_de_20, predicted=top-|truth| genes by |pred mean - ctrl mean|; std = np.std over 5 folds. Norman uses the X+ctrl DE key when both orientations exist."
# C0-TA
c=json.load(open(H/'co-ta_results.json')); c=copy.deepcopy(c); g={"note":note}
for ds in ["adamson","replogle_k562_essential","replogle_rpe1_essential"]:
    g[ds]={"scope":"txpert_convention", **agg([json.load(open(R/f"out/c0ta/{ds}/fold_{k}/deg_mean_based.json")) for k in range(5)], DEG+["n_conditions"])}
g["norman"]={"scope":"native, new split", **agg([json.load(open(R/f"out/c0ta/norman/fold_{k}/deg_mean_based_v2.json")) for k in range(5)], DEG+["n_conditions"])}
c["gapfill_20261010_deg_mean_based"]=g; json.dump(c,open(H/'updated_co-ta_results.json','w'),indent=1)
# TAR
t=copy.deepcopy(json.load(open(H/'tar_results.json'))); g={"note":note+" Adamson/K562/RPE1: TxPert-convention scope; PCC and DEG from deterministic predicted means (ctrl mean + delta, reproduces table's TAR column); W2/EMD from shrink0.3 generated cells. Norman: native scope, DEG from shrink0.3 cells."}
tmm={}
for f in (R/"out/tar").glob("tar_mean_metrics_*.json"): tmm.update(json.load(open(f)))
for ds in ["adamson","replogle_k562_essential","replogle_rpe1_essential"]:
    rows=[]
    for k in range(5):
        r=dict(tmm[f"{ds}_fold{k}"]); sh=json.load(open(BR/f"tar_missing_metrics_20261010/out/{ds}_fold{k}.json"))["shrink0.3"]
        r.update({"test/wass2_dist_shrink0.3":sh["test/wass2_dist"],"test/emd_dist_shrink0.3":sh["test/emd_dist"]})
        r.update({kk:v for kk,v in json.load(open(R/f"out/tar/{ds}_fold{k}_mean.json")).items() if kk in DEG}); rows.append(r)
    keys=[kk for kk in rows[0] if kk.startswith("test/")]+["n"]
    g[ds]={"scope":"txpert_convention", **agg(rows, keys)}
g["norman"]={"scope":"native, new split, shrink0.3", **agg([json.load(open(R/f"out/tar/norman_fold{k}_shrink0.3.json")) for k in range(5)], DEG+["n_conditions"])}
t["gapfill_20261010"]=g; json.dump(t,open(H/'updated_tar_results.json','w'),indent=1)
# scLAMBDA
s=copy.deepcopy(json.load(open(H/'sclambda_results.json'))) if isinstance(json.load(open(H/'sclambda_results.json')),dict) else {"original":json.load(open(H/'sclambda_results.json'))}
s["gapfill_20261010"]={"note":note+" From checkpoint inference in benchmark_runs/sclambda_inference_20261010; DE sign-flip uses top-20 of rank_genes_groups_cov_all.",
    **json.load(open(BR/"sclambda_inference_20261010/out/summary.json"))}
json.dump(s,open(H/'updated_sclambda_results.json','w'),indent=1)
print('ok')

# ---- recorded output (truncated) ----
# > ok
# > -rw-r--r-- 1 saigum research  16709 Oct 10  2026 /home2/saigum/updated_comparison_full.tex
# > -rw-r--r-- 1 saigum research  45924 Oct 10 19:14 /home2/saigum/updated_co-ta_results.json
# > -rw-r--r-- 1 saigum research   6038 Oct 10  2026 /home2/saigum/updated_incomplete_metric_triples.md
# > -rw-r--r-- 1 saigum research  45450 Oct 10  2026 /home2/saigum/updated_new_cells.json
# > -rw-r--r-- 1 saigum research 112153 Oct 10 19:14 /home2/saigum/updated_sclambda_results.json
# > -rw-r--r-- 1 saigum research  98640 Oct 10 19:14 /home2/saigum/updated_tar_results.json
