# RECOVERED inline command from transcript /home2/saigum/.claude/projects/-scratch-saigum-DistributedscNOT/b23ef22e-079e-428a-861b-96c2eb952279.jsonl at 2026-10-05T09:39:34.312Z (gnode071). Wrote/updated ~/co-ta_results.json.
# Bash tool command, verbatim:
cd /scratch/saigum/DistributedscNOT; python3 - <<'EOF'
import json, os, statistics as st
H=os.path.expanduser('~')
KEYS=['test/mse','test/de_mse','test/pseudo_bulked_pcc','test/pseudo_bulked_pcc_de','test/pseudo_bulked_delta_pcc','test/pseudo_bulked_delta_pcc_de','test/signflip_percentage','test/singflip_percentage_de','test/wass2_dist','test/emd_dist','test/sinkhorn_dist','test/sliced_wasserstein_dist','test/mmd']
EXTRA_N={'native':['test/deg_scored_conditions'],'txpert_convention':['test/n_scored_conditions','test/n_heldout_conditions']}
def agg(folds,keys):
    return {'n_folds':len(folds),'folds':{str(f):folds[f] for f in sorted(folds)},
            'mean':{k:st.mean(folds[f][k] for f in folds) for k in keys},
            'std':{k:st.stdev([folds[f][k] for f in folds]) for k in keys}}
paths={'native':{ds:f'benchmark_runs/c0_target_aligned_20260928/runs/{ds}/c0_target_aligned/fold_{{f}}/ot_gene_pert_metrics.json' for ds in ['adamson','replogle_k562_essential','replogle_rpe1_essential']},
       'txpert_convention':{ds:f'benchmark_runs/fast_retrieval_lab_20260928/c0_rescore/c0_target_aligned/{ds}/fold_{{f}}/txpert_convention_metrics.json' for ds in ['adamson','replogle_k562_essential','replogle_rpe1_essential']}}
paths['native']['norman']='benchmark_runs/c0_target_aligned_norman_newsplit_20261004/runs/norman/c0_target_aligned/fold_{f}/ot_gene_pert_metrics.json'
old=json.load(open(f'{H}/co-ta_results.json'))
out={k:old[k] for k in ['model','scopes','caveats']}
out['generated']='2026-10-05'
out['sources']={sc:{ds:p.replace('{f}','k') for ds,p in d.items()} for sc,d in paths.items()}
out['sources']['note']='adamson/K562/RPE1 on canonical 5-fold splits; norman on NEW split norman/fold_k.json (relabelled X+ctrl h5ad), native scope only'
for sc,d in paths.items():
    out[sc]={}
    for ds,p in d.items():
        folds={}
        for f in range(5):
            m=json.load(open(p.format(f=f))); folds[f]={k:m[k] for k in KEYS+EXTRA_N[sc] if k in m}
        out[sc][ds]=agg(folds,KEYS)
json.dump(out,open(f'{H}/co-ta_results.json','w'),indent=2)
print('scope | dataset | MSE | DE-MSE | PCC | PCC-DE | dPCC-DE | W2 | EMD | Sinkhorn')
for sc in out['native'], out['txpert_convention']:
    pass
for scn in ['native','txpert_convention']:
    for ds,v in out[scn].items():
        m=v['mean']; print(scn,ds,*[f"{m[k]:.4f}" if m[k]<10 else f"{m[k]:.2f}" for k in ['test/mse','test/de_mse','test/pseudo_bulked_pcc','test/pseudo_bulked_pcc_de','test/pseudo_bulked_delta_pcc_de','test/wass2_dist','test/emd_dist','test/sinkhorn_dist']],sep=' | ')
EOF

# ---- recorded output (truncated) ----
# scope | dataset | MSE | DE-MSE | PCC | PCC-DE | dPCC-DE | W2 | EMD | Sinkhorn
# native | adamson | 0.0053 | 0.1298 | 0.9911 | 0.9712 | 0.8241 | 22.31 | 22.05 | 9763.26
# native | replogle_k562_essential | 0.0051 | 0.0819 | 0.9907 | 0.9455 | 0.7962 | 29.09 | 28.79 | 9735.05
# native | replogle_rpe1_essential | 0.0096 | 0.0782 | 0.9807 | 0.7334 | 0.7738 | 27.91 | 27.62 | 9531.56
# native | norman | 0.0740 | 12.34 | 0.9738 | 0.8868 | 0.5687 | 15.99 | 15.78 | 9255.24
# txpert_convention | adamson | 0.0053 | 0.1309 | 0.9910 | 0.9709 | 0.8229 | 22.36 | 22.09 | 9722.51
# txpert_convention | replogle_k562_essential | 0.0051 | 0.0760 | 0.9909 | 0.9427 | 0.7414 | 28.97 | 28.68 | 9667.20
# txpert_convention | replogle_rpe1_essential | 0.0097 | 0.0821 | 0.9805 | 0.7408 | 0.7440 | 28.09 | 27.81 | 9456.82
