# RECOVERED inline command from transcript /home2/saigum/.claude/projects/-scratch-saigum-DistributedscNOT/b23ef22e-079e-428a-861b-96c2eb952279.jsonl at 2026-10-05T09:05:43.517Z (gnode071). Step touching ~/co-ta_results.json (see content).
# Bash tool command, verbatim:
cd /scratch/saigum/DistributedscNOT; source ~/envs/gts/bin/activate; python - <<'EOF'
import csv, json, statistics as st, os
H=os.path.expanduser('~')
def load(p):
    rows=list(csv.DictReader(open(p)))
    out={}
    for r in rows:
        ds=r.pop('dataset'); f=int(r.pop('fold'))
        out.setdefault(ds,{})[f]={k:float(v) for k,v in r.items() if v not in ('',None)}
    return out
def agg(d):
    res={}
    for ds,folds in d.items():
        keys=sorted(set().union(*[set(v) for v in folds.values()]))
        res[ds]={'n_folds':len(folds),'folds':{str(k):folds[k] for k in sorted(folds)},
                 'mean':{k:st.mean(folds[f][k] for f in folds if k in folds[f]) for k in keys},
                 'std':{k:(st.stdev([folds[f][k] for f in folds if k in folds[f]]) if len(folds)>1 else 0.0) for k in keys}}
    return res
native=agg(load(f'{H}/c0ta_results/c0ta_native_scores.csv'))
txc=agg(load(f'{H}/c0ta_results/c0ta_txpert_convention_rescored.csv'))
R='benchmark_runs/c0_target_aligned_norman_newsplit_20261004'
keys=['test/pseudo_bulked_delta_pcc_de','test/de_mse','test/pseudo_bulked_pcc_de','test/singflip_percentage_de','test/mse','test/pseudo_bulked_delta_pcc','test/signflip_percentage','test/wass2_dist','test/sinkhorn_dist','test/deg_scored_conditions']
nf={f:{k:json.load(open(f'{R}/runs/norman/c0_target_aligned/fold_{f}/ot_gene_pert_metrics.json')).get(k) for k in keys} for f in range(5)}
nf={f:{k:v for k,v in d.items() if v is not None} for f,d in nf.items()}
native.update(agg({'norman':nf}))
out={
 'model':'C0-TA (C0 = retrieval_composed_delta_entmax_retrieval_pretrain_deweighted_v2, + ot_gene_pert_target_aligned_bank + ot_gene_pert_target_self_knockdown)',
 'generated':'2026-10-05',
 'scopes':{
  'native':'main.py scoring: held-out conditions whose target gene is a measured feature. Do not compare directly with TxPert.',
  'txpert_convention':'rescore_c0_txpert_convention.py: all embeddable held-out conditions, raw h5ad, all control cells, evaluator top-20 DE. Use for TxPert/TAR comparisons.'},
 'sources':{
  'adamson/replogle_k562_essential/replogle_rpe1_essential':'~/c0ta_results/c0ta_native_scores.csv and c0ta_txpert_convention_rescored.csv (run root benchmark_runs/c0_target_aligned_20260928, canonical 5-fold splits)',
  'norman':f'{R}/runs/norman/c0_target_aligned/fold_k/ot_gene_pert_metrics.json (new split norman/fold_k.json via relabelled X+ctrl h5ad; native scope only, not yet TxPert-convention rescored)'},
 'caveats':{
  'norman':'Not comparable to the other datasets\' canonical splits. Norman is CRISPRa; the self-knockdown rho = self_effect/max(ctrl,1e-3) explodes for targets near-silent in control (max rho 1595). Fold 3 blew up (MSE 0.349, DE-MSE 59.7, W2 24.2), so Norman MSE/DE-MSE/W2 means are dominated by it.',
  'test_metrics':'All are test metrics; flags were fixed in advance, not tuned.'},
 'native':native,
 'txpert_convention':txc,
}
json.dump(out,open(f'{H}/co-ta_results.json','w'),indent=2)
for sc in ('native','txpert_convention'):
    for ds,v in out[sc].items(): print(sc,ds,v['n_folds'],'DEdPCC %.3f DEMSE %.3f MSE %.4f'%(v['mean']['test/pseudo_bulked_delta_pcc_de'],v['mean']['test/de_mse'],v['mean']['test/mse']))
EOF

# ---- recorded output (truncated) ----
# native adamson 5 DEdPCC 0.824 DEMSE 0.130 MSE 0.0053
# native replogle_k562_essential 5 DEdPCC 0.796 DEMSE 0.082 MSE 0.0051
# native replogle_rpe1_essential 5 DEdPCC 0.774 DEMSE 0.078 MSE 0.0096
# native norman 5 DEdPCC 0.569 DEMSE 12.342 MSE 0.0740
# txpert_convention adamson 5 DEdPCC 0.823 DEMSE 0.131 MSE 0.0053
# txpert_convention replogle_k562_essential 5 DEdPCC 0.741 DEMSE 0.076 MSE 0.0051
# txpert_convention replogle_rpe1_essential 5 DEdPCC 0.744 DEMSE 0.082 MSE 0.0097
