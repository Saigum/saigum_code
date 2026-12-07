# RECOVERED inline command from transcript /home2/saigum/.claude/projects/-scratch-saigum-DistributedscNOT/b23ef22e-079e-428a-861b-96c2eb952279.jsonl at 2026-10-05T08:59:39.421Z (gnode071). Step touching ~/co-ta_results.json (see content).
# Bash tool command, verbatim:
cd /scratch/saigum/DistributedscNOT; python3 - <<'EOF'
import csv, json, statistics as st, os
H=os.path.expanduser('~')
def load(p):
    out={}
    for r in csv.DictReader(open(p)):
        d=out.setdefault(r['dataset'],{})
        d[f"fold_{r['fold']}"]={k:float(v) for k,v in r.items() if k not in('dataset','fold') and v!=''}
    for ds,f in out.items():
        keys=next(iter(f.values())).keys()
        f['mean']={k:st.mean(v[k] for kk,v in f.items() if kk.startswith('fold')) for k in keys}
        f['n_folds']=sum(kk.startswith('fold') for kk in f)
    return out
R='benchmark_runs/c0_target_aligned_norman_newsplit_20261004'
ks=['test/pseudo_bulked_delta_pcc_de','test/de_mse','test/pseudo_bulked_pcc_de','test/singflip_percentage_de','test/mse','test/pseudo_bulked_delta_pcc','test/signflip_percentage','test/wass2_dist','test/sinkhorn_dist']
nor={}
for k in range(5):
    m=json.load(open(f'{R}/runs/norman/c0_target_aligned/fold_{k}/ot_gene_pert_metrics.json'))
    nor[f'fold_{k}']={x:m[x] for x in ks}
nor['mean']={x:st.mean(nor[f'fold_{k}'][x] for k in range(5)) for x in ks}
nor['n_folds']=5
out={
 'model':'C0-TA (C0 = retrieval_composed_delta_entmax_retrieval_pretrain_deweighted_v2 + ot_gene_pert_target_aligned_bank + ot_gene_pert_target_self_knockdown)',
 'generated':'2026-10-05',
 'native_scope':{
   'description':'main.py test metrics; only held-out conditions whose target gene is a measured feature are scored. Not comparable to TxPert numbers.',
   'source':{'adamson/k562/rpe1':'~/c0ta_results/c0ta_native_scores.csv (runs in benchmark_runs/c0_target_aligned_20260928/runs)',
             'norman':f'{R}/runs/norman/c0_target_aligned/fold_k/ot_gene_pert_metrics.json'},
   'results':{**load(f'{H}/c0ta_results/c0ta_native_scores.csv'),'norman':nor}},
 'txpert_convention_scope':{
   'description':'Re-scored with fast_retrieval_lab_20260928/rescore_c0_txpert_convention.py: all embeddable held-out conditions, raw h5ad, all control cells, evaluator top-20 DE genes. Use for TxPert/scLAMBDA/TAR comparisons.',
   'source':'~/c0ta_results/c0ta_txpert_convention_rescored.csv',
   'results':load(f'{H}/c0ta_results/c0ta_txpert_convention_rescored.csv'),
   'missing':['norman (not yet re-scored)']},
 'norman_notes':[
   'Norman uses the new split norman/fold_k.json (== norman_orientation_fixed_20260919 splits), 105 single-gene perturbations, 75/9/21 train/val/test per fold.',
   f'Run on a relabelled copy of the Norman h5ad ({R}/data/norman_xctrl_relabelled.h5ad): ctrl+X conditions renamed X+ctrl to match the pipeline and the precomputed DE keys; split names flipped accordingly; membership unchanged.',
   'Norman is CRISPRa. The self-knockdown ratio rho_b = self_effect / max(ctrl[target], 1e-3) explodes for targets near-silent in control (median 4.2, 12/105 > 100, max 1595 for HES7). Fold 3 blew up (MSE 0.349, DE-MSE 59.7, W2 24.2), dominating MSE/DE-MSE/W2 means. Treat Norman C0-TA as a failure case of the knockdown term, not a tuned result.',
   'No plain-C0 baseline exists on the new Norman split yet.']}
json.dump(out,open(f'{H}/co-ta_results.json','w'),indent=2)
print({s:list(out[s]['results']) for s in ('native_scope','txpert_convention_scope')})
EOF

# ---- recorded output (truncated) ----
# {'native_scope': ['adamson', 'replogle_k562_essential', 'replogle_rpe1_essential', 'norman'], 'txpert_convention_scope': ['adamson', 'replogle_k562_essential', 'replogle_rpe1_essential']}
