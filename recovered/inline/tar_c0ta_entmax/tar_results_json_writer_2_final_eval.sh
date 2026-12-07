# RECOVERED inline command from transcript /home2/saigum/.claude/projects/-scratch-saigum-DistributedscNOT/b23ef22e-079e-428a-861b-96c2eb952279.jsonl at 2026-10-05T12:06:35.186Z (gnode071). Added final_eval_native (add/shrink0.3) to ~/tar_results.json; Norman TAR table column comes from final_eval shrink0.3 test.
# Bash tool command, verbatim:
cd /scratch/saigum/DistributedscNOT/benchmark_runs/fast_retrieval_lab_20260928; python3 - <<'EOF'
import json, os, statistics as st
H=os.path.expanduser('~'); T=json.load(open(f'{H}/tar_results.json'))
KEYS=['test/mse','test/de_mse','test/pseudo_bulked_pcc','test/pseudo_bulked_pcc_de','test/pseudo_bulked_delta_pcc','test/pseudo_bulked_delta_pcc_de','test/signflip_percentage','test/singflip_percentage_de','test/wass2_dist','test/emd_dist','test/sinkhorn_dist','test/sliced_wasserstein_dist','test/mmd']
fe={}
for gen in ['add','shrink0.3']:
    fe[gen]={}
    for ds in ['adamson','norman','replogle_k562_essential','replogle_rpe1_essential']:
        folds={f:json.load(open(f'final_eval/tar_base__{gen}/test/{ds}_fold{f}.json')) for f in range(5)}
        fe[gen][ds]={'n_folds':5,'folds':{str(f):folds[f] for f in folds},
            'mean':{k:st.mean(folds[f][k] for f in folds) for k in KEYS},
            'std':{k:st.stdev([folds[f][k] for f in folds]) for k in KEYS},
            'n_scored_conditions':[folds[f]['test/n_scored_conditions'] for f in folds],
            'n_missing_predictions':[folds[f]['test/n_missing_predictions'] for f in folds]}
T['final_eval_native']=fe
T['final_eval_notes']=('final_eval.py (native/main.py scope, same metric code as main.py incl. compute_distribution_metrics). Predicted cells = sampled control cells + TAR delta. '
 'add: x + delta (keeps control variability, untuned). shrink0.3: (ctrl_mu+delta) + 0.3*(x-ctrl_mu) (README choice). Val fold-0 screen did not single out a generator: W2 favours shrink0.0 (collapsed cells), Sinkhorn mult/hybrid, SW add/hybrid. '
 'Generator affects only distributional metrics (and slightly MSE/PCC via sampling). Compare with C0-TA native rows in ~/co-ta_results.json. Norman uses the NEW split.')
T['caveats']=[c for c in T['caveats'] if not c.startswith('No W2')]
T['generated']='2026-10-05'
json.dump(T,open(f'{H}/tar_results.json','w'),indent=2)
C=json.load(open(f'{H}/co-ta_results.json'))['native']
cols=['test/mse','test/de_mse','test/pseudo_bulked_pcc','test/pseudo_bulked_pcc_de','test/pseudo_bulked_delta_pcc_de','test/wass2_dist','test/emd_dist','test/sinkhorn_dist']
fmt=lambda v: f"{v:.4f}" if abs(v)<10 else f"{v:.2f}"
for ds in ['adamson','norman','replogle_k562_essential','replogle_rpe1_essential']:
    print(ds,'| C0-TA |',' | '.join(fmt(C[ds]['mean'][k]) for k in cols))
    for g in ['add','shrink0.3']: print(ds,f'| TAR {g} |',' | '.join(fmt(fe[g][ds]['mean'][k]) for k in cols), '| n',fe[g][ds]['n_scored_conditions'], 'miss',sum(fe[g][ds]['n_missing_predictions']))
EOF

# ---- recorded output (truncated) ----
# adamson | C0-TA | 0.0053 | 0.1298 | 0.9911 | 0.9712 | 0.8241 | 22.31 | 22.05 | 9763.26
# adamson | TAR add | 0.0031 | 0.0730 | 0.9947 | 0.9818 | 0.9186 | 28.58 | 28.25 | 9294.23 | n [14, 15, 13, 16, 17] miss 0
# adamson | TAR shrink0.3 | 0.0030 | 0.0720 | 0.9950 | 0.9820 | 0.9204 | 22.99 | 22.72 | 9304.63 | n [14, 15, 13, 16, 17] miss 0
# norman | C0-TA | 0.0740 | 12.34 | 0.9738 | 0.8868 | 0.5687 | 15.99 | 15.78 | 9255.24
# norman | TAR add | 0.0028 | 0.2167 | 0.9923 | 0.9043 | 0.5939 | 17.41 | 17.18 | 7627.73 | n [19, 20, 20, 21, 20] miss 0
# norman | TAR shrink0.3 | 0.0027 | 0.2157 | 0.9926 | 0.9050 | 0.6004 | 14.05 | 13.83 | 7501.69 | n [19, 20, 20, 21, 20] miss 0
# replogle_k562_essential | C0-TA | 0.0051 | 0.0819 | 0.9907 | 0.9455 | 0.7962 | 29.09 | 28.79 | 9735.05
# replogle_k562_essential | TAR add | 0.0065 | 0.0832 | 0.9881 | 0.9432 | 0.7869 | 39.04 | 38.74 | 9613.76 | n [75, 87, 80, 70, 87] miss 0
# replogle_k562_essential | TAR shrink0.3 | 0.0050 | 0.0818 | 0.9908 | 0.9447 | 0.8081 | 30.21 | 29.92 | 9917.08 | n [75, 87, 80, 70, 87] miss 0
# replogle_rpe1_essential | C0-TA | 0.0096 | 0.0782 | 0.9807 | 0.7334 | 0.7738 | 27.91 | 27.62 | 9531.56
# replogle_rpe1_essential | TAR add | 0.0117 | 0.0821 | 0.9764 | 0.7161 | 0.7176 | 38.48 | 38.22 | 9549.51 | n [125, 148, 114, 121, 123] miss 0
# replogle_rpe1_essential | TAR shrink0.3 | 0.0091 | 0.0798 | 0.9817 | 0.7373 | 0.7815 | 29.23 | 28.97 | 9934.23 | n [125, 148, 114, 121, 123] miss 0
