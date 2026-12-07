# RECOVERED inline command from transcript /home2/saigum/.claude/projects/-scratch-saigum-DistributedscNOT/b23ef22e-079e-428a-861b-96c2eb952279.jsonl at 2026-10-05T09:17:07.443Z (gnode071). Aggregated TAR preds/tar_base/*.json into ~/tar_results.json (results section).
# Bash tool command, verbatim:
cd /scratch/saigum/DistributedscNOT/benchmark_runs/fast_retrieval_lab_20260928; python3 - <<'EOF'
import json, os, statistics as st
P='preds/tar_base'; H=os.path.expanduser('~')
dss=['adamson','norman','replogle_k562_essential','replogle_rpe1_essential']
def agg(folds):
    keys=sorted(set().union(*[set(v) for v in folds.values()])-{'n'})
    return {'mean':{k:st.mean(v[k] for v in folds.values()) for k in keys},
            'std':{k:st.stdev([v[k] for v in folds.values()]) for k in keys}}
res={}
for ds in dss:
    d={f:json.load(open(f'{P}/{ds}_fold{f}.json')) for f in range(5)}
    e={'n_folds':5,'folds':{str(f):{'describe':d[f]['describe'],'val':d[f]['val'],'test':d[f]['test'],**({'val_all':d[f]['val_all'],'test_all':d[f]['test_all']} if 'test_all' in d[f] else {})} for f in d}}
    e['native_test']=agg({f:d[f]['test'] for f in d}); e['native_val']=agg({f:d[f]['val'] for f in d})
    if all('test_all' in d[f] for f in d):
        e['txpert_convention_test']=agg({f:d[f]['test_all'] for f in d}); e['txpert_convention_test']['n_conditions_per_fold']=[d[f]['test_all']['n'] for f in d]
    res[ds]=e
out={
 'model':'TAR (Target-Aligned Retrieval), tag tar_base: all similarity sources, entmax-1.5, retrieved target-aligned self term (fast_retrieval_lab_20260928/run_tar.py)',
 'generated':'2026-10-05',
 'metric_keys':{'mse':'test/mse','de_mse':'test/de_mse','dpcc':'pseudo_bulked_delta_pcc','dpcc_de':'pseudo_bulked_delta_pcc_de','pcc_de':'pseudo_bulked_pcc_de','flip_de':'singflip_percentage_de','flip':'signflip_percentage'},
 'scopes':{'test/val (native)':'main.py data path, held-out conditions with measured target (build_cache.py)',
           'test_all/val_all (txpert_convention)':'all embeddable held-out conditions, TxPert evaluator conventions (build_cache_all.py); use for TxPert/C0/C0-TA comparisons'},
 'splits':{'adamson/replogle_k562_essential/replogle_rpe1_essential':'canonical 5-fold splits (retrieval_otgenepert_task_benchmark/splits)',
           'norman':'NEW split norman/fold_k.json via relabelled X+ctrl h5ad (benchmark_runs/c0_target_aligned_norman_newsplit_20261004/build_tar_cache_norman.py); native scope only, no TxPert-convention cache'},
 'provenance':{'adamson':'folds 0-4 from 2026-09-28','replogle_rpe1_essential':'folds 0-4 from 2026-09-28','replogle_k562_essential':'folds 0-2 from 2026-09-28; folds 3-4 run 2026-10-05 (caches built same day)','norman':'folds 0-4 run 2026-10-05'},
 'caveats':['No W2/EMD/Sinkhorn: run_tar.py produces pseudobulk deltas only (final_eval.py would be needed; only val runs exist).',
            'Norman: TAR learned self_scale ~0.03-0.07 (vs ~0.8-1.0 elsewhere), largely suppressing the CRISPRa self-term blow-up seen in C0-TA.',
            'All test metrics; TAR hyperparameters are fit by LOO on train only.'],
 'results':res}
json.dump(out,open(f'{H}/tar_results.json','w'),indent=2)
for ds,e in res.items():
    m=e['native_test']['mean']; t=e.get('txpert_convention_test',{}).get('mean')
    print(ds,'native DEdPCC %.3f DEMSE %.3f MSE %.4f dPCC %.3f'%(m['dpcc_de'],m['de_mse'],m['mse'],m['dpcc']), '| txconv DEdPCC %.3f DEMSE %.3f MSE %.4f dPCC %.3f'%(t['dpcc_de'],t['de_mse'],t['mse'],t['dpcc']) if t else '')
    print('   self_scale', [round(e['folds'][str(f)]['describe']['self_scale'],3) for f in range(5)])
EOF

# ---- recorded output (truncated) ----
# adamson native DEdPCC 0.921 DEMSE 0.072 MSE 0.0029 dPCC 0.836 | txconv DEdPCC 0.921 DEMSE 0.072 MSE 0.0029 dPCC 0.837
#    self_scale [0.976, 0.93, 0.929, 0.881, 0.953]
# norman native DEdPCC 0.602 DEMSE 0.216 MSE 0.0027 dPCC 0.511 
#    self_scale [0.06, 0.041, 0.066, 0.045, 0.028]
# replogle_k562_essential native DEdPCC 0.809 DEMSE 0.082 MSE 0.0049 dPCC 0.582 | txconv DEdPCC 0.759 DEMSE 0.077 MSE 0.0048 dPCC 0.577
#    self_scale [0.787, 0.803, 0.787, 0.811, 0.774]
# replogle_rpe1_essential native DEdPCC 0.791 DEMSE 0.080 MSE 0.0088 dPCC 0.681 | txconv DEdPCC 0.755 DEMSE 0.083 MSE 0.0091 dPCC 0.667
#    self_scale [0.756, 0.757, 0.755, 0.741, 0.769]
