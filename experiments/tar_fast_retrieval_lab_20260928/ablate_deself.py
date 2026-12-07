import numpy as np, torch
from lab import Fold, metrics
from tar import TAR
from run_tar import all_sources
K=['mse','de_mse','dpcc','dpcc_de','pcc_de','flip_de']
FOLDS={'adamson':[0,1,2,3,4],'replogle_k562_essential':[0,1,2],'replogle_rpe1_essential':[0,1,2,3,4]}
for ds,folds in FOLDS.items():
    res={v:[] for v in ['raw_noself','clean_noself','clean_self']}
    for f in folds:
        F=Fold(ds,f)
        for v in res:
            t=TAR(F,sources=all_sources(F),agg='entmax',self_mode='none' if 'noself' in v else 'retrieved')
            if v=='raw_noself': t.Bc=torch.tensor(F.bank,device=t.dev)
            t.fit()
            res[v].append(metrics(t.predict(F.test_genes)[0],*F.split('test')[1:]))
    for v,ms in res.items():
        print(f"{ds[:12]:12s} {v:13s} n_folds={len(ms)} "+' '.join(f"{k}={np.mean([m[k] for m in ms]):.4f}" for k in K),flush=True)
