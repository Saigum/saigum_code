import sys, json, numpy as np
from lab import *
from tar import TAR
ds = sys.argv[1]; folds=[int(x) for x in sys.argv[2].split(',')]
cfgs = json.loads(sys.argv[3]) if len(sys.argv)>3 else None
c0 = json.load(open('c0_folds.json'))
F0 = Fold(ds, folds[0])
allsrc = ['hig2vec','llm','string'] + (['go'] if 'go' in F0.embs else []) + ['coexp','resp','eoq']
if cfgs is None:
    cfgs = [dict(sources=['hig2vec'],agg='soft',self_mode='none'),
            dict(sources=['hig2vec'],agg='soft',self_mode='retrieved'),
            dict(sources=allsrc,agg='soft',self_mode='none'),
            dict(sources=allsrc,agg='soft',self_mode='retrieved'),
            dict(sources=allsrc,agg='entmax',self_mode='retrieved'),
            dict(sources=[s for s in allsrc if s not in ('resp','eoq')],agg='soft',self_mode='retrieved')]
res = {}
for ci,cfg in enumerate(cfgs):
    agg=[]
    for fold in folds:
        F = Fold(ds, fold)
        t = TAR(F, **cfg).fit()
        P,_ = t.predict(F.test_genes); mt = metrics(P, *F.split('test')[1:])
        Pv,_ = t.predict(F.val_genes); mv = metrics(Pv, *F.split('val')[1:])
        agg.append((mv, mt))
        c = c0[f'{ds}_{fold}']
        print(f"[{ci}] f{fold} VAL dpcc_de={mv['dpcc_de']:.3f} TEST {fmt(mt)} | C0 dpcc_de={c['test/pseudo_bulked_delta_pcc_de']:.3f} dpcc={c['test/pseudo_bulked_delta_pcc']:.3f} demse={c['test/de_mse']:.3f} | {t.describe()}", flush=True)
    keys=['mse','de_mse','dpcc','dpcc_de','pcc_de','flip_de']
    print(f"[{ci}] {cfg} MEAN TEST", ' '.join(f"{k}={np.mean([a[1][k] for a in agg]):.4f}" for k in keys), '| VAL dpcc_de', f"{np.mean([a[0]['dpcc_de'] for a in agg]):.4f}", flush=True)
