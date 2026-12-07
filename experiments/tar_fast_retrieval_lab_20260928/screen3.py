import sys, json, numpy as np, time
from lab import *
from tar import TAR
ds = sys.argv[1]; folds=[int(x) for x in sys.argv[2].split(',')]
F0 = Fold(ds, folds[0])
allsrc = ['hig2vec','llm','string'] + (['go'] if 'go' in F0.embs else []) + ['coexp','resp','eoq']
base = dict(sources=allsrc, agg='entmax', self_mode='retrieved')
variants = {
 'base': ({}, {}),
 'prf': (dict(prf=True), {}),
 'mix': (dict(mean_mix=True), {}),
 'mlp': (dict(mlp=16), {}),
 'stau': (dict(self_tau=True), {}),
 'prf+stau': (dict(prf=True, self_tau=True), {}),
 'all': (dict(prf=True, mean_mix=True, mlp=16, self_tau=True), {}),
 'base_pcc3': ({}, dict(lam_pcc=3.0, lam_all_pcc=1.5)),
 'prf_pcc3': (dict(prf=True), dict(lam_pcc=3.0, lam_all_pcc=1.5)),
 'base_long': ({}, dict(epochs=800, lr=0.03)),
}
if len(sys.argv) > 3: variants = {k: variants[k] for k in sys.argv[3].split(',')}
keys=['mse','de_mse','dpcc','dpcc_de','pcc_de','flip_de']
for name,(mk,fk) in variants.items():
    vs, ts = [], []
    t0=time.time()
    for fold in folds:
        F = Fold(ds, fold) if fold != folds[0] else F0
        t = TAR(F, **base, **mk).fit(**fk)
        ts.append(metrics(t.predict(F.test_genes)[0], *F.split('test')[1:]))
        vs.append(metrics(t.predict(F.val_genes)[0], *F.split('val')[1:]))
    mv = {k: np.mean([v[k] for v in vs]) for k in keys}; mt = {k: np.mean([v[k] for v in ts]) for k in keys}
    print(f"{ds[:10]} {name:10s} VAL " + ' '.join(f"{k}={mv[k]:.4f}" for k in keys) + " || TEST " + ' '.join(f"{k}={mt[k]:.4f}" for k in keys) + f" ({time.time()-t0:.0f}s) {t.describe() if len(folds)==1 else ''}", flush=True)
