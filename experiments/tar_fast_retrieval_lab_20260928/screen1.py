import sys, numpy as np
from lab import *
from methods import *
ds, fold = sys.argv[1], int(sys.argv[2])
F = Fold(ds, fold); S = Sims(F)
rho = S.self_eff / np.maximum(F.tr_ctrl[S.tgt], 1e-3)
print(ds, fold, 'bank', F.bank.shape, 'rho pct', np.round(np.percentile(rho,[10,25,50,75,90]),3))
rho_med = np.median(rho)
def predict(split, src, tau, mode, agg='soft'):
    g, M, de, c = F.split(split)
    if src == 'mean':
        W = np.full((len(g), len(F.bank)), 1/len(F.bank))
    else:
        parts = src.split('+'); Ssum = 0
        for p in parts:
            if p == 'resp': Ssum = Ssum + S.resp(g)
            elif p == 'coexp': Ssum = Ssum + S.coexp(g)
            elif p == 'eoq': Ssum = Ssum + 0.2*S.effect_on_query(g)
            else: Ssum = Ssum + S.emb(p, g)
        W = (softmax_rows if agg=='soft' else entmax15_rows)(Ssum/len(parts), tau)
    B = F.bank if mode == 'raw' else S.Bc
    P = W @ B
    if mode == 'self':
        a = np.array([F.gene_idx[x] for x in g])
        P[np.arange(len(g)), a] = rho_med * F.tr_ctrl[a]
    return P, M, de, c
srcs = ['mean','hig2vec','llm','string'] + (['go'] if 'go' in F.embs else []) + ['coexp','resp','resp+hig2vec','resp+coexp','resp+string', 'resp+eoq']
for src in srcs:
    for mode in ['raw','self']:
        best=None
        for tau in ([1] if src=='mean' else [0.02,0.05,0.1,0.2,0.5]):
            mv = metrics(*predict('val',src,tau,mode))
            if best is None or mv['dpcc_de'] > best[0]['dpcc_de']: best=(mv,tau)
        mt = metrics(*predict('test',src,best[1],mode))
        print(f"{src:16s} {mode:4s} tau={best[1]:<5} VAL dpccde={best[0]['dpcc_de']:.3f} | TEST {fmt(mt)}")
