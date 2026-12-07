"""Retrieval components: similarity sources, target-aligned bank, aggregation.

Every quantity is built from the training bank (train condition deltas),
control cells, or prior gene embeddings. For leave-one-out (LOO) scoring on
the training bank, the query row is excluded from every bank-derived feature.
"""
import numpy as np


def _cos(A, B):
    A = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-8)
    B = B / np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-8)
    return A @ B.T


def deself_bank(F):
    """Bank with each item's own-target entry replaced by the mean effect of
    the other bank items on that gene (removes the self-knockdown spike) and
    the self effects returned separately."""
    B = F.bank.copy()
    tgt = np.array([F.gene_idx.get(g, -1) for g in F.bank_genes])
    self_eff = np.full(len(B), np.nan, dtype=np.float32)
    colsum = B.sum(0)
    for i, a in enumerate(tgt):
        if a < 0:
            continue
        self_eff[i] = B[i, a]
        B[i, a] = (colsum[a] - self_eff[i]) / max(len(B) - 1, 1)
    return B, tgt, self_eff


def gene_cols(M, idx):
    """Columns of M for gene indices; unmeasured (-1) genes give zero columns."""
    idx = np.asarray(idx)
    out = M[:, np.clip(idx, 0, None)].copy()
    out[:, idx < 0] = 0.0
    return out


class Sims:
    """Similarity matrices (queries x bank) from several sources."""

    def __init__(self, F):
        self.F = F
        self.Bc, self.tgt, self.self_eff = deself_bank(F)
        # response-profile matrix: bank rows x genes, self entries zeroed
        R = F.bank.copy()
        ok = self.tgt >= 0
        R[np.arange(len(R))[ok], self.tgt[ok]] = 0.0
        self.R = R
        # control co-expression gene features (standardized ctrl cells)
        X = F.ctrl_sub
        Xs = (X - X.mean(0)) / np.maximum(X.std(0), 1e-6)
        self.ctrl_z = Xs

    def emb(self, name, qgenes):
        E = self.F.embs[name]
        Q = E[[self.F.pert_idx[g] for g in qgenes]]
        Bm = E[[self.F.pert_idx[g] for g in self.F.bank_genes]]
        return _cos(Q, Bm)

    def coexp(self, qgenes):
        qa = [self.F.gene_idx.get(g, -1) for g in qgenes]
        Z = self.ctrl_z
        return (gene_cols(Z, qa).T @ gene_cols(Z, self.tgt)) / Z.shape[0]

    def resp(self, qgenes, loo=False):
        """Pearson correlation between the query gene's response column and
        each bank gene's response column across bank perturbations.
        If loo, query i is bank item i and row i is excluded."""
        R = self.R
        cols_q = [self.F.gene_idx.get(g, -1) for g in qgenes]
        Xq = gene_cols(R, cols_q)    # n x nq
        Xb = gene_cols(R, self.tgt)  # n x nb
        n = R.shape[0]
        if not loo:
            Zq = (Xq - Xq.mean(0)) / np.maximum(Xq.std(0), 1e-8)
            Zb = (Xb - Xb.mean(0)) / np.maximum(Xb.std(0), 1e-8)
            return Zq.T @ Zb / n
        out = np.zeros((len(qgenes), len(self.tgt)), dtype=np.float64)
        G = Xq.T @ Xb                # nq x nb
        sq, sb = Xq.sum(0), Xb.sum(0)
        qq, bb = (Xq ** 2).sum(0), (Xb ** 2).sum(0)
        m = n - 1
        for i in range(len(qgenes)):
            xi_q, xi_b = Xq[i, i], Xb[i]
            Sxy = G[i] - xi_q * xi_b
            Sx, Sy = sq[i] - xi_q, sb - xi_b
            Sxx, Syy = qq[i] - xi_q ** 2, bb - xi_b ** 2
            cov = Sxy - Sx * Sy / m
            vx = Sxx - Sx ** 2 / m
            vy = Syy - Sy ** 2 / m
            out[i] = cov / np.sqrt(np.maximum(vx * vy, 1e-16))
        return out

    def effect_on_query(self, qgenes, loo=False):
        """-R[b, q]: how strongly perturbing bank gene b lowers the query gene
        (standardized per query). Row i excluded under LOO by construction
        (R[i, q_i] is the zeroed self entry)."""
        cols_q = [self.F.gene_idx.get(g, -1) for g in qgenes]
        X = -gene_cols(self.R, cols_q).T      # nq x nb
        mu = X.mean(1, keepdims=True)
        sd = np.maximum(X.std(1, keepdims=True), 1e-8)
        return (X - mu) / sd


def softmax_rows(S, tau, mask=None):
    S = S / tau
    if mask is not None:
        S = np.where(mask, S, -np.inf)
    S = S - S.max(1, keepdims=True)
    W = np.exp(S)
    return W / W.sum(1, keepdims=True)


def entmax15_rows(S, tau, mask=None, iters=50):
    """alpha=1.5 entmax by bisection on each row."""
    X = S / tau
    if mask is not None:
        X = np.where(mask, X, -1e9)
    X = X / 2.0  # (alpha-1) * X with alpha = 1.5
    mx = X.max(1, keepdims=True)
    lo, hi = mx - 1.0, mx
    for _ in range(iters):
        t = (lo + hi) / 2
        p = np.clip(X - t, 0, None) ** 2
        s = p.sum(1, keepdims=True)
        lo = np.where(s >= 1, t, lo)
        hi = np.where(s < 1, t, hi)
    p = np.clip(X - lo, 0, None) ** 2
    return p / p.sum(1, keepdims=True)
