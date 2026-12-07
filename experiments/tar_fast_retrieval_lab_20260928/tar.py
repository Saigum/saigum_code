"""Target-Aligned Retrieval (TAR): learned multi-source delta retrieval.

pred_delta(q) = gamma * sum_b w_qb * Bc_b + selfterm(q)
  w_q = softmax_or_entmax( sum_k theta_k * z(s_k(q, .)) / tau )
  Bc  = bank deltas with each item's own-target spike removed
  selfterm(q) puts sum_b w_qb * rho_b * ctrl[a_q] at the query's own target
  gene a_q, where rho_b is bank item b's relative self-knockdown.

All parameters are fit by leave-one-out on the training bank (query row i
excluded from its own retrieval and from every bank-derived similarity).
"""
import numpy as np
import torch

from methods import Sims


def zrow(S):
    mu = S.mean(1, keepdims=True)
    sd = S.std(1, keepdims=True)
    return (S - mu) / np.maximum(sd, 1e-8)


def source_mats(F, S, qgenes, loo, sources):
    mats = []
    for s in sources:
        if s == "resp":
            M = S.resp(qgenes, loo=loo)
        elif s == "coexp":
            M = S.coexp(qgenes)
        elif s == "eoq":
            M = S.effect_on_query(qgenes, loo=loo)
        else:
            M = S.emb(s, qgenes)
        if loo:
            M = M.copy()
            np.fill_diagonal(M, np.nan)
            mu = np.nanmean(M, 1, keepdims=True)
            sd = np.nanstd(M, 1, keepdims=True)
            M = (M - mu) / np.maximum(sd, 1e-8)
            M = np.nan_to_num(M, nan=0.0)
        else:
            M = zrow(M)
        mats.append(M)
    return np.stack(mats, 0).astype(np.float32)  # K x nq x nb


def entmax15_t(X, iters=40):
    X = X / 2.0
    mx = X.max(-1, keepdim=True).values
    lo, hi = mx - 1.0, mx
    for _ in range(iters):
        t = (lo + hi) / 2
        s = torch.clamp(X - t, min=0).pow(2).sum(-1, keepdim=True)
        lo = torch.where(s >= 1, t, lo)
        hi = torch.where(s < 1, t, hi)
    p = torch.clamp(X - lo, min=0).pow(2)
    return p / p.sum(-1, keepdim=True)


def pearson_t(a, b):
    a = a - a.mean(-1, keepdim=True)
    b = b - b.mean(-1, keepdim=True)
    return (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1) + 1e-8)


class TAR:
    def __init__(self, F, sources, agg="soft", self_mode="retrieved", device="cuda",
                 prf=False, mean_mix=False, mlp=0, self_tau=False):
        self.F, self.sources, self.agg, self.self_mode = F, sources, agg, self_mode
        self.prf, self.mean_mix, self.mlp, self.self_tau = prf, mean_mix, mlp, self_tau
        self.dev = torch.device(device if torch.cuda.is_available() else "cpu")
        self.S = Sims(F)
        S = self.S
        rho = S.self_eff / np.maximum(F.tr_ctrl[np.clip(S.tgt, 0, None)], 1e-3)
        rho = np.where(np.isfinite(rho), rho, np.nanmedian(rho))
        self.rho = rho.astype(np.float32)
        self.Bc = torch.tensor(S.Bc, device=self.dev)
        self.rho_t = torch.tensor(self.rho, device=self.dev)
        K = len(sources)
        self.theta = torch.zeros(K, device=self.dev, requires_grad=True)
        self.log_tau = torch.tensor(np.log(0.5), device=self.dev, requires_grad=True)
        self.log_gamma = torch.tensor(0.0, device=self.dev, requires_grad=True)
        self.self_scale = torch.tensor(1.0, device=self.dev, requires_grad=True)
        self.extra = []
        Bn = self.Bc - self.Bc.mean(1, keepdim=True)
        self.Bn = Bn / (Bn.norm(dim=1, keepdim=True) + 1e-8)
        self.bank_mean = self.Bc.mean(0)
        if prf:
            self.eta = torch.tensor(0.0, device=self.dev, requires_grad=True)
            self.extra.append(self.eta)
        if mean_mix:
            self.delta_mix = torch.tensor(0.0, device=self.dev, requires_grad=True)
            self.extra.append(self.delta_mix)
        if mlp:
            g = torch.Generator().manual_seed(0)
            self.W1 = (torch.randn(K, mlp, generator=g) * 0.1).to(self.dev).requires_grad_(True)
            self.b1 = torch.zeros(mlp, device=self.dev, requires_grad=True)
            self.W2 = (torch.randn(mlp, generator=g) * 0.1).to(self.dev).requires_grad_(True)
            self.extra += [self.W1, self.b1, self.W2]
        if self_tau:
            self.log_tau_self = torch.tensor(np.log(0.5), device=self.dev, requires_grad=True)
            self.extra.append(self.log_tau_self)

    def _forward(self, Sm, a_idx, ctrl, mask=None):
        th = torch.softmax(self.theta, 0) if len(self.sources) > 1 else torch.ones(1, device=self.dev)
        lin = (th[:, None, None] * Sm).sum(0)
        if self.mlp:
            h = torch.relu(torch.einsum("kqb,kh->qbh", Sm, self.W1) + self.b1)
            lin = lin + h @ self.W2
        norm = lambda W: torch.softmax(W, -1) if self.agg == "soft" else entmax15_t(W)
        def weights(base, log_tau):
            sc = base / torch.exp(log_tau)
            if mask is not None:
                sc = sc.masked_fill(~mask, -1e4)
            return norm(sc)
        W = weights(lin, self.log_tau)
        if self.prf:
            P0 = W @ self.Bc
            P0 = P0 - P0.mean(1, keepdim=True)
            P0 = P0 / (P0.norm(dim=1, keepdim=True) + 1e-8)
            fb = P0 @ self.Bn.T
            fb = (fb - fb.mean(1, keepdim=True)) / (fb.std(1, keepdim=True) + 1e-8)
            W = weights(lin + self.eta * fb, self.log_tau)
        P = torch.exp(self.log_gamma) * (W @ self.Bc)
        if self.mean_mix:
            P = P + self.delta_mix * self.bank_mean
        if self.self_mode != "none":
            if self.self_mode == "retrieved":
                Ws = weights(lin, self.log_tau_self) if self.self_tau else W
                r = Ws @ self.rho_t
            else:
                r = torch.full((len(a_idx),), float(np.median(self.rho)), device=self.dev)
            ok = a_idx >= 0
            a_ok = a_idx[ok]
            P = P.clone()
            P[torch.arange(len(a_idx), device=self.dev)[ok], a_ok] = self.self_scale * r[ok] * ctrl[a_ok]
        return P, W

    def fit(self, epochs=300, lr=0.05, lam_all=50.0, lam_de=1.0, lam_pcc=1.0, lam_all_pcc=0.5, verbose=False):
        F = self.F
        Sm = torch.tensor(source_mats(F, self.S, F.bank_genes, True, self.sources), device=self.dev)
        n = len(F.bank_genes)
        mask = ~torch.eye(n, dtype=torch.bool, device=self.dev)
        target = torch.tensor(F.bank, device=self.dev)
        a_idx = torch.tensor(self.S.tgt, device=self.dev)
        ctrl = torch.tensor(F.tr_ctrl, device=self.dev)
        rows_ok = F.bank_eval_rows >= 0
        de = np.zeros((n, F.train_de.shape[1]), dtype=np.int64)
        de[rows_ok] = F.train_de[F.bank_eval_rows[rows_ok]]
        de_t = torch.tensor(de, device=self.dev)
        ok = torch.tensor(rows_ok, device=self.dev)
        params = [self.theta, self.log_tau, self.log_gamma, self.self_scale] + self.extra
        opt = torch.optim.Adam(params, lr=lr)
        ar = torch.arange(n, device=self.dev)[:, None]
        for ep in range(epochs):
            P, _ = self._forward(Sm, a_idx, ctrl, mask)
            l_all = ((P - target) ** 2).mean(1)
            Pd, Td = P[ar, de_t], target[ar, de_t]
            l_de = ((Pd - Td) ** 2).mean(1)
            l_pcc = 1 - pearson_t(Pd, Td)
            l_apcc = 1 - pearson_t(P, target)
            loss = (lam_all * l_all[ok].mean() + lam_de * l_de[ok].mean()
                    + lam_pcc * l_pcc[ok].mean() + lam_all_pcc * l_apcc[ok].mean())
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                self.log_tau.clamp_(np.log(0.01), np.log(5.0))
            if verbose and ep % 50 == 0:
                print(ep, float(loss), float(l_pcc[ok].mean()), float(torch.exp(self.log_tau)))
        return self

    @torch.no_grad()
    def predict(self, qgenes):
        F = self.F
        Sm = torch.tensor(source_mats(F, self.S, qgenes, False, self.sources), device=self.dev)
        a_idx = torch.tensor([F.gene_idx.get(g, -1) for g in qgenes], device=self.dev)
        ctrl = torch.tensor(F.tr_ctrl, device=self.dev)
        P, W = self._forward(Sm, a_idx, ctrl)
        return P.cpu().numpy(), W.cpu().numpy()

    def describe(self):
        th = torch.softmax(self.theta, 0).detach().cpu().numpy()
        return {
            "theta": dict(zip(self.sources, np.round(th, 3).tolist())),
            "tau": float(torch.exp(self.log_tau.detach())),
            "gamma": float(torch.exp(self.log_gamma.detach())),
            "self_scale": float(self.self_scale.detach()),
            **({"eta": float(self.eta.detach())} if self.prf else {}),
            **({"mean_mix": float(self.delta_mix.detach())} if self.mean_mix else {}),
        }
