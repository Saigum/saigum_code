# CART: Coverage-Adaptive Retrieval of Transport Maps

## Honest objective

No untested model can be guaranteed to beat every competitor. CART is designed to
have a better chance than the current retrieval variants because it addresses the
main empirical failure directly: retrieval is beneficial when the response bank
contains good analogues, but it causes negative transfer when those analogues are
weak or inconsistent.

The proposed model is a single, prespecified model. It does not select a different
variant after seeing each dataset's test results.

## Central idea

For every observed training perturbation $i$, store a control-to-treated
displacement field

$$
v_i(z) = T_i(z)-z,
$$

where $z=E_{\rm cell}(x)$ is a latent control-cell state. For an unseen query
perturbation $q$, construct several retrieval estimates using different
neighbourhood sizes. A reliability router combines them and can fall back to a
non-retrieval predictor when the response bank does not support the query.

The predicted latent displacement is

$$
\widehat d_q(z)
= \rho(q)\sum_{h=1}^{H}\pi_h(q)v_q^{(h)}(z)
+\bigl(1-\rho(q)\bigr)v_{\rm param}(z,e_q)
+\eta\,r_\theta\!\left(z,e_q-\bar e_q,v_{\rm ret}(z,q)\right),
$$

and

$$
\widehat y_q(x)=D_{\rm cell}\left(E_{\rm cell}(x)+\widehat d_q(E_{\rm cell}(x))\right).
$$

Here:

- $v_q^{(h)}$ is a response retrieved at bandwidth/head $h$;
- $\pi_h(q)$ chooses among local, soft, and broad retrieval;
- $\rho(q)$ is the estimated reliability of retrieval for this query;
- $v_{\rm param}$ is a no-retrieval fallback analogous to the current no-prior
  branch;
- $r_\theta$ is a small analogical correction based on the difference between
  the query embedding and the retrieved-neighbour embedding;
- $\eta$ is constrained or regularized so the correction cannot silently replace
  both retrieval and the fallback.

## 1. Response bank

### Recommended bank value: anchor displacement fields

Choose $A$ representative control-state anchors $c_a$ in latent space. For each
training perturbation $i$, estimate an entropic OT coupling between the control
anchors and treated cells, and store its barycentric displacements

$$
U_{i,a}=b_{i,a}-c_a.
$$

For a cell state $z$, interpolate over anchors:

$$
h_a(z)=\operatorname{softmax}_a
\left(-\frac{\lVert z-c_a\rVert^2}{\sigma_x^2}\right),
\qquad
v_i(z)=\sum_a h_a(z)U_{i,a}.
$$

This makes the retrieved response cell-state-dependent. A simpler first
implementation may use the current pseudobulk `bank_deltas`; every other part of
CART remains the same. That version should be called CART-Delta, while the full
model is CART-Map.

## 2. Response-supervised retrieval keys

Encode every perturbation source and combine it into a query key $k_q$. Train the
key geometry to reproduce similarity between observed response fields rather
than semantic similarity alone:

$$
D_{ij}^{\rm map}
=\sum_a m_a\lVert U_{i,a}-U_{j,a}\rVert_2^2,
\qquad
S^*_{ij}=\exp(-D_{ij}^{\rm map}/\sigma_m^2).
$$

Use a ranking-aware metric objective:

$$
\mathcal L_{\rm metric}
=\operatorname{MSE}\bigl(\cos(k_i,k_j),S^*_{ij}\bigr)
+\lambda_{\rm rank}\mathcal L_{\rm contrastive}.
$$

The contrastive term matters because prediction depends more on retrieving the
correct local neighbours than on reproducing every entry of the response Gram
matrix.

## 3. Multi-bandwidth retrieval

A fixed top-$k$ or temperature cannot be optimal for both dense and sparse parts
of the response bank. CART computes several retrieval heads from one similarity
vector $s_i(q)$:

$$
w_i^{(h)}(q)
=\operatorname{softmax}_i\left(s_i(q)/\tau_h\right),
$$

with a small fixed set such as

$$
\tau_h\in\{0.03,0.10,0.30,1.0\}.
$$

Add one hard top-$k$ head and one global-mean head. For transport fields,

$$
U_q^{(h)}=\sum_iw_i^{(h)}(q)U_i,
\qquad
v_q^{(h)}(z)=\sum_a h_a(z)U_{q,a}^{(h)}.
$$

The heads contain the useful behavior of the current hard composed-delta, soft
retrieval, and broad/uniform variants without training separate full models.

## 4. Coverage and reliability router

The router must not use the unknown query response. Its features are available
at inference:

$$
c(q)=\left[
\max_i s_i,
s_{(1)}-s_{(2)},
H(w),
N_{\rm eff},
D_{\rm donor},
A_{\rm source},
Q_{\rm OT}
\right].
$$

The terms are:

- maximum similarity;
- top-one versus top-two similarity margin;
- retrieval entropy $H(w)$;
- effective neighbour count $N_{\rm eff}=1/\sum_iw_i^2$;
- disagreement between retrieved donor response fields;
- agreement between embedding sources;
- OT quality of the retrieved donor maps.

The router predicts

$$
\pi(q)=\operatorname{softmax}(G_{\rm head}[c(q),k_q]),
\qquad
\rho(q)=\sigma(G_{\rm reliability}[c(q),k_q]).
$$

High-confidence queries use a sharp local retrieval head. Queries with several
consistent neighbours use a softer head. Unsupported or contradictory queries
receive small $\rho$ and fall back to $v_{\rm param}$.

## 5. Analogical residual

Let

$$
\bar e_q=\sum_iw_i(q)e_i
$$

be the embedding of the retrieved analogues. Instead of asking a generic residual
network to relearn the entire perturbation response, predict only the edit from
the retrieved analogues to the query:

$$
r_\theta=r_\theta(z,e_q-\bar e_q,v_{\rm ret}(z,q)).
$$

Regularize the correction according to coverage:

$$
\mathcal L_{\rm correction}
=\mathbb E_{q,z}\left[
\rho(q)\lVert r_\theta\rVert_2^2
\right].
$$

When retrieval confidence is high, the correction is forced to remain small.
When coverage is weak, the parametric fallback, rather than an unconstrained
retrieval correction, carries most of the prediction.

## 6. Cross-fitted router training

This is the most important component. For each training perturbation $p$, create
an artificial unseen-perturbation episode:

1. Remove $p$ and equivalent conditions from the response bank.
2. Compute every retrieval head and the parametric fallback.
3. Predict the held-out treated population for $p$.
4. Compute a population loss for each expert without exposing that loss as a
   router feature.
5. Train the router to predict which expert is reliable from coverage features
   alone.

For expert $h$, use

$$
L_h(p)
=\lambda_{\rm OT}S_\varepsilon(\widehat P_p^{(h)},P_p)
+\lambda_\Delta\bigl(1-\operatorname{corr}(\widehat\Delta_p^{(h)},\Delta_p)\bigr)
+\lambda_{\rm cov}\lVert\widehat\Sigma_p^{(h)}-\Sigma_p\rVert_F^2.
$$

Define the oracle routing target only during training:

$$
\pi_h^*(p)
=\frac{\exp(-L_h(p)/\tau_g)}{\sum_j\exp(-L_j(p)/\tau_g)}.
$$

Train the head router using

$$
\mathcal L_{\rm route}
=\operatorname{KL}(\pi^*(p)\Vert\pi(p)).
$$

The reliability target is whether the best retrieval estimate improves upon the
parametric fallback:

$$
y_\rho(p)=
\mathbf 1\left[\min_h L_h(p)<L_{\rm param}(p)-\epsilon\right].
$$

Add a conservative regret penalty:

$$
\mathcal L_{\rm safe}
=\max\left(0,L_{\rm CART}(p)-L_{\rm param}(p)+m\right).
$$

This explicitly penalizes retrieval-induced degradation on cross-fitted training
queries. It is the mechanism intended to prevent the Adamson-type failure.

## 7. Complete objective

$$
\mathcal L
=\mathcal L_{\rm prediction}
+\lambda_m\mathcal L_{\rm metric}
+\lambda_r\mathcal L_{\rm route}
+\lambda_s\mathcal L_{\rm safe}
+\lambda_c\mathcal L_{\rm correction}.
$$

`L_prediction` should combine Sinkhorn divergence and perturbation delta
correlation. MSE may remain an auxiliary metric but should not be the only
population-training objective for unpaired cells.

## 8. Why CART targets the observed failure pattern

| Existing result pattern | CART response |
|---|---|
| Hard composed delta is the most consistent complete model | Hard local retrieval is retained as an expert. |
| Soft retrieval-only is stronger on Norman and K562 | Soft multi-neighbour heads are available to the router. |
| Metric-pretrained retrieval is strongest on Adamson | Keys are trained directly against response-map similarity. |
| Retrieval sometimes hurts relative to no-prior | The reliability gate can select the parametric fallback. |
| Uniform/broad fusion is competitive on RPE1 | A broad/global retrieval head is included. |
| Mean deltas do not carry cellular heterogeneity | CART-Map retrieves cell-state-dependent displacement fields. |
| A generic residual can ignore retrieval | The correction predicts only the query-versus-neighbour edit and is norm-regularized. |

The model class contains the strongest current behaviours as nested cases:

- $\rho=0$: no-retrieval fallback;
- $\rho=1$ with a sharp head: hard composed retrieval;
- $\rho=1$ with a moderate-temperature head: soft retrieval;
- selection of the broad head: global/uniform response prior.

The hypothesis class therefore contains the current best variants, but superior
test performance still depends on whether the cross-fitted router generalizes.

## 9. Minimal implementation sequence

### Phase 1: CART-Delta

Reuse the current `[bank, genes]` pseudobulk delta tensor.

1. Compute four softmax temperatures plus hard top-$k$ and global-mean heads.
2. Add coverage statistics and a scalar reliability router.
3. Reuse the current composed-delta refiner as the analogical correction.
4. Train with leave-one-perturbation-out episodes and the safe-fallback loss.
5. Compare against hard composed delta, no-prior, and frozen-embedding kernel
   regression.

This is the fastest test of the central routing hypothesis.

### Phase 2: CART-Map

Replace mean deltas with anchor displacement fields and add covariance or
distribution losses. This is the version with the strongest methodological and
distributional claim.

## 10. Required ablations

- fixed hard retrieval versus multi-bandwidth retrieval;
- router versus uniform averaging of heads;
- router without coverage features;
- router without cross-fitting;
- removal of the no-retrieval fallback;
- removal of the safe-regret loss;
- generic residual versus analogical residual;
- delta bank versus transport-map bank;
- response-supervised keys versus frozen semantic keys;
- shuffled response-bank values as a negative control.

## 11. Falsifiable success criteria

CART should not be declared successful merely because a different configuration
wins on each dataset. Before test evaluation, freeze one configuration and require:

1. improvement over hard composed delta on the aggregate of cross-fitted
   validation perturbations;
2. non-inferiority to the no-prior fallback on every dataset within a predefined
   margin;
3. improvement over the strongest non-retrieval competitor on a majority of
   perturbation-level paired comparisons, not only fold means;
4. lower failure rate in the lowest-coverage query quartile;
5. improved covariance or subpopulation metrics for CART-Map relative to
   CART-Delta.

If CART-Delta cannot reliably beat hard composed delta under this protocol, the
transport-map implementation should not be assumed to rescue it automatically.
