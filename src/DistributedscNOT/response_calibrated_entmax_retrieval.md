# Response-Calibrated Entmax Retrieval

## Motivation

The current retrieval implementation makes a global architectural choice:

- hard retrieval keeps a fixed top-$k$ set and applies softmax inside it;
- soft retrieval applies softmax over the complete response bank.

The experimental results suggest that neither decision is uniformly correct.
Some queries benefit from one or a few close analogues, whereas others benefit
from averaging several related responses. A fixed choice forces every query to
use the same retrieval regime.

A more elegant solution is to replace both branches with one adaptive sparse
probability transformation.

## Core formulation

Retain the current source-weighted perturbation similarity:

$$
s_i(q)=\sum_r a_r(q,X)
\cos\!\left(k_q^{(r)},k_i^{(r)}\right).
$$

Replace top-$k$ softmax and full-bank softmax with

$$
w(q)=\operatorname{entmax}_{\alpha}
\left(\frac{s(q)}{\tau}\right),
$$

then retrieve

$$
\widehat\Delta_q=\sum_iw_i(q)\Delta_i
$$

or, for the transport-map model,

$$
\widehat U_q=\sum_iw_i(q)U_i.
$$

This is one retrieval operator, not a router over separately trained models.

## Why it can be both hard and soft

Entmax maps scores to the probability simplex while allowing exact zeros. For
$\alpha\in(1,2]$, its weights have the form

$$
w_i
=\left[(\alpha-1)
\left(\frac{s_i}{\tau}-\theta\right)
\right]_+^{1/(\alpha-1)},
$$

where the threshold $\theta$ is chosen so that $\sum_iw_i=1$.

The threshold is query-dependent because it is computed from that query's score
vector. Therefore the support size changes automatically:

- if one similarity score is clearly separated, all other entries fall below
  the threshold and retrieval becomes exactly one-hot;
- if a few scores are close, it becomes a sparse soft combination;
- if many scores are comparable, it produces a broader soft combination.

No discrete mode decision is necessary.

The special cases clarify the connection:

$$
\alpha\rightarrow1 \quad\Longrightarrow\quad \text{softmax},
$$

$$
\alpha=2 \quad\Longrightarrow\quad \text{sparsemax}.
$$

An initial value such as $\alpha=1.5$ provides smoother gradients than
sparsemax while still producing exact sparsity. Either fix $\alpha=1.5$ or
learn one global scalar constrained to $[1.1,2.0]$. A global learned $\alpha$
does not create a router: the query-dependent score gaps still determine the
actual support size.

## Recommended model

Use entmax inside the current composed-delta model:

$$
\widehat y(x,q)
=f_{\rm ctrl}(x)
+\gamma\widehat\Delta_q
+\beta r_\theta(x,q,\widehat\Delta_q).
$$

The proposed model name is

```text
retrieval_composed_delta_entmax
```

Recommended initial configuration:

```text
alpha = 1.5
temperature = 0.2
retrieval support = full valid bank before entmax thresholding
self-match exclusion = enabled
```

Do not impose an additional top-$k$ truncation in the main model. Entmax should
be responsible for selecting its support. A large computational cap may be used
only if the bank becomes too large, and should be disclosed as an approximation.

## Response calibration is essential

Adaptive sparsity works only if similarity gaps reflect response relevance. The
current metric pretraining should therefore be strengthened.

For pseudobulk deltas, define response similarity

$$
S^*_{ij}=\cos(\Delta_i,\Delta_j).
$$

For transport fields, use

$$
D_{ij}^{\rm field}
=\sum_a m_a\lVert U_{i,a}-U_{j,a}\rVert_2^2,
\qquad
S^*_{ij}=\exp(-D_{ij}^{\rm field}/\sigma^2).
$$

Pretrain the retrieval keys with a combination of Gram matching and neighbour
ranking:

$$
\mathcal L_{\rm metric}
=\operatorname{MSE}\left(\cos(k_i,k_j),S^*_{ij}\right)
+\lambda_{\rm rank}\mathcal L_{\rm ranking}.
$$

The ranking component calibrates the local ordering and score margins that
entmax uses to decide whether retrieval should be hard or soft.

## Leave-one-perturbation-out training

During every training episode for perturbation $q$:

1. exclude $q$ and equivalent conditions from the response bank;
2. compute similarities against the remaining bank;
3. apply entmax once;
4. retrieve the response delta or displacement field;
5. optimize the prediction against the held-out treated population.

The prediction loss backpropagates through the nonzero entmax weights and into
the retrieval keys. This teaches the embedding space to create a large margin
when one donor should dominate, and a flatter group of scores when combining
several donors is useful.

For mean-delta retrieval, use

$$
\mathcal L
=\lambda_\Delta
\left(1-\operatorname{corr}(\widehat\Delta_q,\Delta_q)\right)
+\lambda_{\rm MSE}\lVert\widehat\Delta_q-\Delta_q\rVert_2^2
+\lambda_m\mathcal L_{\rm metric}.
$$

For distributional prediction, add Sinkhorn divergence between predicted and
observed treated populations.

## Optional response-coherence correction

The minimal model should use entmax alone. If semantic similarity still groups
neighbours with incompatible measured effects, add one value-aware score
correction rather than a router.

Let $r_i$ be a normalized response-delta or transport-field code and let
$\widetilde w=\operatorname{entmax}_\alpha(s/\tau)$. Compute

$$
c_i(q)=\sum_j\widetilde w_j\cos(r_i,r_j),
$$

and apply entmax a second time:

$$
w(q)=\operatorname{entmax}_\alpha
\left(\frac{s(q)+\lambda_c c(q)}{\tau}\right).
$$

When the high-similarity donors agree in response space, the coherence scores
allow a soft combination. When they represent conflicting response mechanisms,
the correction favours one coherent subset and makes retrieval sparser. This
uses only bank information available at inference.

Treat this as an ablation, not part of the first implementation.

## Implementation in the current code

The replacement belongs in
`RetrievalPriorSourcewiseLowRankModel._retrieve_from_similarity`.

Conceptually, replace

```python
if retrieval_mode == "topk":
    values, indices = topk(similarity, k)
    weights = softmax(values / temperature)
else:
    weights = softmax(similarity / temperature)
```

with

```python
masked_scores = similarity.masked_fill(~valid_mask, -inf)
weights = entmax_bisect(masked_scores / temperature, alpha=alpha)
retrieved = weights.unsqueeze(0) @ bank_values
```

If no external entmax package is desired, the threshold can be computed with a
differentiable bisection implementation. The implementation must return and log
the actual full-bank weights, not top-eight weights renormalized only for debug
display.

## Diagnostics

For every query, log:

- support size $|\{i:w_i>0\}|$;
- maximum retrieval weight;
- weight entropy;
- effective neighbour count $1/\sum_iw_i^2$;
- top retrieved condition names and full-bank weights;
- response disagreement among selected neighbours.

The key empirical test is whether support size correlates with the regime in
which hard or soft retrieval previously performed better.

## Required comparison

Use the same composed-delta backbone and compare only the retrieval operator:

| Variant | Operator |
|---|---|
| Hard baseline | fixed top-$k=8$ followed by softmax |
| Soft baseline | full-bank softmax |
| Sparse baseline | sparsemax, $\alpha=2$ |
| Proposed | entmax, $\alpha=1.5$ |
| Proposed learned | globally learned $\alpha\in[1.1,2]$ |

Hyperparameters must be selected using validation perturb not per-dataset test
performance. Report results by query support size as well as overall means.

## Expected advantage and limitation

This formulation is more elegant than a reliability router because hard and
soft behaviour emerge from one normalized retrieval equation. It is also a
small enough change that any gain can be attributed to the retrieval rule rather
than increased backbone capacity.

It still cannot guarantee improvement. If the learned similarity ordering is
wrong, adaptive sparsity will confidently select the wrong response. Response-
supervised metric calibration and leave-one-perturbation-out training are
therefore more important than adding further decoder capacity.

## Repository implementation

The implemented model type is `retrieval_composed_delta_entmax`. Its benchmark
preset uses fixed $\alpha=1.5$, temperature $0.2$, no top-$k$ cap, 50 bisection
iterations, 20 metric-pretraining epochs, and a neighbour-ranking coefficient
of $0.25$. The same model also supports a globally learned alpha through
`ot_gene_pert_learn_retrieval_alpha: true` and sparsemax through
`ot_gene_pert_retrieval_alpha: 2.0`.

Submit the fixed-split five-dataset train-and-inference benchmark with:

```bash
sbatch job_launch/run_entmax_retrieval_five_datasets.sbatch
```

Each fold writes `ot_gene_pert_model.pth`, `ot_gene_pert_metrics.json`, and
`retrieval_diagnostics.json`. The batch pipeline also aggregates folds and
creates `entmax_vs_nonretrieval.{csv,json,md}` against the non-retrieval rows in
`final_resultset/summary_metrics.csv`.
