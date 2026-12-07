# Entmax Retrieval Hypernetwork: Model Ideation

## Executive conclusion

An Entmax-retrieved delta followed by a learned signed residual is not a fundamentally new model if composed-delta already implements that pattern. A gate can improve regularization and out-of-distribution behavior, but it does not create conceptual novelty.

The more distinct and scientifically interesting direction is a hypernetwork that generates a **perturbation-specific transformation or retrieval operator**, rather than another additive delta vector. The most promising version is program-wise retrieval: an unseen perturbation may retrieve different biological response programs from different observed perturbations, with a low-capacity hypernetwork controlling how those programs are selected and transformed.

The proposal should first be justified using an oracle analysis. If different response programs genuinely require different retrieved neighbors, a program-wise hypernetwork has a useful job to perform. If they do not, the extra architecture is unlikely to improve performance.

## Why Entmax plus a gated signed residual is insufficiently distinct

Suppose the model predicts

$$
\widehat{\Delta}_q
=
\Delta_q^{\mathrm{Entmax}}
+
g_q r_\theta(z_q),
$$

where $z_q$ is the query-gene representation, $r_\theta$ is a signed residual, and $g_q$ controls its magnitude.

If composed-delta already combines an Entmax prediction with a learned signed correction, this is effectively the same model family. The gate may be useful for regularization, uncertainty control, or falling back to retrieval for distant queries, but the model is still retrieving an imperfect response and patching its output coordinates.

For a genuinely different hypernetwork, the generated object should be an operator or model parameterization that acts on a retrieved response, baseline state, or response-program representation.

## Response-program representation

The approaches below become more statistically plausible if pseudobulk deltas are first decomposed into a shared response and a small number of response programs:

$$
\Delta_i = \mu + B a_i + \epsilon_i,
$$

where:

- $\mu$ is a shared or context-specific perturbation response;
- $B$ is a response-program dictionary, learned using PCA, a constrained factorization, or an autoencoder;
- $a_i$ contains the program coefficients for perturbation $i$;
- $\epsilon_i$ is variation not represented by the selected programs.

Operating in this coefficient space reduces output dimensionality and separates the broadly shared perturbation response from perturbation-specific structure.

## Direction 1: Hypernetwork-generated transformation operator

Entmax first retrieves response-program coefficients:

$$
a_q^{\mathrm{ret}}
=
\sum_i w_{qi}a_i.
$$

The hypernetwork then generates a query-specific operator rather than an unconstrained response residual:

$$
A_q = h_\phi(z_q, e_c, \mathcal N_q),
$$

$$
\widehat a_q = A_q a_q^{\mathrm{ret}} + b_q,
$$

where $e_c$ represents cellular context and $\mathcal N_q$ is the retrieved neighborhood.

A capacity-controlled version is

$$
A_q
=
I + U\,\operatorname{diag}(h_\phi(z_q,e_c))V^\top.
$$

This is qualitatively different from adding a free delta. It allows the model to:

- amplify a retrieved response program;
- suppress a program that is inappropriate for the query;
- reverse a program's direction where biologically supported;
- transfer activation between related response programs;
- transform the same retrieved response differently across cellular contexts.

The low-rank form is important. Generating an unrestricted matrix would probably be unidentifiable and prone to overfitting with the available number of perturbations.

## Direction 2: Program-specific retrieval

Ordinary retrieval uses one set of weights for every output gene or response program:

$$
\widehat\Delta_q = \sum_i w_{qi}\Delta_i.
$$

This assumes that the perturbation most relevant for one biological process is equally relevant for every other process. That is unlikely to be universally true. The best source for a cell-cycle program may differ from the best source for an interferon, stress, metabolic, or apoptotic program.

Program-specific retrieval instead predicts

$$
\widehat a_{qk}
=
\sum_i w_{qik}a_{ik},
$$

where the neighbor weights vary across response programs $k$.

One formulation is

$$
s_{qik}
=
\frac{Q_k(z_q,e_c)^\top K_k(z_i)}{\tau_k},
$$

$$
w_{qik}
=
\operatorname{entmax}_i(s_{qik}),
$$

$$
\widehat a_{qk}
=
\alpha_{qk}\sum_i w_{qik}a_{ik}.
$$

The hypernetwork can generate the program-specific queries, temperatures, scaling factors, or low-rank transformations. This permits a single unseen perturbation to compose its response from different biological sources:

- a stress response from perturbation A;
- a cell-cycle response from perturbation B;
- a metabolic response from perturbation C;
- suppression or rescaling of an inappropriate program inherited from a retrieved neighbor.

Fully independent retrieval weights for every program would be too flexible. Programs should be grouped into a modest number of retrieval heads, or their weights should be generated through a shared low-rank parameterization.

Of the proposed directions, this has the best combination of biological interpretability, architectural distinctness, and connection to the existing retrieval family.

## Direction 3: Gene-conditioned intervention operator

Instead of predicting the final pseudobulk response, the model can learn how a genetic intervention acts on an initial cellular state:

$$
T_g(x) = x + F_{\theta_g}(x),
$$

$$
\theta_g = h_\phi(z_g,e_c).
$$

The hypernetwork generates low-rank parameters for the intervention function $F$. This separates:

1. the biological identity of the genetic intervention;
2. the baseline cellular state on which it operates.

This is a genuine analogue of generating an unseen-class model from its semantic representation. It is also considerably harder to identify. With only one pseudobulk response per gene in one context, many intervention operators can produce the same observed delta. This direction becomes defensible primarily when training jointly across multiple cell lines, states, doses, or time points.

The supplied transport-map paper, `2604.07671v1.pdf`, is cautionary here: recovering an underlying map requires sufficiently informative and diverse observations, and behavior outside observed support is not guaranteed. It does not directly justify learning a different intervention operator from one pseudobulk target for every gene.

## Direction 4: Retrieval-conditioned neural process

The retrieved perturbations can be treated as a local support set:

$$
\mathcal S_q
=
\{(z_i,\Delta_i,s_{qi}) : i\in\mathcal N_q\}.
$$

A permutation-invariant support encoder produces a local response model:

$$
\theta_q
=
h_\phi\left(
z_q,
\operatorname{SetEncoder}(\mathcal S_q),
e_c
\right).
$$

The generated model predicts a distribution over response-program coefficients or deltas. Unlike weighted retrieval, it can infer relationships among the retrieved examples—for example, that movement along a particular direction in gene-embedding space corresponds to stronger activation of one response program.

This resembles conditional neural-process or local meta-learning formulations. It provides a natural route to predictive uncertainty, although the generated output should still be constrained to a low-dimensional response representation.

## Recommended research hypothesis

The broad claim that a hypernetwork can generate unseen perturbation responses is too unconstrained for the current data regime. A narrower and more testable hypothesis is:

> An embedding- and context-conditioned hypernetwork can construct a low-rank, program-specific retrieval operator that composes the response of an unseen perturbation from different observed biological programs.

This makes a prediction that ordinary Entmax and composed-delta do not: **different components of one unseen response should require different retrieved perturbations or different transformations of the retrieved evidence.**

## Required oracle analysis

Before training a hypernetwork, test whether the hypothesized opportunity exists.

### Step 1: Factorize responses

Fit the response-program basis using only training perturbations. Avoid fitting PCA or another factorization on held-out responses.

### Step 2: Compute three oracle ceilings

For every held-out perturbation, compare:

1. the best single global convex mixture of training responses;
2. the best global signed mixture of training responses;
3. the best program-wise mixture, allowing different neighbors or weights for different response programs.

The oracle comparison should be performed under the same all-gene and DE-focused metrics used for model evaluation.

### Step 3: Interpret the gap

- If program-wise oracle retrieval substantially exceeds global retrieval, a program-specific hypernetwork has meaningful headroom.
- If a signed global oracle improves but program-wise retrieval does not, a simpler signed transformation may be sufficient.
- If neither oracle improves substantially over convex retrieval, the limiting factor is probably missing biological information rather than retrieval expressivity.
- If oracle performance is strong but a learned model fails, the limitation is sample efficiency, representation quality, or optimization.

### Step 4: Inspect biological consistency

For held-out perturbations, inspect whether different programs select biologically plausible source genes. The advantage should not arise solely from an overflexible oracle fitting expression noise.

## Objective assessment of novelty and risk

| Model | Conceptual novelty | Statistical risk | Expected value |
|---|---:|---:|---|
| Entmax plus gated signed residual | Low | Low to moderate | Safe engineering improvement, but overlaps composed-delta |
| Program-specific Entmax retrieval | Moderate to high | Moderate | Best initial research direction |
| Low-rank generated response operator | High | Moderate to high | Plausible if response programs are stable |
| Retrieval-conditioned neural process | High | High | Interesting, but requires careful regularization and uncertainty evaluation |
| Full generated intervention network | High | Very high | Likely underidentified without multiple contexts |

There is a real tension between novelty and expected benchmark performance. A simpler method may perform better even if it is less publishable as an architectural contribution. Conversely, generating a full intervention model may appear innovative while adding variance unsupported by the data.

## Dataset-specific expectations

The effective supervision for the mapping is the number of distinct training perturbations, not the number of cells. More cells improve the pseudobulk estimate but do not create additional gene-to-response pairs.

Consequently:

- **Dixit:** an expressive hypernetwork is not credible without substantial cross-dataset sharing or external supervision;
- **Adamson:** generated operators would require very strong structural restrictions;
- **Norman:** a low-rank or program-wise formulation may be testable, but overfitting remains a central risk;
- **Replogle K562 and RPE1:** these are the most credible datasets for demonstrating that a learned program-wise operator can generalize.

If models are shared across datasets, cellular context must be explicit. A gene-only hypernetwork incorrectly assumes that a gene embedding determines the same response in every cell line.

## Practical experiment sequence

To minimize experiments:

1. **Response-rank analysis:** determine whether perturbation-specific responses have a stable low-dimensional representation.
2. **Oracle retrieval comparison:** quantify the headroom from signed and program-wise composition.
3. **Program-wise Entmax with fixed programs:** learn a small number of grouped retrieval heads without a full hypernetwork.
4. **Embedding-conditioned low-rank operator:** add the hypernetwork only if the oracle and grouped-head model show consistent gains.
5. **Multi-context intervention operator:** attempt this only if multiple cell contexts provide enough observations to identify context-dependent action.

The third experiment is particularly important. If fixed or lightly learned program-specific retrieval cannot exploit the oracle gap, a larger hypernetwork is unlikely to solve the problem reliably.

## Relevant literature

- Changpinyo et al., [Predicting Visual Exemplars of Unseen Classes for Zero-Shot Learning](https://openaccess.thecvf.com/content_iccv_2017/html/Changpinyo_Predicting_Visual_Exemplars_ICCV_2017_paper.html). A close analogue for mapping semantic class representations to output-space prototypes.
- Ha et al., [HyperNetworks](https://openreview.net/references/pdf?id=rkpACe1lx). Defines the weight-generating hypernetwork formulation.
- Garnelo et al., [Conditional Neural Processes](https://proceedings.mlr.press/v80/garnelo18a.html). Relevant to treating retrieved examples as a support set defining a local predictor.
- Roohani et al., [GEARS](https://www.nature.com/articles/s41587-023-01905-6). Demonstrates the value of biological knowledge graphs for unseen genetic perturbation prediction.
- Yu and Welch, [PerturbNet](https://doi.org/10.1038/s44320-025-00131-3). Learns continuous perturbation-to-cell-state mappings while emphasizing limitations from sparse paired perturbation data.
- Pan et al., [Global cell-state and gene-program representations reveal conserved and context-specific perturbation responses of cells](https://www.biorxiv.org/content/10.64898/2026.05.16.725005v1). A closely related preprint using cell-state-conditioned mixtures of mappings from functional gene embeddings to expression-shift vectors.
- Molina and Zhang, [Perturbation response decomposition enables biologically aligned generalization to unseen perturbations and cellular contexts](https://www.biorxiv.org/content/10.64898/2026.07.24.740459v1). Supports decomposing global, perturbation-specific, context-specific, and interaction components rather than relying exclusively on architectural complexity.

The final two references are recent preprints and should be treated as directional evidence rather than settled validation.
