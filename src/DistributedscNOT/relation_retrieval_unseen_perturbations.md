# Relation Retrieval for Unseen Perturbation Response Prediction

## 1. Motivation

The current Entmax retriever treats each known perturbation as a memory item:

\[
\mathcal{M}_{\text{item}}=\{(e_i,d_i)\}_{i=1}^{N},
\]

where:

- \(e_i\) is the biological / perturbation embedding of perturbation \(i\),
- \(d_i\) is its measured pseudobulk response delta.

For an unseen query perturbation \(q\), standard item retrieval asks:

> Which known perturbations are most similar to \(q\)?

and then predicts a response using a weighted combination of their measured response deltas:

\[
\hat d_q=\sum_i w_i d_i.
\]

This is a sensible interpolation mechanism, but it has a limitation: the retrieval object is always a **known perturbation response**.

The proposed alternative is to retrieve **transformations between perturbations**.

Instead of asking:

> Which known perturbation looks like \(q\)?

we ask:

> Relative to a known anchor perturbation \(a\), which previously observed change between two known perturbations most resembles the change \(a\rightarrow q\)?

The method therefore performs **analogy-based retrieval**:

\[
A:B :: C:Q.
\]

The central hypothesis is:

\[
e_j-e_i \approx e_q-e_a
\quad\Longrightarrow\quad
d_j-d_i \text{ is informative about } d_q-d_a.
\]

This is not assumed to hold globally. The diagnostic experiments below are specifically intended to test whether it holds strongly enough, locally enough, or in a learnable transformed space to justify building the model.

---

# 2. Transformation: from item memory to relation memory

## 2.1 Original item memory

Suppose the training bank contains \(N\) known perturbations:

\[
\mathcal{M}_{\text{item}}
=
\left\{
(e_1,d_1),
(e_2,d_2),
\ldots,
(e_N,d_N)
\right\}.
\]

The existing Entmax-style retrieval computes similarity between an unseen query embedding \(e_q\) and known perturbation embeddings \(e_i\).

The retrieved prior is of the form

\[
d_{\text{ret}}
=
\sum_i w_i d_i,
\]

with nonnegative normalized retrieval weights.

---

## 2.2 Construct a relation memory

For every ordered pair of distinct known perturbations \(i\neq j\), construct:

\[
r^{(e)}_{ij}=e_j-e_i,
\]

and

\[
r^{(d)}_{ij}=d_j-d_i.
\]

Store the pair

\[
\left(r^{(e)}_{ij},r^{(d)}_{ij}\right).
\]

The relation bank is therefore

\[
\boxed{
\mathcal{M}_{\Delta}
=
\left\{
(e_j-e_i,\; d_j-d_i)
\right\}_{i\neq j}.
}
\]

With \(N\) observed perturbations this gives up to

\[
N(N-1)
\]

directed relations.

These relations are highly correlated, so they should **not** be interpreted as \(N(N-1)\) independent training examples. The advantage is instead that the model can observe many more examples of how differences in semantic space correspond to differences in response space.

---

# 3. Query-time relation retrieval

## 3.1 Choose an anchor

For an unseen perturbation \(q\), first choose one or several known anchor perturbations \(a\).

A simple first version is:

\[
a
=
\arg\max_i
\operatorname{sim}(e_q,e_i).
\]

A stronger version uses the top \(K_a\) semantic anchors.

For each anchor \(a\), compute the semantic displacement

\[
\boxed{
r^{(e)}_{q,a}=e_q-e_a.
}
\]

This represents:

> What semantic change is required to move from known perturbation \(a\) to unseen perturbation \(q\)?

---

## 3.2 Retrieve analogous transformations

Compare \(r^{(e)}_{q,a}\) against all known semantic relation vectors:

\[
r^{(e)}_{ij}=e_j-e_i.
\]

For example:

\[
s_{ij}^{(a)}
=
\cos
\left(
e_q-e_a,\;
e_j-e_i
\right).
\]

Turn these scores into sparse weights, for example using Entmax:

\[
\beta_{ij}^{(a)}
=
\operatorname{Entmax}
\left(
\frac{s_{ij}^{(a)}}{\tau}
\right).
\]

The retrieved response transformation is then

\[
\boxed{
\Delta \hat d_{q|a}
=
\sum_{i,j}
\beta_{ij}^{(a)}
(d_j-d_i).
}
\]

Finally, translate the anchor response:

\[
\boxed{
\hat d_{q|a}
=
d_a+
\Delta \hat d_{q|a}.
}
\]

This is the core relation-retrieval prediction.

---

# 4. Multiple anchors

Using only one anchor may be unstable.

Instead, choose the \(K_a\) nearest known perturbations:

\[
A(q)=\{a_1,\ldots,a_{K_a}\}.
\]

For each anchor independently compute:

\[
\hat d_{q|a_k}
=
d_{a_k}
+
\sum_{ij}
\beta_{ij}^{(a_k)}
(d_j-d_i).
\]

Then combine anchor-specific predictions:

\[
\hat d_q
=
\sum_{k=1}^{K_a}
\gamma_k
\hat d_{q|a_k},
\]

where \(\gamma_k\) can initially be a simple semantic-distance weighting or Entmax over anchor similarities.

This gives two retrieval levels:

1. **item retrieval** chooses plausible origins / anchors;
2. **relation retrieval** chooses plausible transformations away from those anchors.

---

# 5. Why relation retrieval is different from ordinary Entmax

Ordinary item retrieval asks

\[
\boxed{
q \rightarrow \text{which known responses resemble the unseen perturbation?}
}
\]

Relation retrieval asks

\[
\boxed{
(a\rightarrow q)
\rightarrow
\text{which known response transformation resembles this semantic transformation?}
}
\]

The resulting prediction is

\[
d_a+(d_j-d_i),
\]

rather than only a convex combination of stored responses.

This is potentially useful because it permits **retrieval-level extrapolation**.

For example, a standard nonnegative normalized mixture

\[
\hat d_q=\sum_iw_id_i,
\qquad
w_i\geq0,
\qquad
\sum_iw_i=1
\]

lies inside the convex hull of the retrieved responses.

Relation retrieval can produce

\[
d_a+\Delta d
\]

outside that hull.

This matters if genuinely unseen perturbations are better understood as:

> a known response plus a biologically analogous change

rather than:

> an average of known responses.

---

# 6. Minimal algorithm

## Training-bank preprocessing

For all ordered training pairs \(i\neq j\):

1. Store semantic relation:
   \[
   u_{ij}=e_j-e_i.
   \]

2. Store response relation:
   \[
   v_{ij}=d_j-d_i.
   \]

3. Optionally normalize semantic relation directions:
   \[
   \bar u_{ij}
   =
   \frac{u_{ij}}{\|u_{ij}\|}.
   \]

4. Store the semantic magnitude separately:
   \[
   m^{(e)}_{ij}=\|u_{ij}\|.
   \]

5. Store response magnitude:
   \[
   m^{(d)}_{ij}=\|v_{ij}\|.
   \]

Keeping direction and magnitude separate may be important because a cosine-only relation retriever throws away the size of the semantic transformation.

---

## Inference for query \(q\)

For every anchor \(a\) among the top \(K_a\) known perturbations:

1. Compute
   \[
   u_{q,a}=e_q-e_a.
   \]

2. Compare \(u_{q,a}\) with all training relation vectors \(u_{ij}\).

3. Optionally include both direction and magnitude:
   \[
   s_{ij}
   =
   \lambda_{\text{dir}}
   \cos(u_{q,a},u_{ij})
   -
   \lambda_{\text{mag}}
   \left|
   \log
   \frac{\|u_{q,a}\|+\epsilon}
   {\|u_{ij}\|+\epsilon}
   \right|.
   \]

4. Apply sparse relation retrieval:
   \[
   \beta=\operatorname{Entmax}(s/\tau).
   \]

5. Construct response displacement:
   \[
   \Delta\hat d_{q|a}
   =
   \sum_{ij}\beta_{ij}(d_j-d_i).
   \]

6. Construct anchor-relative prediction:
   \[
   \hat d_{q|a}
   =
   d_a+\Delta\hat d_{q|a}.
   \]

7. Aggregate predictions from multiple anchors.

The retrieved response can then be used directly or passed through the existing composed-delta refiner.

---

# 7. Learned variant

The simplest relation retriever uses raw differences:

\[
u_{ij}=e_j-e_i.
\]

If raw semantic geometry does not align well with response geometry, introduce a **small relation encoder** rather than a large generative model:

\[
z^{(e)}_{ij}
=
f_\theta(e_i,e_j,e_j-e_i).
\]

For the query-anchor pair:

\[
z^{(e)}_{q,a}
=
f_\theta(e_a,e_q,e_q-e_a).
\]

Relation retrieval becomes:

\[
s_{ij}
=
\cos
\left(
z^{(e)}_{q,a},
z^{(e)}_{ij}
\right).
\]

Train \(f_\theta\) so that semantic relation similarity predicts response-relation similarity.

For example:

\[
t_{(q,a),(i,j)}
=
\cos
\left(
d_q-d_a,\;
d_j-d_i
\right),
\]

and minimize a ranking or regression loss between predicted semantic relation similarity and this target.

The key design constraint should be:

> learn the geometry of transformations, rather than learning a direct semantic-to-response generator.

This keeps the retrieval mechanism interpretable and lowers capacity in the low-class-cardinality regime.

---

# 8. Critical diagnostic experiments

The following diagnostics should be run **before** investing heavily in relation retrieval.

The main question is:

\[
\boxed{
\text{Do similar semantic transformations correspond to similar response transformations?}
}
\]

If the answer is no, relation retrieval is unlikely to help.

---

## Diagnostic 1 — Pairwise relation-space alignment

### Question

Does similarity between semantic differences predict similarity between response differences?

### Procedure

Construct many ordered relation pairs:

\[
(i,j),\quad(k,l).
\]

Calculate:

\[
S_e
=
\cos
(e_j-e_i,\;e_l-e_k),
\]

and

\[
S_d
=
\cos
(d_j-d_i,\;d_l-d_k).
\]

Measure:

- Pearson correlation between \(S_e\) and \(S_d\);
- Spearman correlation;
- top-neighbor agreement.

### More important than global correlation

Bin relation pairs by semantic similarity.

For example:

- top 1%;
- top 5%;
- top 10%;
- middle;
- bottom.

Then calculate mean response-relation similarity in each bin.

The desired pattern is monotonic:

\[
S_e\uparrow
\quad\Rightarrow\quad
S_d\uparrow.
\]

### Interpretation

**Strong positive relationship:** strong evidence for relation retrieval.

**Weak global but strong top-tail relationship:** still promising; retrieval only needs local high-similarity relations to work.

**No relationship even among the nearest semantic relations:** serious evidence against the idea.

---

# 9. Diagnostic 2 — Relation nearest-neighbor test

This is probably the single most important diagnostic.

### Procedure

For every held-out ordered pair \((a,q)\):

1. Hide the relation:
   \[
   e_q-e_a,\quad d_q-d_a.
   \]

2. Retrieve the nearest training relation:
   \[
   (i^*,j^*)
   =
   \arg\max_{i,j}
   \cos
   (e_q-e_a,e_j-e_i).
   \]

3. Compare:
   \[
   d_{j^*}-d_{i^*}
   \]
   with
   \[
   d_q-d_a.
   \]

Measure:

- cosine similarity;
- centered Pearson correlation;
- norm ratio;
- Smooth L1 / MSE;
- DE-gene correlation if appropriate.

### Baselines

Compare against:

1. random relation;
2. response difference from the nearest semantic item pair without relation matching;
3. zero transformation:
   \[
   \Delta d=0;
   \]
4. average response transformation;
5. nearest response relation — an oracle diagnostic only.

### Interpretation

If semantic nearest-relation retrieval substantially beats random and zero-change baselines, the core assumption has evidence.

---

# 10. Diagnostic 3 — Does relation retrieval improve an anchor?

The previous diagnostic only tests the retrieved displacement.

This test evaluates the actual intended prediction.

For held-out query \(q\), choose a known anchor \(a\).

Compare:

### Anchor-only

\[
\hat d_q^{(0)}=d_a.
\]

### Relation-corrected

\[
\hat d_q^{(1)}
=
d_a+
\Delta\hat d_{q|a}.
\]

Measure:

\[
L(d_a,d_q)
\]

versus

\[
L(d_a+\Delta\hat d_{q|a},d_q).
\]

Define the improvement:

\[
G
=
L(d_a,d_q)
-
L(d_a+\Delta\hat d_{q|a},d_q).
\]

Report:

- average \(G\);
- median \(G\);
- fraction of queries with \(G>0\);
- fraction with large degradation;
- distribution over perturbation splits.

### Desired result

Relation retrieval should improve anchors **consistently**, not only improve mean performance because of a few large wins.

---

# 11. Diagnostic 4 — Oracle relation headroom

This tells us whether the relation bank itself contains useful transformations.

For each held-out anchor-query transformation:

\[
\Delta d^*=d_q-d_a,
\]

search the relation bank using **true response similarity**:

\[
(i^*,j^*)
=
\arg\max_{ij}
\cos
(d_q-d_a,\;d_j-d_i).
\]

This is not deployable.

It asks:

> If we knew which relation to retrieve, does the relation bank contain an excellent response transformation?

Compare:

1. oracle response relation;
2. semantic relation retrieval;
3. random relation.

There are three qualitatively different outcomes.

### A. Oracle relation is strong, semantic retrieval is strong

Excellent. The representation and relation-bank hypothesis both work.

### B. Oracle relation is strong, semantic retrieval is weak

The relation bank contains useful information, but the current semantic embeddings do not expose the appropriate transformation geometry.

This motivates learning a relation encoder.

### C. Oracle relation is weak

The bank itself lacks reusable response transformations.

In this case, improving the semantic retriever is unlikely to rescue the method.

---

# 12. Diagnostic 5 — Top-\(K\) relation oracle recall

Even if top-1 semantic relation retrieval is unreliable, useful relations may be present in the top few candidates.

For each held-out relation:

1. rank relation-bank entries by semantic relation similarity;
2. find the response-optimal relation;
3. record whether a high-quality response relation appears in semantic top:
   - 1,
   - 5,
   - 10,
   - 20,
   - 50.

Alternatively report:

\[
\max_{r\in \text{TopK}_{semantic}}
\cos(r_d,\Delta d^*).
\]

### Interpretation

If top-1 is weak but top-20 contains strong response relations, a learned reranker or Entmax mixture is justified.

If even top-50 semantic relations contain no useful response relation, the semantic geometry is probably unsuitable.

---

# 13. Diagnostic 6 — Does mixing relations beat one relation?

For each held-out anchor-query pair, compare:

### Top-1 relation

\[
\Delta\hat d=r_{i^*j^*}^{(d)}.
\]

### Uniform top-\(K\)

\[
\Delta\hat d
=
\frac1K\sum_{r\in \text{TopK}}r^{(d)}.
\]

### Softmax mixture

\[
\Delta\hat d
=
\sum_r w_r r^{(d)}.
\]

### Entmax mixture

\[
\Delta\hat d
=
\sum_r
\operatorname{Entmax}(s)_r
r^{(d)}.
\]

### Oracle nonnegative mixture

As a diagnostic, fit:

\[
w^*
=
\arg\min_{w\ge0}
L\left(
\sum_rw_rr^{(d)},
\Delta d^*
\right).
\]

This separates two questions:

1. Is there a single analogous transformation?
2. Or does the target transformation require composing several relations?

If oracle mixtures give much more headroom than oracle top-1, retaining Entmax-style sparse mixtures is well motivated.

---

# 14. Diagnostic 7 — Anchor sensitivity

The method assumes:

\[
d_q=d_a+\Delta d_{q,a}.
\]

Its success may depend strongly on \(a\).

For every held-out query \(q\), evaluate relation retrieval from:

- semantic nearest anchor;
- top-3 anchors;
- top-5 anchors;
- random reasonable anchors;
- response-nearest anchor — oracle diagnostic only.

Measure response quality as a function of semantic anchor distance.

### Important question

Does relation transfer become more reliable for nearby anchors?

If yes, use relation retrieval locally.

If relation retrieval is equally poor or unstable even from close anchors, the analogy assumption is questionable.

---

# 15. Diagnostic 8 — Transformation magnitude calibration

Cosine similarity only measures direction.

Two semantic transformations may have similar directions but very different magnitudes:

\[
e_q-e_a
\approx
5(e_j-e_i).
\]

The response transformations may similarly differ in scale.

Test whether:

\[
\frac{\|e_q-e_a\|}
{\|e_j-e_i\|}
\]

predicts

\[
\frac{\|d_q-d_a\|}
{\|d_j-d_i\|}.
\]

Plot or measure correlation between semantic and response scale ratios.

If there is useful calibration, introduce a scale transfer:

\[
\Delta\hat d_{q|a}
=
\rho
(d_j-d_i),
\]

where for example

\[
\rho
=
g\left(
\frac{\|e_q-e_a\|}
{\|e_j-e_i\|}
\right).
\]

Start with a scalar linear or log-linear \(g\).

Do not add a large neural network unless diagnostics justify it.

---

# 16. Diagnostic 9 — Local vs global relation consistency

The analogy may hold only within biological neighborhoods.

For relation pairs \((i,j)\), \((k,l)\), condition the analysis on whether the starting points \(i\) and \(k\) are themselves similar:

\[
\cos(e_i,e_k).
\]

Compare semantic-to-response relation alignment when:

- origins are close;
- origins are moderately related;
- origins are far apart.

If relation transfer is strongly local, use a retrieval score such as:

\[
s_{ij}^{(a)}
=
\lambda_r
\cos(e_q-e_a,e_j-e_i)
+
\lambda_o
\cos(e_a,e_i).
\]

This says:

> retrieve a similar transformation that also occurred from a biologically comparable starting state.

This may be substantially more realistic than assuming translation invariance across the entire perturbation embedding space.

---

# 17. Diagnostic 10 — Cycle consistency

If relation representations are meaningful, simple algebraic consistency should approximately hold.

For perturbations \(i,j,k\):

\[
(e_j-e_i)+(e_k-e_j)=e_k-e_i.
\]

The same identity holds exactly algebraically for raw response differences:

\[
(d_j-d_i)+(d_k-d_j)=d_k-d_i.
\]

The useful question is retrieval consistency:

If the semantic retriever independently retrieves analogues for:

\[
i\rightarrow j,
\qquad
j\rightarrow k,
\qquad
i\rightarrow k,
\]

do the retrieved response transformations satisfy approximately:

\[
\widehat{\Delta d}_{ij}
+
\widehat{\Delta d}_{jk}
\approx
\widehat{\Delta d}_{ik}?
\]

Large inconsistency means nearest relation matching may be unstable even if individual relations occasionally look good.

---

# 18. Diagnostic 11 — Leave-one-perturbation-out analogue prediction

This is the closest diagnostic to the actual task.

For every training perturbation \(q\):

1. remove \(q\) entirely from the item bank;
2. remove **every relation involving \(q\)** from the relation bank;
3. choose anchors only among remaining perturbations;
4. predict \(d_q\) using relation retrieval;
5. evaluate against the measured \(d_q\).

This is essential.

If relations involving \(q\) remain in the bank, the diagnostic leaks information about the query response.

Compare against exactly the same leave-one-perturbation-out split for:

- nearest-neighbor item retrieval;
- Entmax item retrieval;
- barycentric interpolation;
- relation retrieval;
- anchor + relation retrieval.

This should be the main pre-model benchmark.

---

# 19. Diagnostic 12 — Cross-fold stability

A relation model can look good because a handful of perturbations participate in many useful pairs.

For every cross-validation fold:

- rebuild the relation bank using only legal training perturbations;
- rerun all diagnostics;
- report fold-level mean and standard deviation.

Also report performance per query perturbation rather than treating all pairwise relations as independent observations.

This avoids artificially inflated confidence caused by the \(N(N-1)\) relation bank.

---

# 20. Diagnostic 13 — Gene-space localization

A semantic relation may correspond to only part of the response.

Evaluate relation similarity separately on:

- all genes;
- DE genes;
- HVGs;
- pathway / gene-program projections if available.

It may be that:

\[
e_j-e_i
\]

reliably predicts the **direction of a transcriptional program** while failing to reconstruct genome-wide delta exactly.

If relation retrieval is strong on DE/program-space metrics but weak on all-gene MSE, it may still be useful as a retrieved prior for the downstream refiner.

---

# 21. Diagnostic 14 — Signed extrapolation test

One important motivation for relation retrieval is the ability to move outside the convex hull of item responses.

For each held-out query, calculate:

1. best possible nonnegative convex reconstruction from known responses;
2. best relation-based reconstruction;
3. actual relation-retrieval reconstruction.

An approximate convex oracle is:

\[
\min_{w\ge0,\;\mathbf 1^\top w=1}
L\left(
\sum_iw_id_i,
d_q
\right).
\]

A relation oracle allows:

\[
d_a+\sum_r\beta_r\Delta d_r.
\]

If the relation oracle provides little or no improvement over the convex oracle, the extrapolation argument is weak.

If it gives substantial gains, the relation formulation provides representational headroom that ordinary Entmax retrieval cannot supply on its own.

---

# 22. Diagnostic 15 — Negative-control embeddings

This tests whether success genuinely comes from meaningful semantic transformation geometry.

Repeat relation retrieval with:

1. randomly permuted perturbation embeddings;
2. random Gaussian embeddings with the same dimensionality;
3. shuffled relation-response mappings.

Performance should collapse.

If it does not, the method may simply be exploiting response-bank statistics rather than semantic analogy.

---

# 23. Decision criteria

Before building a sophisticated learned relation retriever, I would require evidence for most of the following:

### Evidence that supports the idea

- High-semantic-similarity relation pairs have substantially higher response-relation similarity than random pairs.
- Semantic top-\(K\) relation pools contain good response relations at useful recall.
- Relation correction consistently improves over anchor-only prediction.
- Oracle relation retrieval has clear headroom.
- Leave-one-perturbation-out relation retrieval is competitive with or better than item Entmax.
- The effect is stable across folds and not driven by a few perturbations.
- Multiple-relation mixtures provide additional benefit if top-1 is insufficient.
- Performance collapses under semantic negative controls.

### Evidence against the idea

- Semantic relation similarity does not predict response relation similarity even locally.
- Oracle response relations are weak, meaning the response bank contains little reusable transformation structure.
- Semantic top-50 retrieval has negligible oracle-response recall.
- Relation correction frequently makes a good anchor prediction worse.
- Performance depends almost entirely on relations involving extremely nearby or nearly duplicate perturbations.
- Improvements vanish under true leave-one-perturbation-out evaluation.
- Relation-based oracle headroom is no better than ordinary convex response mixing.

If these negative results occur, the method should probably be abandoned rather than made more complicated.

---

# 24. Recommended experiment order

The fastest useful sequence is:

## Stage 1 — zero-training geometry tests

Run:

1. pairwise relation-space alignment;
2. nearest-relation prediction;
3. oracle relation headroom;
4. top-\(K\) oracle recall;
5. anchor improvement test.

These require no learned relation model.

---

## Stage 2 — leave-one-perturbation-out retrieval

Compare:

\[
\text{Nearest item}
\]

\[
\text{Entmax item retrieval}
\]

\[
\text{Top-1 relation retrieval}
\]

\[
\text{Entmax relation retrieval}
\]

\[
\text{Anchor + Entmax relation retrieval}.
\]

If relation retrieval cannot compete here, stop.

---

## Stage 3 — test the simplest justified improvements

Only if Stage 2 is promising:

1. multiple anchors;
2. direction + magnitude relation score;
3. local origin similarity term;
4. small learned relation encoder;
5. hybrid item + relation retrieval.

Avoid adding large generative models or complicated sequential selection until these simpler hypotheses have been falsified or supported.

---

# 25. Most promising final form if diagnostics succeed

A simple hybrid model would be:

\[
\boxed{
\hat d_q
=
\underbrace{
\sum_i \alpha_i d_i
}_{\text{item interpolation}}
+
\underbrace{
\sum_{ij}\beta_{ij}(d_j-d_i)
}_{\text{relation extrapolation}}
}
\]

where:

\[
\alpha
=
\operatorname{Entmax}
(s_{\text{item}})
\]

and

\[
\beta
=
\operatorname{Entmax}
(s_{\text{relation}}).
\]

The item retriever estimates:

> Which known responses form a reasonable base?

The relation retriever estimates:

> Which previously observed response transformation explains how the unseen perturbation departs from that base?

This gives a clean decomposition:

\[
\boxed{
\text{unseen response}
=
\text{retrieved known component}
+
\text{retrieved transformation}.
}
\]

It is substantially simpler than sequential set selection, preserves the useful sparse-retrieval behavior of Entmax, and directly targets the limitation that ordinary item retrieval mainly interpolates among known responses.
