# Minimal Entmax DE-Weighted Experiment Plan

## Objective

Determine, with the fewest new model variants, whether the remaining DE-metric
gap is primarily caused by:

1. the retrieval objective underweighting the DE tail; or
2. the composed residual pathway degrading an otherwise useful retrieved delta.

The goal is not merely to improve a single DE metric. A successful model should
improve DE MSE and DE-delta correlation while preserving the strong global and
distribution metrics of the current Entmax model.

## Brutally objective assessment

The proposed two experiments are the correct minimal pair. Together with the
existing composed Entmax retrieval-pretraining result, they answer the two most
important questions without requiring a complete factorial sweep.

They are not guaranteed to beat TxPert everywhere. The evidence supports the
following expectations:

- **Adamson:** likely to remain competitive, but DE weighting could regress its
  already-good global metrics.
- **Norman:** retrieval-only plus DE weighting may improve the current model,
  but it is unlikely by itself to close the very large TxPert DE-delta gap.
- **Replogle K562:** the best opportunity for a clean win; current pretrained
  Entmax is already the strongest retrieval variant on the three principal DE
  metrics.
- **Replogle RPE1:** likely to improve DE correlations, but there is a real risk
  of worsening global MSE/PCC, which already degraded slightly after retrieval
  pretraining.
- **Dixit:** exclude from model selection until Entmax DE metrics are reported
  correctly. It can be included in the final run for completeness.

Retrieval-only Entmax remains a convex combination of training responses. DE
weighting can improve donor selection, but it cannot create a response outside
that convex hull. If the required Norman response is not representable by the
bank, neither of these variants will solve Norman completely.

## Existing control: no new run

### E0 — Current composed Entmax with retrieval pretraining

- Model: `retrieval_composed_delta_entmax_retrieval_pretrain`
- Retrieval: Entmax, fixed alpha `1.5`, temperature `0.2`
- Retrieval-only pretraining: enabled
- Retrieval metric frozen after pretraining
- DE-weighted retrieval-pretraining loss: disabled
- Composed residual pathway: enabled

E0 is already complete across five folds and serves as the control for E2.

## New experiment 1

### E1 — Retrieval-only Entmax with DE-weighted retrieval pretraining

Proposed model ID:

`retrieval_only_entmax_retrieval_pretrain_deweighted`

Configuration:

- Use the genuine retrieval-only predictor:
  `control reconstruction + retrieved delta`.
- Use Entmax with the same alpha and temperature as E0.
- Use the same retrieval-pretraining epochs, main-training epochs, embeddings,
  splits, and optimizer settings as E0.
- Remove the composed residual/refiner contribution.
- Apply the DE-aware objective described below during retrieval pretraining.
- Apply the matching DE-aware pseudobulk objective during final training.

Primary question:

> Does a directly supervised retrieved delta perform better when the model is
> prevented from modifying it through the composed residual pathway?

## New experiment 2

### E2 — Composed-delta Entmax with DE-weighted retrieval pretraining

Proposed model ID:

`retrieval_composed_delta_entmax_retrieval_pretrain_deweighted`

Configuration:

- Keep the complete E0 architecture, including the residual/refiner pathway.
- Keep the same Entmax, training duration, embeddings, splits, and optimizer
  settings as E0.
- Change only the retrieval-pretraining and final-training objectives to use the
  same DE-aware loss as E1.

Primary question:

> Does DE weighting improve the current composed model without removing its
> correction capacity?

## Why these two experiments are sufficient for the first decision

The following comparisons become available:

| Comparison | What it isolates |
| --- | --- |
| E2 versus existing E0 | Effect of the DE-aware loss on composed Entmax |
| E1 versus E2 | Effect of removing the composed residual under the same loss |
| E1 versus existing retrieval-only family | Whether Entmax plus direct DE-aware pretraining improves the older retrieval-only approach |

The intentionally missing factorial cell is retrieval-only Entmax with the new
retrieval pretraining but without DE weighting. Therefore, this minimal design
cannot cleanly separate the effect of DE weighting from the effect of the new
pretraining when E1 is compared with older retrieval-only runs. That limits
causal attribution, but it does not prevent selection of the better final model.

Only add that missing ablation if E1 wins and a publication-quality attribution
of its gain is required.

## DE-aware loss

### Important correction: do not use a naive `2x` or `4x` mask

If there are approximately 20 DE genes among several thousand genes, multiplying
their individual loss weights by two or four barely changes the total gradient.
The DE and all-gene losses must be averaged separately:

\[
L_{\mathrm{reconstruction}}
= L_{\mathrm{all}}
+ \lambda_{\mathrm{DE}}L_{\mathrm{DE}}.
\]

Here:

- `L_all` is the mean loss over all genes and provides the all-gene anchor.
- `L_DE` is the mean loss over the training condition's DE genes.
- Both terms remain comparable regardless of the number of genes in the mask.

This is mathematically equivalent to a strongly weighted gene mask, but it is
more stable and does not make the effective DE weight depend on the number of
measured genes.

### Retrieval-pretraining objective

Use only DE information computed from training perturbations. Never construct a
training mask from validation or test responses.

Recommended objective:

\[
L_{\mathrm{pretrain}}
= L_{\mathrm{Huber,all}}
+ L_{\mathrm{cosine,all}}
+ 0.1L_{\mathrm{magnitude,all}}
+ \lambda_{\mathrm{DE}}L_{\mathrm{Huber,DE}}
+ \lambda_{\mathrm{DE-corr}}(1-r_{\mathrm{DE,delta}}).
\]

`r_DE,delta` should be centered Pearson correlation on the DE delta, matching
the evaluation metric more closely than ordinary cosine similarity.

To avoid introducing a hyperparameter sweep, calibrate the two new coefficients
on training batches so their initial combined gradient norm is approximately
half to equal the gradient norm of the existing all-gene objective. Freeze those
coefficients before evaluating validation performance.

If a fixed starting choice is required, use equal separately averaged all-gene
and DE reconstruction losses, and retain the existing scale used for the
DE-delta directional term. Do not tune coefficients against test metrics.

### Final-training objective

Retain the existing Sinkhorn, reconstruction, and all-gene terms. Add a direct
pseudobulk DE term:

\[
L_{\mathrm{final,DE}}
= \lambda_{\mathrm{mean-DE}}
  \operatorname{Huber}(\bar y_{\mathrm{pred,DE}},\bar y_{\mathrm{true,DE}})
+ \lambda_{\mathrm{corr-DE}}(1-r_{\mathrm{DE,delta}}).
\]

This matters because DE Sinkhorn loss does not directly optimize pseudobulk DE
MSE, and uncentered cosine does not exactly optimize Pearson correlation.

## Minimal execution schedule

Running both variants across every fold immediately would require 40 new runs
for Adamson, Norman, K562, and RPE1. Use a staged screen instead.

### Stage 1 — Failure screen: 8 runs

Run E1 and E2 on fold 0 for:

- Adamson — regression guard for a dataset where Entmax already performs well;
- Norman — hardest failure case;
- Replogle K562 — closest opportunity to beat competing retrieval models;
- Replogle RPE1 — checks the DE/global trade-off.

Use validation metrics for the decision. Do not choose the model from fold-0
test performance.

### Stage 2 — Confirmation

If one variant wins on at least three datasets without a severe global-metric
regression, run only that variant on folds 1–4. This requires 16 additional
runs, for a total of 24 new runs.

If E1 and E2 split by dataset, run fold 1 only on Norman and K562 for both
variants: four additional discriminator runs. Do not launch all remaining folds
for both models unless this second screen remains inconclusive.

After selecting one architecture, include Dixit in the final five-fold benchmark
once its Entmax DE evaluation is available.

## Decision metrics

Primary metrics:

1. DE delta PCC — response direction on affected genes;
2. DE MSE — response accuracy on affected genes;
3. DE PCC;
4. DE sign-flip percentage.

Guardrail metrics:

1. global MSE;
2. global delta PCC;
3. Wasserstein-2 and EMD;
4. global sign-flip percentage.

Use paired fold differences when multiple folds are available. Raw ranks can be
misleading when many retrieval models differ only in the fourth decimal place.

## Existing retrieval-family targets

Approximate best five-fold retrieval values that the new model should target:

| Dataset | DE MSE lower | DE PCC higher | DE delta PCC higher |
| --- | ---: | ---: | ---: |
| Adamson | 0.1069 | 0.9722 | 0.8686 |
| Norman | 0.1345 | 0.9234 | 0.6437 |
| Replogle K562 | 0.1279 | 0.9246 | 0.5922 |
| Replogle RPE1 | 0.0966 | 0.7104 | 0.6557 |

RPE1 has only two retrieval variants with all five folds, so its apparent best
values are less conclusive than the other datasets.

## Selection rule

Select E1 over E2 if it has better validation DE delta PCC and DE MSE on at
least three of the four screening datasets, with no consistent global MSE or
delta-PCC regression.

Select E2 if the residual pathway provides a reproducible improvement on Norman
or either Replogle dataset while matching E1 on the remaining datasets.

Reject both as a complete solution if Norman remains near the current DE delta
PCC of `0.566`. In that case, the next experiment should test response-aware
neighbor supervision or a signed/module-wise correction, rather than additional
epochs or a larger DE coefficient.

## Expected interpretation

- **E1 wins:** the current residual/composition pathway is damaging retrieval;
  use retrieval-only as the main model and add a correction pathway only after
  redesigning its supervision.
- **E2 wins:** the architecture is adequate and the main problem was objective
  mismatch; retain composed Entmax with DE-aware training.
- **Both improve K562/RPE1 but not Norman:** convex retrieval is likely adequate
  for the Replogle datasets but insufficient for Norman.
- **Neither improves:** the problem is donor-bank coverage or response geometry,
  not loss weighting. Run an oracle convex-mixture ceiling analysis before any
  further training sweep.

## Final recommendation

Run E1 and E2 exactly as the minimal pair above. Do not add an alpha sweep,
temperature sweep, learned-alpha variant, extra epochs, or a new residual design
to these runs. Changing those simultaneously would destroy the interpretability
that makes this two-experiment plan efficient.

The likely outcome is that E1 will be strongest on Adamson and possibly Norman,
while E2 may be safer on K562/RPE1. Neither should be assumed capable of beating
TxPert on Norman until the convex-retrieval ceiling has been measured.
