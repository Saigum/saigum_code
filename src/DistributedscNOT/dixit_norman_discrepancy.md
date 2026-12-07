# Dixit–Norman Retrieval Discrepancy

## Summary

Retrieval is not uniformly failing. Its behavior differs between Norman and Dixit:

- In Norman, querying the perturbation bank generally helps.
- In Dixit, querying the bank can hurt relative to the no-bank model.
- The likely explanation is the combination of a small Dixit bank, a large fixed `top-k`, learned retrieval geometry, and fusion with another learned perturbation predictor.
- The current TxPert+retrieval results also have a separate within-condition variance-collapse problem.

## Correct model nomenclature

The `baseline` label in the retrieval-family results refers to the original OTGenePert model. It is not merely a generic control baseline.

| Result label | Implementation | Queries the perturbation bank? |
|---|---|---:|
| `baseline` | Original OTGenePert | No |
| `retrieval` / `retrieval_full` | `RetrievalPriorSourcewiseLowRankModel` | Yes |
| `retrieval_no_prior` | `RetrievalNoPriorSourcewiseLowRankModel` | No |
| `retrieval_only` | `RetrievalOnlyDeltaModel` | Yes |
| `retrieval_composed_delta` | `RetrievalComposedDeltaModel` | Yes |
| `retrieval_uniform_fusion` | Uniform source fusion with inherited retrieval | Yes |
| `txpert` | Separate TxPert ablation | No retrieval in that ablation |

The naming is slightly confusing because `RetrievalNoPriorSourcewiseLowRankModel` inherits from `RetrievalPriorSourcewiseLowRankModel` and therefore inherits bank-related fields. However, its `forward()` method does not call `_retrieve_delta_prior()` and does not use the bank deltas.

Relevant implementations:

- `DistributedscNOT/models.py`: `RetrievalPriorSourcewiseLowRankModel`
- `DistributedscNOT/models.py`: `_retrieve_delta_prior()` and `_retrieve_from_similarity()`
- `DistributedscNOT/models.py`: `RetrievalNoPriorSourcewiseLowRankModel`
- `DistributedscNOT/finnish_model.py`: model-type-to-class construction

## Ablation results

Values below are means from:

`benchmark_runs/retrieval_family_results_three_datasets_with_txpert_and_ablations/summary_metrics.csv`

Higher delta PCC is better; lower MSE is better.

| Model | Norman MSE | Norman delta PCC | Dixit MSE | Dixit delta PCC |
|---|---:|---:|---:|---:|
| OTGenePert (`baseline`) | 0.002424 | 0.482 | 0.000966 | 0.390 |
| Retrieval prior | 0.002394 | 0.553 | 0.000828 | 0.653 |
| No-prior, no bank | 0.002737 | 0.479 | 0.000609 | 0.727 |
| Retrieval-only | 0.002493 | 0.518 | 0.000769 | 0.606 |
| Composed delta | 0.002151 | 0.563 | 0.000474 | 0.793 |
| Uniform fusion | 0.002308 | 0.536 | 0.000678 | 0.678 |
| TxPert | 0.001744 | 0.647 | 0.000237 | 0.884 |

Interpretation:

- Norman: the retrieval prior improves over the no-prior model (`0.553` vs `0.479` delta PCC).
- Dixit: the no-prior model is better than the retrieval-prior model (`0.727` vs `0.653` delta PCC).
- The composed-delta model is the strongest retrieval-family model on both datasets, suggesting that retrieval is useful when fused in a controlled way with a learned residual.
- TxPert is stronger than these retrieval-family models in this ablation table, but this `txpert` row comes from a separate TxPert evaluation run and is not identical to the later `txpert_retrieval` post-hoc result.

## Bank size and top-k

The fixed splits contain approximately:

| Dataset | Training perturbations per fold | OTGenePert top-k | TxPert top-k |
|---|---:|---:|---:|
| Dixit | 14–15 | 8 | 5 |
| Norman | 109–110 | 8 | 5 |

Thus, in Dixit:

- OTGenePert uses 8 of approximately 14–15 bank entries, or roughly 53–57% of the bank.
- TxPert uses 5 of approximately 12–13 bank entries, or roughly 38–42% of the bank.

In Norman, the corresponding fractions are only approximately 7% for OTGenePert and 5% for TxPert.

This makes a fixed `top-k` potentially inappropriate. In Dixit, the retrieved delta may be a broad mixture of many perturbations rather than a local estimate. Unrelated deltas can cancel or introduce noise. The retrieval implementation selects the top-k similarities and applies a softmax over those entries.

The relevant defaults are:

- OTGenePert retrieval family: `ot_gene_pert_retrieval_topk: 8`, temperature `0.15`.
- TxPert+retrieval: `retrieval_top_k: 5`, temperature `0.1`.

A sensible first sweep would be:

- Dixit: `k = 1, 2, 3, 4, 8`.
- Norman: `k = 2, 4, 8, 16`.

The actual neighbor weights should also be logged, since a softmax with a low temperature may behave close to top-1 even when `k` is large.

## Why top-k is plausible but not sufficient

The classic ML benchmark supports the idea that direct retrieval can be a good prior:

| Dataset | Classic weighted retrieval PCC | Classic weighted retrieval MSE |
|---|---:|---:|
| Norman | 0.420 | 0.002644 |
| Dixit | 0.863 | 0.000317 |

However, the classic benchmark is not identical to the neural retrieval models:

- It uses raw Hig2Vec similarities.
- It directly returns a weighted delta.
- It uses a different weighting rule.
- It does not add retrieval to another learned perturbation prediction.

Therefore, Dixit’s strong classic retrieval result shows that the observed deltas are retrievable, but does not prove that the learned OTGenePert or TxPert retrieval space will select the same useful neighbors.

Also, the classic benchmark’s ridge model is not a pure embedding-only predictor. Its features include the query embedding, mean retrieved delta, weighted retrieved delta, and neighbor similarities. Its poorer performance suggests that learning an additional high-dimensional correction from a small bank can overfit.

## Fusion and double-counting

The standard retrieval-prior model computes a learned perturbation prediction and a retrieved prior, then combines both:

```text
prediction = base_expression
           + retrieved_delta_scale * retrieved_delta
           + learned_gate * learned_delta
```

This can double-count the same perturbation effect. The no-prior Dixit result being better than the retrieval-prior result is consistent with the bank prior interfering with an already effective learned perturbation representation.

The composed-delta model performs better because it treats the retrieved delta as the dominant component and adds a smaller learned residual. This is closer to using retrieval as a starting point rather than as an uncontrolled extra correction.

## TxPert-specific issue: variance collapse

The current TxPert+retrieval prediction artifacts show nearly zero predicted within-condition variance:

- Norman: median predicted/true variance ratio approximately `2 × 10^-11`.
- Dixit: median predicted/true variance ratio approximately `2 × 10^-10`.

The model is therefore producing nearly one deterministic vector per perturbation condition. This can leave pseudobulk metrics reasonably strong while harming distributional metrics such as Wasserstein, EMD, and MMD.

This issue is separate from top-k. Reducing top-k may improve the condition-level delta, but it will not by itself restore cell-level variability. The current TxPert configuration uses averaged controls (`avg_cntr: true`), and the retrieval delta is itself condition-level.

## Recommended diagnostic

Before changing the architecture, run a controlled top-k sweep and report, for every fold:

1. Bank size.
2. Top-k fraction, `k / bank_size`.
3. Top-k similarity values.
4. Softmax retrieval weights and effective number of neighbors.
5. Retrieved-delta-only metrics.
6. Final fused metrics.
7. No-bank model metrics on the exact same split.

The most informative comparison is whether Dixit improves when `k` is reduced from 8 to 2–4 while Norman remains stable. If so, the main issue is bank-size-dependent retrieval dilution. If not, the larger issue is representation alignment or fusion with the learned perturbation branch.
