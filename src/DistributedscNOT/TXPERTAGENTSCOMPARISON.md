# TxPert comparison — Replogle K562/RPE1 focus

## Scope

This document tracks the effort to beat **native TxPert** specifically on
**Replogle K562 and Replogle RPE1**, using our composed-Entmax retrieval
family (C0, Stage A, Stage B). It exists so a future session (agent or human)
doesn't have to re-derive the diagnostic trail behind this comparison from
scratch.

**Norman is explicitly out of scope for now.** ~45-52% of its held-out test
conditions are canonical duplicates of training conditions (see
`analysis/entmax_research_review_20260919.md` and
`finnish_model.compute_canonical_train_overlap`), which contaminates any
"unseen-perturbation" claim on that dataset for every model compared,
including TxPert. Revisit Norman only after that split issue is fixed.

**Adamson is not a problem dataset.** Our best model (Stage A) beats native
TxPert on every single metric there (MSE, DE-MSE, PCC, DE-PCC, Δ-PCC,
DE-Δ-PCC, signflip%, DE-signflip%, W2, EMD, Sinkhorn). It is not discussed
further in this document; the open problem is Replogle.

## Ground-truth data policy

**Use only the 2026-09-18 TxPert recomputation** as the TxPert reference:

- `benchmark_runs/txpert_recomputed_20260918/summary_metrics.csv` (Norman, K562, RPE1)
- `benchmark_runs/txpert_recomputed_20260918_adamson/summary_metrics.csv` (Adamson)

Do **not** use `stor/final_resultset/txpert_metric_updates.csv` or
`final_resultset/summary_metrics.csv`'s `txpert`/`txpert_native` rows as a
TxPert reference for Replogle. Root cause, verified in code: 
`final_resultset/retrieval_gears_otgenepert/replogle_grouped_results/merge_txpert_metrics.py`
explicitly overwrites `test/pseudo_bulked_delta_pcc`,
`test/pseudo_bulked_delta_pcc_de`, and `test/wass2_dist` for
`model == "txpert_native"` rows (Replogle only, never Adamson/Norman) from an
external file, `<workspace_root>/txpert_metrics/fold_summaries.csv`, that **no
longer exists on disk**. MSE/PCC/signflip in that old row were never touched
by this merge and do agree with the recomputation; delta-PCC and W2 were
spliced in from a now-unauditable pipeline and disagree by 0.07–0.10 in
delta-PCC. The recomputation is deterministic, per-condition validated (exact
DE-gene-count resolution, no silently-dropped missing predictions, confirmed
`delta_pcc != delta_pcc_de` per fold) and is the only self-consistent,
single-pipeline source for all four datasets. Treat any number from the other
two files as unverified until independently re-derived.

## What TxPert actually is (architecture)

From `TxPert/configs/config-gat.yaml` (the checkpoint used for the K562/RPE1
predictions we compare against): **TxPert is a 4-layer GATv2 graph attention
network that propagates a perturbation's effect over a STRING
protein-protein-interaction graph** (top-20 STRING edges per gene), plus a
separate control/basal MLP encoder. It is **not** a retrieval or
nearest-neighbor-mixture model. This matters directly for what is and isn't
fixable within our current architecture family — see "Structural ceiling"
below.

## Current standing vs. native TxPert

Five-fold means. Best-of-{C0, Stage A, Stage B} vs. TxPert. W = we win, L =
TxPert wins (lower-is-better metrics: MSE, DE-MSE, signflip%, DE-signflip%,
W2, EMD, Sinkhorn; higher-is-better: PCC, DE-PCC, Δ-PCC, DE-Δ-PCC).

### Replogle K562 — **TxPert wins overall**

| Metric | C0 | Stage A | Stage B | TxPert | Result |
|---|---:|---:|---:|---:|---|
| MSE | 0.0053 | 0.0053 | 0.0054 | 0.0053 | L (tied, TxPert marginally lower) |
| DE-MSE | 0.1255 | 0.1256 | 0.1266 | 0.1142 | **L** |
| PCC | 0.9904 | 0.9903 | 0.9902 | 0.9904 | L (tied) |
| DE-PCC | 0.9254 | 0.9253 | 0.9253 | 0.9306 | **L** |
| Δ-PCC | 0.5531 | 0.5437 | 0.5440 | 0.5436 | W (margin 0.010) |
| DE-Δ-PCC | 0.5888 | 0.5829 | 0.6014 | 0.6418 | **L** |
| signflip% | 0.3496 | 0.3515 | 0.3524 | 0.3529 | W (margin 0.003) |
| DE-signflip% | 0.1967 | 0.2086 | 0.1944 | 0.2063 | W |
| W2 | 29.104 | 29.108 | 29.111 | 29.544 | W |
| EMD | 28.809 | 28.812 | 28.815 | 29.246 | W |
| Sinkhorn | 9731.6 | 9722.8 | 9732.9 | 10132.6 | W |

5 wins / 6 losses-or-ties, and the losses are on the metrics that matter
most: MSE, DE-MSE, PCC, DE-PCC, DE-Δ-PCC. Our wins are concentrated in
distribution-distance metrics (W2/EMD/Sinkhorn) and two metrics where the
margin is inside noise (global Δ-PCC, signflip%). **Do not claim a win on
K562.**

### Replogle RPE1 — mostly ours, but losing the two DE-correlation metrics

| Metric | C0 | Stage A | Stage B | TxPert | Result |
|---|---:|---:|---:|---:|---|
| MSE | 0.0097 | 0.0097 | 0.0097 | 0.0102 | W |
| DE-MSE | 0.0971 | 0.0954 | 0.0939 | 0.1049 | W |
| PCC | 0.9806 | 0.9805 | 0.9806 | 0.9795 | W |
| DE-PCC | 0.7108 | 0.7053 | 0.7041 | 0.7292 | **L** |
| Δ-PCC | 0.6546 | 0.6627 | 0.6624 | 0.6509 | W |
| DE-Δ-PCC | 0.6409 | 0.6542 | 0.6621 | 0.6816 | **L** |
| signflip% | 0.3192 | 0.3151 | 0.3154 | 0.3154 | W (tied) |
| DE-signflip% | 0.1810 | 0.1731 | 0.1782 | 0.1840 | W |
| W2 | 27.921 | 27.914 | 27.923 | 29.020 | W |
| EMD | 27.634 | 27.626 | 27.636 | 28.768 | W |
| Sinkhorn | 9532.4 | 9525.2 | 9542.7 | 10279.5 | W |

9 wins / 2 losses, but the 2 losses are **DE-PCC and DE-Δ-PCC** — the primary
DE-focused metrics, and the ones AGENTS.md's evaluation protocol designates
as first-priority. **Partial win at best; do not claim outright victory.**

### Bottom line

Neither Replogle dataset is a claimable win once DE-PCC/DE-Δ-PCC (the metrics
that matter most for this line of research) are weighted appropriately. K562
is a loss on balance. RPE1 wins on raw accuracy/distribution shape but loses
specifically on getting DE-gene correlation right.

## Why we're behind on Replogle: diagnosed root causes

These are prior findings, specific to K562/RPE1, that explain the DE-PCC/DE-Δ-PCC
gap (not guesses — each has a source file):

1. **The retrieval scorer's notion of similarity is a poor proxy for true
   response similarity on these two datasets specifically.** Semantic
   (HiG2Vec embedding) top-10 neighbors capture only **12.8%** (K562) and
   **3.5%** (RPE1) of the oracle-optimal retrieval mass — compare Adamson's
   23.8% and Norman's 41.6%. Source:
   `experiments_/benchmark_runs/delta_bank_representability/v1/ANALYSIS.md`
   ("Embedding conflict" section).

2. **A close functional analog almost always exists in the bank and is
   almost never surfaced.** A fork-based failure analysis of C0's worst
   held-out predictions found the true nearest functional neighbor
   (genome-wide HiG2Vec rank) sits at **median rank 4–5 out of ~19,600 genes**
   for both K562 and RPE1's worst cases — i.e. coverage is not the problem,
   ranking is. The model's own top-1 pick is typically unrelated, and support
   is spread thin (median `support_size` ~23–26, `response_disagreement`
   ~0.44) rather than concentrating on the near-perfect donor.

3. **The nonnegative (convex) retrieval constraint is a measured ceiling on
   both datasets**, and it is larger than on Adamson/Norman:

   | Dataset | Nonnegative-cone MSE | Signed-ridge MSE | Signed-ridge Δ-PCC |
   |---|---:|---:|---:|
   | K562 | 0.00299 | 0.00178 | 0.8324 |
   | RPE1 | 0.00518 | 0.00221 | 0.9052 |

   Source: same `delta_bank_representability` analysis. This headroom is
   *not yet claimed* by anything we've built — Stage A/B operate in
   program-coefficient space but neither adds the ridge-regularized signed
   decoder ("Stage C") that would actually try to realize this ceiling.

4. **Naive sign heuristics don't work and shouldn't be re-tried as-is.** The
   original signed-retrieval experiment (score-sign-split / dual-branch
   negative heads) learned unstable, small, or empty negative branches and
   did not reliably realize the signed-ridge ceiling above — because
   coefficient signs reflect cancellation among *correlated response
   programs*, not semantic opposition to the query (35–41% of negative
   coefficient mass sits on donors with *positive* cosine similarity to the
   target). Source: `delta_coefficient_direction_analysis/v1/ANALYSIS.md`.
   This is exactly why Stage A/B route signed correction through
   program-coefficient space rather than raw-embedding sign.

5. **TxPert has an explicit biological-graph inductive bias we aren't using.**
   See architecture note above: STRING PPI graph, 4-hop GATv2 propagation.
   Our retrieval scorer currently sees only HiG2Vec (GO-embedding) semantic
   similarity — no STRING signal — even though this codebase already has a
   working, unused loader for it (see "Untested levers" below).

## What's been tried, and what it did (Stage A / Stage B)

Per-fold, not just means — Stage B vs. C0 on DE-Δ-PCC (the primary metric):

| Dataset | Stage B beats C0 |
|---|---|
| K562 | 4/5 folds |
| RPE1 | 4/5 folds |

This is a real, consistent signal (16/20 across all four datasets including
Adamson/Norman) — Stage B's rank-consistency mechanism is doing something
real, it's just not enough to overtake TxPert on K562/RPE1's DE metrics yet.
Stage A alone is much weaker/inconsistent on Replogle (2/5 K562, 3/5 RPE1) —
consistent with Stage A's benefit being concentrated on Adamson's
shared-program-contamination problem, not Replogle's ranking problem.

## Untested / available levers, in priority order

1. **Free — not yet run.** `retrieval_composed_delta_entmax_confidence_gain_v2`
   (the retrieval-confidence amplitude gain) was only ever `--prepare-only`
   dry-checked on Adamson fold 0. It has never actually been trained or
   evaluated on real K562/RPE1 data. Zero new code required.

2. **Cheap — untuned.** Stage B's `ot_gene_pert_retrieval_pretrain_rank_consistency_coeff=0.1`
   and `..._num_pairs=64` are screening defaults picked to test "does this
   mechanism work at all," not swept for a K562/RPE1 optimum. Try
   coeff ∈ {0.05, 0.2, 0.5}, num_pairs ∈ {128, 256}.

3. **Moderate, most directly motivated by root cause #5 above.** Turn on
   `ot_gene_pert_use_string: true` (loads a STRING PPI interaction tensor as
   an additional retrieval-key source alongside HiG2Vec — already
   implemented and wired at `finnish_model.py:1463`, just never enabled for
   C0/Stage A/B). This is the closest thing to giving the retrieval model a
   taste of TxPert's graph-structural signal without building a new
   architecture. Directly targeted by root cause #1 (semantic embedding is a
   bad proxy for response similarity here) and #5.

4. **Bigger — real but unclaimed headroom (root cause #3).** Build the
   deferred "Stage C": a ridge-regularized signed decoder operating in
   Stage A's program-coefficient space (not raw gene space, and not raw
   embedding-cosine sign — see root cause #4 for why that failed before).
   Requires new modeling code.

5. **Biggest, riskiest — the honest ceiling of the current architecture
   family.** Full parity with TxPert on DE-PCC/DE-Δ-PCC may require actual
   multi-hop graph message-passing (over STRING/PCNet), not just an
   additional embedding source, because TxPert's core capability — producing
   a sensible answer for a gene with no transcriptional analog but with
   graph connectivity — is structurally unavailable to any model whose
   output must be a (possibly signed) combination of observed training
   deltas. If (1)-(4) don't close the gap, this is the real next research
   direction, not a tuning problem.

**Recommended order:** 1 and 2 first (free/cheap, tell us if we're leaving
something on the table with existing tools), then 3 (cheap, ready, directly
motivated), then 4, with 5 held in reserve as the answer to "how would we
actually match a GNN" if 1–4 plateau.

## Open questions / deferred

- Norman's canonical-overlap leakage (affects both our numbers and possibly
  TxPert's, if it was scored on the same contaminated split) — needs a
  regenerated, canonicalized split before Norman can be discussed at all.
- Whether TxPert's own training data/split matches our five-fold protocol
  exactly, or whether it had access to a different/larger training
  distribution — not yet checked. This affects how "fair" the comparison
  is at a resource-budget level, independent of architecture.
- The `stage_ab_vs_comparators_summary.json` comparator entries currently
  only carry `test/wass2_dist` for TxPert (EMD/Sinkhorn were left out of that
  script's `TXPERT_RECOMPUTED` dict, not out of the source data — the
  recomputation's `summary_metrics.csv` has both). The K562/RPE1 tables above
  were filled in directly from that csv; the JSON should be updated to carry
  EMD/Sinkhorn too so this doesn't have to be redone by hand next time.
