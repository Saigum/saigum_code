<!-- RECOVERED from transcript /home2/saigum/.claude/projects/-scratch-saigum-DistributedscNOT/03a0c672-5b10-4e09-9985-8d32a9784ae4.jsonl at 2026-10-10T13:39:33.306Z; original path /scratch/saigum/DistributedscNOT/AGENTS_incomplete_helper.md on gnode071; history replayed in order: Write@2026-10-10T13:39:33.306Z; python-patch@2026-10-12T04:22:08.584Z; may differ from final version if later edited outside the transcripts. final version identical to ~/AGENTS.md -->
# Comparison-metric work in this directory

When working on missing comparison metrics, read [`incomplete_metric_triples.md`](incomplete_metric_triples.md) first. It is the current inventory for the four tables in `~/comparison_full.tex`.

The user cares about these metrics:
- MSE, DE MSE, PCC, DE PCC, ΔPCC, DE ΔPCC;
- sign-flip fraction and DE sign-flip fraction;
- one W2/EMD distance;
- DEG overlap, accuracy, precision, recall, F1 and Jaccard.

Ignore average p-value, Sinkhorn, sliced Wasserstein and MMD when deciding whether this metric set is complete. Count the W2/EMD slot as complete if either distance is measured, and do not equate their numerical values.

DEG recovery is **mean-based**: truth = `top_non_dropout_de_20`, and predicted = the |truth| genes with the largest |predicted mean − control mean|. Use `benchmark_runs/missing_metrics_inference_20261010/scripts/deg_mean.py`. On Norman, the **X+ctrl** DE key wins when both orientations exist.

As of 2026-10-12 the incomplete entries are:

| Dataset(s) | Metric(s) | Model(s) |
|---|---|---|
| Adamson | DE MSE; DE PCC; DE ΔPCC; DE sign-flip fraction | State, PT-RAG |
| Replogle K562 Essential, Replogle RPE1 Essential | DE MSE; DE PCC; DE ΔPCC; DE sign-flip fraction | PT-RAG (launcher `/scratch/saigum_2/run_ptrag_replogle_array.sbatch`, not yet run) |
| Replogle K562 Essential, Replogle RPE1 Essential | All six DEG recovery metrics | OTGenePert (no checkpoints found) |
| Norman, new split | W2/EMD | State, PT-RAG |

Each row expands to every dataset × metric × model combination listed. There are **30 incomplete slots among displayed model columns** (down from 139).

On K562 and RPE1, the whole State column comes from the 2026-10-11 retrain in `/scratch/saigum_2/runs/state_replogle_20261010`; its average p-value and MMD are shown as `--`.

On Norman:
- scLAMBDA and Entmax + retrieval pretraining have no new-split results, so no column is shown.
- PT-RAG is missing folds 2 and 4.
- The TxPert column is now from the new split.
- OTGenePert was added from its new-split checkpoints.

Before adding a value, inspect its source artifact and confirm the dataset, fold, evaluation scope, split, metric definition, and that it is a genuine held-out test measurement. For Adamson and the two Replogle datasets, the table uses TAR/C0-TA **TxPert-convention** scores. Norman uses a **new split**, and PT-RAG has only three completed folds. Do not fill a gap with a placeholder, a training/validation metric, a value from another scope or split, or an invented estimate. If a source changes, recount the gaps and update both this file and `incomplete_metric_triples.md`.
