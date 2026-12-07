# Comparison-metric work in this directory

When working on missing comparison metrics, read [`incomplete_metric_triples.md`](incomplete_metric_triples.md) first. It is the current inventory for the four tables in `results_table/comparison_full.tex`. The user cares about MSE, DE MSE, PCC, DE PCC, ΔPCC, DE ΔPCC, sign-flip fraction, DE sign-flip fraction, one W2/EMD distance, and DEG overlap/accuracy/precision/recall/F1/Jaccard. Ignore average p-value, Sinkhorn, sliced Wasserstein, and MMD when deciding whether this requested metric set is complete. Count the W2/EMD slot as complete if either is measured; do not equate their numerical values.

The incomplete entries are:

| Dataset(s) | Metric(s) | Model(s) |
|---|---|---|
| Adamson, Replogle K562 Essential, Replogle RPE1 Essential | PCC; W2/EMD | TAR |
| Same three | All six DEG recovery metrics | TAR, C0-TA, scLAMBDA, OTGenePert |
| Same three | DE sign-flip fraction | scLAMBDA |
| Same three | DE MSE; DE PCC; DE ΔPCC; DE sign-flip fraction | State, PT-RAG |
| Adamson | All six DEG recovery metrics | TxPert |
| Norman, new split | All six DEG recovery metrics | TAR, C0-TA, TxPert, GEARS |
| Norman, new split | Sign-flip fraction; DE sign-flip fraction | GEARS |
| Norman, new split | W2/EMD | State, PT-RAG |

Each row expands to every dataset × metric × model combination listed. There are **139 incomplete slots among displayed model columns**. On Norman, scLAMBDA has no held-out test metrics; OTGenePert test fields are source-marked placeholders; Entmax + retrieval pretraining has no matching new-split results; PT-RAG is missing folds 2 and 4. These additional gaps are explained in `incomplete_metric_triples.md`.

Before adding a value, inspect its source artifact and confirm the dataset, fold, evaluation scope, split, metric definition, and whether it is a genuine held-out test measurement. For Adamson and the two Replogle datasets, the table uses TAR/C0-TA **TxPert-convention** scores. Norman uses a **new split**, and PT-RAG has only three completed folds. Do not fill a gap with a placeholder, training/validation metric, a value from another scope or split, or an invented estimate. If a source changes, recount the gaps and update both this file and `incomplete_metric_triples.md`.
