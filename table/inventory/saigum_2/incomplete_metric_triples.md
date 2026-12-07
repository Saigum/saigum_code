# Incomplete comparison metrics

As checked on 2026-10-10 against [`results_table/comparison_full.tex`](results_table/comparison_full.tex) and [`norman_measured_metrics_all_models_20261008.json`](norman_measured_metrics_all_models_20261008.json).

This is the requested **(dataset, metric, model)** inventory. The required metric set is MSE, DE MSE, PCC, DE PCC, ΔPCC, DE ΔPCC, sign-flip fraction, DE sign-flip fraction, one W2/EMD distance, and six DEG recovery metrics. The six DEG recovery metrics are **overlap, accuracy, precision, recall, F1, and Jaccard**. A W2/EMD slot is complete when **either** W2 or EMD is reported; their numerical values are not assumed equal. Average p-value, Sinkhorn, sliced Wasserstein, and MMD are outside this inventory.

Each row below means **every combination** of the listed datasets, metrics, and models is incomplete. “All three” means Adamson, Replogle K562 Essential, and Replogle RPE1 Essential.

| Dataset(s) | Metric(s) | Model(s) | Incomplete triples |
|---|---|---|---:|
| All three | PCC; W2/EMD | TAR | 6 |
| All three | DEG overlap; accuracy; precision; recall; F1; Jaccard | TAR, C0-TA, scLAMBDA, OTGenePert | 72 |
| All three | DE sign-flip fraction | scLAMBDA | 3 |
| All three | DE MSE; DE PCC; DE ΔPCC; DE sign-flip fraction | State, PT-RAG | 24 |
| Adamson | DEG overlap; accuracy; precision; recall; F1; Jaccard | TxPert | 6 |
| Norman, new split | DEG overlap; accuracy; precision; recall; F1; Jaccard | TAR, C0-TA, TxPert, GEARS | 24 |
| Norman, new split | Sign-flip fraction; DE sign-flip fraction | GEARS | 2 |
| Norman, new split | W2/EMD | State, PT-RAG | 2 |
| **Total in displayed model columns** | | | **139** |

## Whole-model and fold gaps on Norman

These are separate from the 139 blank metric slots above:

- **scLAMBDA:** five training/validation log records exist, but there is no held-out test metric artifact. All 15 required test metrics are unavailable on the new split.
- **OTGenePert:** five artifacts exist, but the source explicitly marks their test metrics as placeholders. Treat all 15 required test metrics as unavailable, including fields containing zero. A nonzero average p-value does not make the placeholder test output valid.
- **Entmax + retrieval pretraining:** no matching new-split Norman result is present in the Norman source file. All 15 required metrics are unavailable *for this split*; older Norman results must not be substituted.
- **PT-RAG:** folds 2 and 4 failed during training. Its table values use folds 0, 1, and 3 only. W2/EMD is also absent from those three completed folds.

The **139** count covers missing metric slots only in models displayed in the four full tables. It does not count the three omitted Norman model columns or missing PT-RAG folds as additional table cells. For Adamson and both Replogle datasets, TAR and C0-TA use the **TxPert-convention** scope; a value missing in that scope may exist under a different evaluation scope.
