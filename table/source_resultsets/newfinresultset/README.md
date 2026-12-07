# Fused results

This folder combines the two existing retrieval result bundles with metrics extracted from the completed scLAMBDA fixed-split training logs.

- `fold_metrics.{csv,json}`: all source fold rows plus completed scLAMBDA folds.
- `summary_metrics.{csv,json}`: all source summary rows plus scLAMBDA aggregates.
- `sclambda_metrics.{csv,json}`: scLAMBDA-only fold metrics.
- `sclambda_training_history.{csv,json}`: every loss/validation pair printed at epochs 10, 20, 30, 40, and 50.
- `plots/`: retrieval-style and comprehensive metric-group plots for every dataset.
- `sclambda_plots/`: scLAMBDA fold histories and the cross-dataset summary plot.
- `plot_final_resultset.py`: reproducible plot generator.
- `audit_missing_metrics.py`: reports missing model/metric combinations and distinguishes common from model-family-specific metrics.

The new held-out evaluation scripts are in `scLAMBDA/scripts/`. They add `test/deg_overlap`, `test/deg_accuracy`, `test/deg_precision`, `test/deg_recall`, `test/deg_f1`, and `test/deg_jaccard`, using the dataset `top_non_dropout_de_20` labels and top-K Welch-test DE predictions.

`evaluate_prediction_artifact.py` and `orchestrate_prediction_artifact_metrics.py` can score existing TxPert `test_results.pkl` artifacts and merge their common/DE metrics. The TxPert artifact batch file is `scLAMBDA/txpert_artifact_metrics_gnode075.sbatch`.
- `metric_schema.json`: metric meanings and fields that scLAMBDA did not report.
- `fusion_manifest.json`: source paths, row counts, and failed scLAMBDA tasks.
- `differentiable_retrieval_comparison.{csv,json,md}`: matched summary-mean comparisons between differentiable retrieval and hard top-k retrieval.
- `merge_differentiable_retrieval.py`: reproducible merge/comparison script for `differentiable_retrieval_metrics.json`.
- `merge_entmax_retrieval.py`: idempotent merge script for the completed five-dataset Entmax retrieval benchmarks.
- `plot_entmax_comparison.py`: focused six-model Entmax comparison plot generator.
- `entmax_comparison_plots/`: compact bar and radar plot sets for the two Entmax variants versus OTGenePert, non-retrieval TxPert, scLAMBDA, and GEARS, plus the comparison report.
- `complete_metrics_table.md`: Markdown table of the mostly complete shared metrics for the named competitors, selected soft retrieval, and the separate best entmax retrieval-pretraining entry.
- `remaining_experiments.md`: agent-facing inventory of unfinished folds, missing model/dataset runs, and incomplete metric fields.
- `txpert_metric_updates.csv`: TxPert plot overlays. Four recomputed datasets include fold SDs; the retained Dixit update is mean-only.
- `txpert_recomputed.json`: newer TxPert summary means and fold SDs for Adamson, Norman, and both Replogle datasets. The fused summary rows carry these values; original TxPert fold rows remain unchanged because this source has no per-fold records.
- `signed_retrieval_v2_all_folds_metrics.json`: complete C0/S1/S2 metrics for 60 folds on four datasets. `merge_signed_retrieval_v2_txpert.py` fuses this source and the TxPert summaries into the canonical tables; `analyze_signed_retrieval_v2.py` creates the uncertainty-aware comparison in `signed_retrieval_v2_comparison.md` with per-metric audit data in `signed_retrieval_v2_metric_comparisons.csv`.
- `txpert_consolidation_audit.json`: provenance and metric fields consolidated for regular TxPert/TxPert-native rows.
- `new_mercs_merge_audit.json`: audit of the metric fields merged from `new_mercs/final_resultset`.
- `sclambda_fixed_splits_20260801/`: scLAMBDA logs and metadata (checkpoints remain at their original paths).

Completed differentiable-retrieval rows are stored with a `_differentiable` model suffix and `retrieval_mode=differentiable_soft_retrieval`, so they do not overwrite the hard top-k rows. Incomplete differentiable jobs are documented in `fusion_manifest.json` and are not added as metric rows.

Completed hard-Entmax rows use model ID `retrieval_composed_delta_entmax`; the retrieval-pretraining variant uses `retrieval_composed_delta_entmax_retrieval_pretrain`. Both use `retrieval_mode=entmax` and retain their source benchmark paths in the fused tables and manifest.

Regenerate the focused comparison figures with:

```bash
python3 plot_entmax_comparison.py
```

scLAMBDA rows now include held-out test metrics computed from the trained checkpoints with the same metric definitions used by the OTGenePert/TxPert result bundles. Training loss and validation Pearson correlation delta remain in the `sclambda/` fields.
