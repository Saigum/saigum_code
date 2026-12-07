# RECOVERED inline code from transcript /home2/saigum/.claude/projects/-scratch-finish/57fb4e23-b414-4d3a-bc01-a19ff04e58aa.jsonl
# tool_use id toolu_01DckWb8opja2PcyyYhUXHC3 at 2026-10-15T08:13:24.185Z (UTC); ran on gnode074 unless noted
# Purpose: Check State/PT-RAG W2/EMD protocol comparability (Task 3) vs other W2 cells
# Full original Bash command (shell context) is reproduced below as comments; the python heredoc body follows.
#
# | grep -niE "w2|wass|emd|sample_size|exact|all-cell|mmd|p-value" /scratch/finish/reference/incomplete_metric_triples.md | cut -c1-400; echo ===; /home2/saigum/envs/gts/bin/python -c "
# | import json
# | s=json.load(open('/scratch/finish/reference/state_replogle_results/runs/replogle_k562_essential/fold_0/state/metrics/metrics.json'))
# | p=json.load(open('/scratch/saigum_2/runs/ptrag_replogle_20261014/results/runs/replogle_k562_essential/fold_0/ptrag/metrics/metrics.json'))
# | for k in ['test/distribution_metrics_approximate','test/distribution_sample_size','test/mmd','test/sinkhorn_dist','test/sliced_wasserstein_dist','test/pvalue_skipped']: print(k, s.get(k), p.get(k))
# | n=json.load(open('/scratch/finish/3_norman_w2emd_state_ptrag/copied_from_gnode074/runs/norman/fold_0/state/metrics/metrics.json'))
# | print('norman state:',{k:n.get(k) for k in ['test/distribution_metrics_approximate','test/distribution_sample_size','test/wass2_dist']})
# | "


import json
s=json.load(open('/scratch/finish/reference/state_replogle_results/runs/replogle_k562_essential/fold_0/state/metrics/metrics.json'))
p=json.load(open('/scratch/saigum_2/runs/ptrag_replogle_20261014/results/runs/replogle_k562_essential/fold_0/ptrag/metrics/metrics.json'))
for k in ['test/distribution_metrics_approximate','test/distribution_sample_size','test/mmd','test/sinkhorn_dist','test/sliced_wasserstein_dist','test/pvalue_skipped']: print(k, s.get(k), p.get(k))
n=json.load(open('/scratch/finish/3_norman_w2emd_state_ptrag/copied_from_gnode074/runs/norman/fold_0/state/metrics/metrics.json'))
print('norman state:',{k:n.get(k) for k in ['test/distribution_metrics_approximate','test/distribution_sample_size','test/wass2_dist']})


# ---- recorded output (truncated) ----
# > 8:- one W2/EMD distance;
# > 11:A W2/EMD slot counts as complete when **either** W2 or EMD is reported; the two values are not assumed equal. Average p-value, Sinkhorn, sliced Wasserstein and MMD are outside this inventory.
# > 20:| Norman, new split | W2/EMD | State, PT-RAG | 2 | Held at the user's request. Verified per-fold values exist on gnode074, in `.../state_ptrag/results_rerun_20261007/runs/norman/fold_k/{state,ptrag}/metrics/per_condition.csv`. |
# > 28:  - PCC is computed from deterministic predicted means (control mean + Δ). This construction reproduces the table's existing TAR column exactly.
# > 29:  - W2/EMD come from shrink-0.3 generated cells, the same generator as the Norman TAR column.
# > 33:  - Adamson/K562/RPE1 use TxPert-convention scope and reproduce `c0_rescore/c0_target_aligned` metrics exactly.
# > 36:- **OTGenePert, Adamson:** DEG from the zipped checkpoints, native scope. The reloaded MSE, DE-MSE and W2 match `final_resultset` within sampling noise.
# > 44:Every State cell in the K562 and RPE1 tables now comes from the 2026-10-11 retrain in `/scratch/saigum_2/runs/state_replogle_20261010` (`run_state_replogle_array.sbatch`: canonical five-fold splits identical to the other columns', 6000 steps, `compute_ptrag_metrics.py`). Its metrics use top-20 `rank_genes_groups_cov_all` DE genes (TxPert convention), mean-based DEG, and exact all-cell W2/EMD; 2
# > 53:  Folds 2–4 configs were rebuilt from fold 0 by substituting the fold index; that rule reproduces fold 1 exactly. Its average p-value is not computed.
# > 68:- **GEARS Norman fold 0** used a different control-cell pairing (`cell_graphs.pkl` race in the original run), so its sign-flip reproduces to within 0.005 rather than exactly.
# > ===
# > test/distribution_metrics_approximate False False
# > test/distribution_sample_size 0 0
# > test/mmd 2.4781992533254826e-06 0.0
# > test/sinkhorn_dist 9708.96625727245 9720.810848252415
# > test/sliced_wasserstein_dist 0.12713812084094575 0.13171573451986895
# > test/pvalue_skipped True True
# > norman state: {'test/distribution_metrics_approximate': False, 'test/distribution_sample_size': 0, 'test/wass2_dist': None}
