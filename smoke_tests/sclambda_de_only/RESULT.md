# scLAMBDA DE-only recompute (2026-09-13): Adamson fold-0 smoke test

Status: **PASS, with a reconstructed dependency.** The recovered script runs end to end once one helper it imports is rebuilt from the transcript. Run against any surviving copy of that helper module, it **fails**.

This is the step that produced the table's scLAMBDA DE MSE / PCC-DE / ΔPCC-DE: `recovered/scratch/saigum/scLAMBDA/scripts/evaluate_sclambda_de_metrics_only.py`, launched by `recovered/.../job_launch/sclambda_de_metrics_only_1gpu_8gb.sbatch`. Run 2026-10-21 on gnode074, GPU 0 of interactive allocation 33070. Wall time 0:51.

## What ran (`run.sh`)
- **Input:** the 1-epoch Adamson fold-0 checkpoint, `run_metadata.json` and lowmem `sclambda_test_metrics.json` from the 2026-10-19 scLAMBDA smoke test (`smoke_tests/sclambda`). The script updates the metrics JSON in place, so it ran on a copy (`metrics/sclambda_test_metrics.{before,after}.json`).
- **Args and env:** the same as the sbatch loop: `--prediction-batch-size 16 --prediction-control-cells 0` (all 24263 controls), 8 threads.
- **`path_rewrite_wrapper.py`:** the script hard-codes `/scratch/saigum/scLAMBDA` and `/scratch/saigum/DistributedscNOT` as local variables inside `main()`. The wrapper replaces only those two literals and runs the unchanged file:
  - `/scratch/saigum/scLAMBDA` -> `src/scLAMBDA`
  - `/scratch/saigum/DistributedscNOT` -> `shim_dscnot_20260913/` (see below)

## The problem found: `build_condition_to_de_idx(..., single_gene=...)`
- **Attempt 1:** used `src/DistributedscNOT` (d44cb813). It failed with `TypeError: build_condition_to_de_idx() got an unexpected keyword argument 'single_gene'` (`logs/de_only.attempt1_d44cb8_TypeError.log`).
- **No surviving copy has that kwarg.** The copies checked were d44cb813 (src/DistributedscNOT, finish4_infer, saigum_2, /scratch/finish), 4fdc7065 (saigum_source) and 335525c8 (~/ada_ws), via `find /scratch /home2/saigum`.
- **Where it came from:** codex session `~/.codex/sessions/2026/09/07/rollout-2026-09-07T15-48-57-...jsonl`.
  - Line 1625/1626 (2026-09-13T15:16:24Z) patched gnode071 `/scratch/saigum/DistributedscNOT/benchmark_runs/evaluate_saved_txpert_checkpoints.py`, `/scratch/saigum/benchmark_runs/...`, and the three scLAMBDA evaluators (`..._test.py`, `norman_fixed/...`, `..._test_lowmem.py`). The patch adds `*, single_gene: bool = False`, which collapses `GENE+ctrl` DE keys to `GENE` for Replogle.
  - The DE-only script was written 3 minutes later and passes `single_gene=`.
  - That patch is **missing from every copy here**, including `src/scLAMBDA/scripts/evaluate_sclambda_fixed_split_test_lowmem.py` (6b2e5dfb). So `src/scLAMBDA` is not the 09-13 state of gnode071 `/scratch/saigum/scLAMBDA` either.
- **`shim_dscnot_20260913/benchmark_runs/evaluate_saved_txpert_checkpoints.py`** is a minimal shim, not a full file. It contains:
  - `build_condition_to_de_idx`, copied verbatim from the transcript's `sed -n '158,205p'` of that file just before the patch (line 1622), with the patch replayed;
  - `valid_de_gene_indices` and `parse_condition_from_condition_name`, whose text is identical in the transcript and d44cb813.
  The 09-13 function differs from d44cb813 in two ways: d44cb813 dedups indices, and d44cb813 has no `single_gene`.
- **Effect on the table:** for Adamson, `single_gene` is False, so the kwarg changes nothing. For **Replogle K562/RPE1** (`single_gene=True`), the collapse decides whether DE keys match the conditions at all. Without it the script raises "No resolved DE genes". Any re-run of the table's Replogle scLAMBDA DE cells needs this shim or an equivalent.

## Results (smoke checkpoint, 1 epoch; NOT table values)
| key | lowmem evaluator (10-19) | DE-only recompute | 10-10 scorer (10-19) |
|---|---|---|---|
| test/de_mse | 0.461772 | 0.461856 | 0.461810 |
| test/pseudo_bulked_pcc_de | 0.864748 | 0.864735 | 0.864758 |
| test/pseudo_bulked_delta_pcc_de | -0.146298 | **-0.018697** | -0.145487 |

- The other 42 keys are unchanged. Added keys: `n_de_scored_conditions` 18, `de_gene_count` 20, `de_metric_prediction_control_cells` 24263, `de_metrics_recomputed` true.
- 18 of 18 test conditions were scored.
- **DE MSE and PCC-DE agree** across all three evaluators to about 1e-4. The remaining differences come from control sampling.
- **ΔPCC-DE differs by definition, not by bug.**
  - The DE-only script uses `pearson((gt_mean - ctrl_mean)[de], (pred_mean - ctrl_mean)[de])`.
  - The lowmem evaluator and the 10-10 scorer use deltas of normalized-log pseudobulk **sums** (`normalized_log(sum) - normalized_log(ctrl_sum)`).
  - With a 1-epoch model the deltas are close to zero, so the two definitions diverge a lot.
  - **The table's scLAMBDA ΔPCC-DE therefore uses the mean-delta definition** (`de_metric_definition`: "top-20 DE genes; pseudobulk mean; delta from control mean").

## Code identity (`code_identity.md`)
- All executed files under saigum_code match PROVENANCE.tsv and their surviving originals: the recovered script (06b3c413) and the `src/scLAMBDA` lowmem evaluator, `run_sclambda_fixed_split`, and `sclambda/{__init__,model,networks,retrieval,utils}`.
- **The lowmem file is 10-06 (6b2e5dfb), not 09-13.** That doesn't matter here: the seven helpers the DE-only script imports from it are AST-identical between 6b2e5dfb and the 08-10 `src/scLAMBDA_ada_ws` copy (e9779e7d), and the 09-13 patch didn't touch them.
- The shim is new code. It is not in PROVENANCE because it is smoke-test scaffolding.
