See `AGENTS.md` for data, configs, smoke tests, reconstructed files and remaining tasks.

# Code behind `~/updated_comparison_full.tex`

Every piece of code, config, launcher and small result file that produced the current results table
(`table/updated_comparison_full.tex`, byte-identical to `~/comparison_full.tex`, last edited 2026-10-18).
Datasets (`.h5ad`), checkpoints (`.ckpt/.pt/.pth`), pickles, archives and any text artifact > 5 MB are excluded.

Assembled 2026-10-19 on gnode074 from `/scratch/saigum`, `/scratch/saigum_2`, `/scratch/finish`, `~/` and the
Claude/Codex session transcripts. gnode071's `/scratch` was **not reachable**, so code that only lived there
was rebuilt from the transcripts (see `recovered/`).

- `provenance/PROVENANCE.tsv`: every file, with its source path, sha256, kind and the column it fed.
- `provenance/SKIPPED.tsv`: what was left out and why.
- `provenance/manifests/`: the per-column manifests; `provenance/assemble.py` rebuilds this folder from them.
- Paths inside scripts are the original absolute paths (`/scratch/saigum/...`, `/scratch/saigum_2/...`, `/scratch/finish/...`). Nothing has been rewritten.

## Layout

| Folder | Contents |
|---|---|
| `src/DistributedscNOT/` | Main repo, 2026-10-09 snapshot (`/scratch/saigum_2/DistributedscNOT`): `main.py`, `finnish_model.py`, `models.py`, `utils.py`, `ot-gene-pert/`, `benchmark_runs/*.py`, `configs/`, `job_launch/`, `scripts/`, `TxPert/` (Norman TxPert). This is the closest copy to the code used for TAR, C0-TA, Entmax and OTGenePert. |
| `src/DistributedscNOT_finish4_train/`, `src/DistributedscNOT_finish4_infer/` | Exact trees used by the 2026-10-14 OTGenePert Replogle retrain (train) and its inference (`missing_metrics_inference_20261010/scripts`, `rescore_c0_txpert_convention.py`, `evaluate_saved_txpert_checkpoints.py`). Files ending `*.orig_gnode071` are the unpatched gnode071 originals. |
| `src/DistributedscNOT_saigum_source/benchmark_runs/gears/` | Patched GEARS package used for GEARS Norman and Replogle. |
| `src/PT-RAG_ICLR/` | STATE / PT-RAG code (with `compute_ptrag_metrics.py` after the 2026-10-10 fixes: X+ctrl DE key, real-control DEG, W2/EMD aggregation). Used for State K562/RPE1, PT-RAG K562/RPE1, State Adamson re-eval and PT-RAG Adamson. |
| `src/PT-RAG_ICLR_norman_20261007/` | Same `src/` as above, but the **older** `compute_ptrag_metrics.py` (ctrl+X key wins, DEG ranked against predicted control, W2 not aggregated). Used for the Norman State/PT-RAG run. |
| `src/TxPert/` | Standalone TxPert (`~/TxPert`), used for TxPert Adamson/K562/RPE1. |
| `src/scLAMBDA/`, `src/scLAMBDA_ada_ws/` | scLAMBDA from the Norman bundle (most complete copy) and the `~/ada_ws` copy. The `ada_ws` copy holds the low-memory evaluator that `deg_mean.py` imports through `Path.home()`. |
| `experiments/<run>/` | Per-run launchers, generated configs, setup manifests, status files, per-fold `metrics.json` / `per_condition.csv`, and logs. |
| `recovered/` | Scripts that existed only on gnode071, rebuilt from transcripts. Each file's first lines say which transcript, when it was written, and which edits were replayed. `recovered/inline/<group>/` holds the inline `python - <<EOF` steps that computed metrics. The inline steps that edited or verified the tex are in `table/edit_scripts/inline/`. |
| `table/` | Current table, `history/` (all `comparison_full.before_*.tex`), `cells/` (per-fold values written in each edit), `scripts/` + `edit_scripts/inline/` (the code that edited the tex), `results_json/`, `inventory/` (gap inventories and AGENTS files). |
| `env/` | `uv pip freeze` of `/home2/saigum/envs/gts` (Python 3.10.12). It was used for the 2026-10 runs; older runs may have used other environments. |

## Column → code

Cells are mean ± population SD (ddof=0) over the canonical 5 folds. Datasets: A = Adamson, K = K562, R = RPE1, N = Norman (new split).

| Column | Data | Train / produce predictions | Evaluate | Into table |
|---|---|---|---|---|
| **TAR** | A K R | Training-free; `experiments/tar_fast_retrieval_lab_20260928/` (`tar.py`, `methods.py`, `run_tar.py`, `build_cache*.py`) | `tar_mean_metrics.py` (MSE/PCC/ΔPCC/sign-flip), `tar_extra_metrics.py` (shrink-0.3 W2/EMD), `tar_deg_mean.py --gen mean` → `deg_mean.py` (all in `recovered/`) | Original (pre-10-10) table plus `aggregate_and_update_table.py` (gap fill on 10-10) |
| | N | `build_relabelled_norman.py`, `build_tar_cache_norman.py`, `run_tar.py` | `final_eval_tar_norman.py` (shrink0.3); DEG `tar_deg_mean.py` | same |
| **C0-TA** | A K R | `main.py` with `experiments/c0ta_20260928/configs`, `run_queue.sh`, `~/c0ta_finish/c0ta_finish.sbatch` (job 210). C0 base: `experiments/c0_signed_retrieval_v2/` | `rescore_c0_txpert_convention.py`; DEG `ckpt_infer.py --model c0ta` | same |
| | N | `experiments/c0ta_norman_newsplit_20261004/` | native `ot_gene_pert_metrics.json`; DEG `rescore_native_deg.py` | same |
| **Entmax + retrieval pretraining** | A K R | alias `retrieval_composed_delta_entmax_retrieval_pretrain`; `job_launch/run_entmax_retrieval_only_pretrain.sbatch` → `orchestrate_soft_retrieval_five_datasets.py`; configs in `experiments/entmax_retrieval_pretrain_20260905/` | Welch-based DEG: `run_entmax_deg_inference.sbatch` → `orchestrate_entmax_deg_inference.py` → `infer_entmax_deg_metrics.py` → `entmax_deg_metrics.py`. **Exact run-era (2026-09-11) code: `recovered_20261021/entmax_deg_20260911/`**. The `src/DistributedscNOT` copy is broken (see `smoke_tests/entmax/RESULT.md`). | original table |
| **TxPert** | A | `src/TxPert`, run `adamson_norman_dixit_rerun_20260630`; `scripts/evaluate_txpert_otgenepert_metrics.py` → `test_results.pkl` | `evaluate_saved_txpert_checkpoints.py` (`experiments/txpert_recomputed_20260918/`); DEG via the lowmem evaluator (`recovered/inline/txpert_adamson_deg_lowmem.sh`) | original table plus the 10-10 aggregate |
| | K R | `src/TxPert`, run `replogle_txpert_fixed_splits_20260726` (`experiments/txpert_replogle_train_20260726/`) | `txpert_recomputed_20260918`; DEG from `experiments/txpert_replogle_deg_posthoc/` | original table (via `newfinresultset`) |
| | N | `src/DistributedscNOT/TxPert` + `scripts/{setup,orchestrate}_txpert_fixed_splits.py` (`experiments/txpert_norman_newsplit_train_20260923/`) | `recovered/.../txpert_norman_newsplit_eval_20261010/*` (`--de-key-preference xctrl`, `deg_mean_scoring.py`) | 10-10 aggregate |
| **GEARS** | K R | `experiments/gears_replogle_20261016/scripts/train_gears_fold.py` (wraps `run_gears_fixed_split_benchmark.py`, slow analysis disabled); launcher `run_gears_replogle_gnode074.sbatch` | `score_gears_fold.py` (TxPert-convention scorer + `deg_mean.py`) | `table/scripts/table_add_gears_replogle_column_20261018.py` |
| | N | `run_gears_fixed_split_benchmark.py` (job 10080), `experiments/gears_norman_20261006/` | non-DEG from `summary.json`; sign-flip from `per_pert_deeper_metrics.csv`; DEG `infer_gears_deg.py` → `rescore_gears_norman.py` (recovered) | original table plus the 10-10 aggregate |
| **scLAMBDA** | A K R | `run_sclambda_train_eval_task.py` → `run_sclambda_fixed_split.py` (gnode075, 09-07; launchers recovered); `experiments/sclambda_fixed_splits_20260907/` | `evaluate_sclambda_fixed_split_test_lowmem.py`; DE MSE/PCC/ΔPCC from the 09-13 DE-only recompute; DE sign-flip and DEG from `recovered/.../sclambda_inference_20261010/*` | original table plus the 10-10 aggregate |
| | N | not in the table; the 10-19 eval in `experiments/sclambda_norman_newsplit_20261019/` was still running when this folder was built | | |
| **State** | K R | `src/PT-RAG_ICLR`, `setup_canonical_benchmark.py` / `orchestrate_canonical_benchmark.py`, `run_state_replogle_array.sbatch` (job 16040, 6000 steps); `experiments/state_replogle_20261010/` | `compute_ptrag_metrics.py` | `recovered/.../replace_state_replogle.py` (10-12) |
| | A | re-evaluation of the 09-05 step-6000 checkpoints (no training); `experiments/state_adamson_ckpteval_20261016/` | same | `edit_scripts/inline/*state_adamson*` (10-16) |
| | N | `src/PT-RAG_ICLR_norman_20261007`, job 10447, 10k steps; `experiments/norman_state_ptrag_20261007/` | old `compute_ptrag_metrics.py`; W2/EMD = mean of `per_condition.csv` | original table; W2/EMD added 10-15 |
| **PT-RAG** | K R | `src/PT-RAG_ICLR`, `run_state_ptrag_gnode074.sbatch` (job 21354); `experiments/ptrag_replogle_20261014/` | `compute_ptrag_metrics.py` | `table/scripts/table_write_ptrag_otgp_replogle_norman_w2_20261015.py` |
| | A | retrain (job 24061), train-only retrieval bank; `experiments/ptrag_adamson_20261014/` | same | `edit_scripts/inline/*ptrag_adamson*` (10-16) |
| | N | as State N, folds 0, 1, 3 only | as State N | as State N |
| **OTGenePert** | K R | `src/DistributedscNOT_finish4_train/main.py`, configs in `experiments/otgenepert_replogle_20261014/configs`, `run_otgenepert_replogle_gnode074.sbatch` (job 21355) | `ckpt_infer.py --scope txpert` → `deg_mean.py` | `table_write_ptrag_otgp_replogle_norman_w2_20261015.py` |
| | A | `run_adamson_baseline_two_at_once.py` (run `adamson_norman_dixit_rerun_20260630`); `experiments/otgenepert_adamson_20260630/` | non-DEG from `final_resultset/fold_metrics.json`; DEG `ckpt_infer.py` + `rescore_native_deg.py` | original table plus the 10-10 aggregate |
| | N | `main.py` via `run_norman_single_gene_all_models.sbatch` (09-23); `experiments/otgenepert_norman_20260923/` | `ckpt_infer.py --scope native`; DEG `rescore_native_deg.py` | 10-10 aggregate |

Shared DEG scorer: `deg_mean.py` (truth `top_non_dropout_de_20`; predicted = the top |pred mean − real control mean|; on Norman the X+ctrl key wins).

## Table edit history

| Date | Change | Code |
|---|---|---|
| before 2026-10-10 | Original table supplied on gnode071 | **unknown**; no transcript records how it was built |
| 2026-10-10 | Gap fill of 101 cells (TAR, C0-TA, scLAMBDA, OTGenePert, TxPert, GEARS) | `recovered/.../missing_metrics_inference_20261010/scripts/aggregate_and_update_table.py` + inline caption step |
| 2026-10-12 | State K562/RPE1 column replaced | `replace_state_replogle.py` |
| 2026-10-15 | PT-RAG and OTGenePert K562/RPE1 columns replaced; Norman State/PT-RAG W2/EMD | `table/scripts/table_write_ptrag_otgp_replogle_norman_w2_20261015.py` + `cells.py` |
| 2026-10-16 | State Adamson, then PT-RAG Adamson columns replaced | `table/edit_scripts/inline/20261016_*` |
| 2026-10-18 | GEARS column added to K562/RPE1 | `table/scripts/table_add_gears_replogle_column_20261018.py` |

## Known gaps and caveats

- **Code from gnode071 is reconstructed, not copied.** Recovered scripts reproduce the transcript record: `ckpt_infer.py`, `rescore_native_deg.py` and `deg_mean.py` are byte-identical to the surviving `*.orig_gnode071` copies. Later hand edits made outside a transcript would not be captured. Most of them hard-code `/scratch/saigum/DistributedscNOT`, which does not exist on gnode074.
- **Not recoverable:**
  - how the original pre-10-10 table was built;
  - the per-fold output folders of the 2026-10-10 runs (`missing_metrics_inference_20261010/out`, `sclambda_inference_20261010/out`, the TxPert Norman eval). Their values survive in `table/cells/updated_new_cells.json` and `table/results_json/updated_*.json`;
  - the TxPert Adamson training configs;
  - TxPert evaluator version a61d9bc6 (K562/RPE1 recompute); the included `evaluate_saved_txpert_checkpoints.py` is the next version (d44cb8), which adds an Adamson patch;
  - the training code and configs for the 09-05 State Adamson checkpoints (probably gnode075).
- **Snapshot timing:** `src/DistributedscNOT` is dated 2026-10-09, after the Entmax (09-05) and C0-TA (09-28 to 10-05) training, so it may differ slightly from the code those runs used. For Entmax this is now resolved: the 09-05 training finnish_model (f5844771) and the 09-11 DEG-inference pair (d934419d / 7d527ef8) were rebuilt byte-exact from transcripts (2026-10-21, `recovered_20261021/`).
- **Norman State/PT-RAG DE and DEG:** these cells used the older `compute_ptrag_metrics.py`. It lets the ctrl+X DE key win and ranks DEG against predicted control. The Norman caption's "X+ctrl DE key, mean-based DEG" therefore does not hold for these two columns. Their W2/EMD cells are not affected.
- `src/DistributedscNOT/{distributed_main.py,tra.py}` were already syntax-broken in the source repo and are unused.
