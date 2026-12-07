# TxPert smoke test: Adamson fold 0

**Status: PASS.** Every stage ran end to end: cache, then train, then predict, then the table evaluator, then lowmem DEG. Two runtime redirects were needed and are listed below. src/ was not modified.

## What ran
Commands are in `run.sh`; logs are in `run.log`, with progress bars stripped. Heavy outputs are in the scratchpad `smoke_out/txpert/`.

| Step | Code | Wall time |
|---|---|---|
| 1. Cache: `de_adata_test.h5ad`, `splits/train_test_split.pkl`, `subgroup.pkl` | `src/TxPert/scripts/setup_txpert_fixed_splits.py`, run through `setup_wrapper.py` | 6 s |
| 2. Train, 1 epoch (860 steps, bs 64) | `src/TxPert/main.py` (hydra), run through `python_txpert_data.sh` | 2 m 38 s |
| 3. Predict to `test_results.pkl` (7353 cells), plus that script's own metrics | `src/TxPert/scripts/evaluate_txpert_otgenepert_metrics.py`. It calls `main.py mode=predict` on `epoch=0-step=860.ckpt`, the best `val_pearson_delta` checkpoint. | 13 m 49 s, mostly exact all-pairs p-values |
| 4. Table metric evaluator | `src/DistributedscNOT/benchmark_runs/evaluate_saved_txpert_checkpoints.py` (d44cb8, the version that produced `txpert_recomputed_20260918_adamson`), `--skip-predict` on the local pkl | 52 s |
| 5. DEG, lowmem | `src/scLAMBDA_ada_ws/scripts/evaluate_prediction_artifact_lowmem.py`, as in `recovered/inline/txpert_adamson_deg_lowmem.sh` | 2 m 23 s |

**Test conditions:** the split has 18 held-out conditions and 16 were predicted. The missing two, SLMO2 and TIMM23, are filtered out by TxPert because they are absent from `gears_gene_set.csv`. The 09-18 recompute shows the same 18/16 count and the same two missing conditions for fold 0. All 16 have 20 resolved DE genes, PCC differs from PCC-DE, there are no cell-count mismatches, and every value is finite.

**Metric keys (table evaluator):**
- Error and correlation: `test/mse`, `de_mse`, `pseudo_bulked_pcc`, `pseudo_bulked_pcc_de`, `pseudo_bulked_delta_pcc`, `pseudo_bulked_delta_pcc_de`.
- Sign flip: `signflip_percentage`, `singflip_percentage_de`.
- Distribution: `wass2_dist`, `emd_dist`, `sinkhorn_dist`, `sliced_wasserstein_dist`, `mmd`, `avg_pvalue`.
- Counts: `n_test_conditions`, `n_predicted_conditions`, `n_de_conditions`.

**Metric keys (lowmem):** `test/deg_overlap`, `accuracy`, `precision`, `recall`, `f1`, `jaccard`, plus `deg_scored_conditions` = 16. Its DE fields equal the global fields, as the recovered script notes, so they were not used.

Small outputs are in `metrics/`. These are smoke values, not table values.

## Changed config keys
The real config is `experiments/txpert_adamson_train_20260630/generated_configs_REGENERATED/adamson/gat/fold_0.yaml`. The smoke copy is `configs/fold_0.yaml`.
- `datamodule.cache_dir`: `/scratch/saigum/TxPert/cache/fixed_splits/adamson` → `smoke_out/txpert/cache/fixed_splits/adamson`
- `training.default_root_dir` and `training.checkpoint_dir`: `/scratch/saigum/TxPert/runs/...adamson_norman_dixit_rerun_20260630/...` → `smoke_out/txpert/fakeroot/runs/fivefold_fixed_splits/smoke_adamson/...`
- `training.max_epochs`: 50 → 1

No other key changed. I also checked the REGENERATED config against what `setup_txpert_fixed_splits.py` generates today. Apart from paths, the only difference is that today's generator adds `model.retrieval_enabled: false`, `retrieval_top_k: 5` and `retrieval_temperature: 0.1`. All three are no-ops; the REGENERATED header already says those keys were stripped.

## Wrappers and runtime redirects (no source edits)
- **`setup_wrapper.py`:** sets `setup_txpert_fixed_splits.SOURCE_DATA_ROOT` to `/scratch/saigum_code/data/datasets`. The original value, `/scratch/saigum/DistributedscNOT/datasets`, does not exist here. The split root goes through the script's own `--split-root` flag.
- **`python_txpert_data.sh`:** sets `gspp.constants.DATA_DIR` to `/scratch/saigum_code/data/txpert_data` before `gspp.data.*` is imported (see Problems). It is also passed as `--python-bin` so the predict subprocess gets the same redirect.
- **fake `--txpert-root`** (`smoke_out/txpert/fakeroot`): both eval scripts look for `<txpert-root>/runs/fivefold_fixed_splits/<run>/...`. The fake root holds symlinks `main.py`, `gspp` and `configs` into `src/TxPert`, plus a real `runs/`. Python resolves the `main.py` symlink, so `gspp` imports from `src/TxPert`, as the trace confirms.
- **lowmem DEG:** the original inserts the absent `/scratch/saigum/{scLAMBDA,DistributedscNOT}` into `sys.path`. Here `src/DistributedscNOT_finish4_infer` was appended as a stand-in for `benchmark_runs.evaluate_saved_txpert_checkpoints` (same d44cb8 bytes as `src/DistributedscNOT`).

## Imports resolved (`__file__`, non-site-packages)
- **Train and predict:** `__main__` → `src/TxPert/main.py`; `gspp.*` (constants, predictor, data.datamodule, data.graphmodule, data.data_utils, models.*, retrieval, metrics, evaluation, utils) → `/scratch/saigum_code/src/TxPert/gspp/...`.
- **Table evaluator:** `__main__` → `src/DistributedscNOT/benchmark_runs/evaluate_saved_txpert_checkpoints.py`. It imports no repo modules.
- **Lowmem:**
  - `__main__` → `src/scLAMBDA_ada_ws/scripts/evaluate_prediction_artifact_lowmem.py`
  - `evaluate_sclambda_fixed_split_test_lowmem` → `src/scLAMBDA_ada_ws/scripts/...` (e9779e)
  - `benchmark_runs.evaluate_saved_txpert_checkpoints` → `src/DistributedscNOT_finish4_infer/...`
- **Third-party:** torch, lightning, torch_geometric, hydra, scanpy, anndata, ot and ignite all come from `/home2/saigum/envs/gts/lib/python3.10/site-packages`. TxPert is not pip-installed; it is imported from its own tree. The original 06-30 environment is not recorded; TxPert's README suggests a Python 3.12 uv venv, while gts is 3.10.

## Code identity
Every file ran with sha256 equal to PROVENANCE and to the surviving original. `diff -rq src/TxPert ~/TxPert` shows no differing shared files; the only differences are pycache, cache, lightning_logs, `.agents`, license.pdf and the empty `data/graphs`.

| file executed/imported | sha256 (12) | in PROVENANCE | == recorded | original src | src exists | src sha == |
|---|---|---|---|---|---|---|
| src/DistributedscNOT/benchmark_runs/evaluate_saved_txpert_checkpoints.py | d44cb813a097 | yes | True | /scratch/saigum_2/DistributedscNOT/benchmark_runs/evaluate_saved_txpert_checkpoints.py | True | True |
| src/DistributedscNOT_finish4_infer/benchmark_runs/evaluate_saved_txpert_checkpoints.py | d44cb813a097 | yes | True | /scratch/finish/4_otgenepert_deg_replogle/code/DistributedscNOT_original/benchmark_runs/evaluate_saved_txpert_checkpoints.py | True | True |
| src/TxPert/gspp/constants.py | 45d7b50496a5 | yes | True | /home2/saigum/TxPert/gspp/constants.py | True | True |
| src/TxPert/gspp/data/data_utils.py | c8ff992831c7 | yes | True | /home2/saigum/TxPert/gspp/data/data_utils.py | True | True |
| src/TxPert/gspp/data/datamodule.py | e51e21869fee | yes | True | /home2/saigum/TxPert/gspp/data/datamodule.py | True | True |
| src/TxPert/gspp/data/graphmodule.py | 018d66c58de0 | yes | True | /home2/saigum/TxPert/gspp/data/graphmodule.py | True | True |
| src/TxPert/gspp/evaluation.py | f8955ba28def | yes | True | /home2/saigum/TxPert/gspp/evaluation.py | True | True |
| src/TxPert/gspp/metrics.py | a8e7c34833ed | yes | True | /home2/saigum/TxPert/gspp/metrics.py | True | True |
| src/TxPert/gspp/models/basal_state_models/mlp.py | 10094e63e727 | yes | True | /home2/saigum/TxPert/gspp/models/basal_state_models/mlp.py | True | True |
| src/TxPert/gspp/models/basal_state_models/moe.py | aef2e3862226 | yes | True | /home2/saigum/TxPert/gspp/models/basal_state_models/moe.py | True | True |
| src/TxPert/gspp/models/basal_state_models/vae.py | 9957db8715b7 | yes | True | /home2/saigum/TxPert/gspp/models/basal_state_models/vae.py | True | True |
| src/TxPert/gspp/models/baselines.py | 91ffa5968941 | yes | True | /home2/saigum/TxPert/gspp/models/baselines.py | True | True |
| src/TxPert/gspp/models/pert_models/basic_gnn.py | b152829cc749 | yes | True | /home2/saigum/TxPert/gspp/models/pert_models/basic_gnn.py | True | True |
| src/TxPert/gspp/models/pert_models/exphormer.py | bbf96278e6d7 | yes | True | /home2/saigum/TxPert/gspp/models/pert_models/exphormer.py | True | True |
| src/TxPert/gspp/models/pert_models/hybrid_wrapper.py | 39d18e460842 | yes | True | /home2/saigum/TxPert/gspp/models/pert_models/hybrid_wrapper.py | True | True |
| src/TxPert/gspp/models/pert_models/multi_graph.py | d69a86890bf4 | yes | True | /home2/saigum/TxPert/gspp/models/pert_models/multi_graph.py | True | True |
| src/TxPert/gspp/models/txpert.py | 2e815be83573 | yes | True | /home2/saigum/TxPert/gspp/models/txpert.py | True | True |
| src/TxPert/gspp/predictor.py | a1ce336dc3c6 | yes | True | /home2/saigum/TxPert/gspp/predictor.py | True | True |
| src/TxPert/gspp/retrieval.py | e80b36c3d0a4 | yes | True | /home2/saigum/TxPert/gspp/retrieval.py | True | True |
| src/TxPert/gspp/utils.py | 74e7d9e13026 | yes | True | /home2/saigum/TxPert/gspp/utils.py | True | True |
| src/TxPert/main.py | 0d04ade46e90 | yes | True | /home2/saigum/TxPert/main.py | True | True |
| src/TxPert/scripts/evaluate_txpert_otgenepert_metrics.py | bcafd151b918 | yes | True | /home2/saigum/TxPert/scripts/evaluate_txpert_otgenepert_metrics.py | True | True |
| src/TxPert/scripts/setup_txpert_fixed_splits.py | 78ae5ab4912e | yes | True | /home2/saigum/TxPert/scripts/setup_txpert_fixed_splits.py | True | True |
| src/scLAMBDA_ada_ws/scripts/evaluate_prediction_artifact_lowmem.py | 92c09c805b52 | yes | True | /home2/saigum/ada_ws/scLAMBDA/scripts/evaluate_prediction_artifact_lowmem.py | True | True |
| src/scLAMBDA_ada_ws/scripts/evaluate_sclambda_fixed_split_test_lowmem.py | e9779e7da020 | yes | True | /home2/saigum/ada_ws/scLAMBDA/scripts/evaluate_sclambda_fixed_split_test_lowmem.py | True | True |

**Caveat:** `~/TxPert` is the copy that survives on this node; it is not necessarily the 06-30 gnode071 `/scratch/saigum/TxPert` state. That state is unverifiable, and today's setup script already carries the later `retrieval_*` keys. The table's Adamson metrics were computed by `evaluate_saved_txpert_checkpoints.py` d44cb8 on the archived 07-11 predictions, with `--txpert-root /scratch/saigum/DistributedscNOT/TxPert`.

## Problems / missing from /scratch/saigum_code
1. **Data missing inside `src/TxPert`'s own tree.**
   - `gspp/constants.py` hard-codes `DATA_DIR = <src/TxPert>/data`. `datamodule.py` reads `DATA_DIR/master_gene_set_sorted.csv`, `gears_gene_set.csv` and `pharos_mean_rank.csv`. `graphmodule.py` defaults to `DATA_DIR/graphs/{go/go_top_50.csv,string/v11.5.parquet}`.
   - `src/TxPert/data/` holds only `preprocessing_utils.py`, so training fails at once with FileNotFoundError on `master_gene_set_sorted.csv`.
   - `~/TxPert/data/graphs/{go,string}` are **empty directories**, not symlinks, so `~/TxPert` cannot run on this node either.
   - Copies of the three CSVs exist at `src/DistributedscNOT/TxPert/data/` (sha equal) and `/scratch/saigum/source/DistributedscNOT/TxPert/data/`. The graphs are in `data/txpert_graphs` (symlinks into that source tree).
   - **Added:** `/scratch/saigum_code/data/txpert_data/` containing symlinks for the three CSVs, plus `graphs` → `data/txpert_graphs`.
   - **For a no-wrapper run**, src/TxPert expects these files inside its own tree, at `src/TxPert/data/{master_gene_set_sorted.csv,gears_gene_set.csv,pharos_mean_rank.csv,graphs/}`. You would have to add those symlinks there; I did not touch src.
2. The `cache_dir` keys are not CLI-overridable from the eval scripts: `evaluate_*` take `--txpert-root` and look for `runs/` under it, which is why the fake root is needed. The defaults of both scripts point at `/scratch/saigum/...`.
3. `evaluate_txpert_otgenepert_metrics.py` (the 07-11 path) computes **exact** all-pairs p-values: 13.8 min and 13 cores for one small Adamson fold. Its DE fields are 0, which is the known old DE bug that motivated the 09-18 recompute. The table did not use its metrics, only its `test_results.pkl`.
4. The TxPert Adamson training configs are lost. The REGENERATED config was used as instructed.
