# Entmax + retrieval pretraining (alias retrieval_composed_delta_entmax_retrieval_pretrain): Adamson fold-0 smoke test

Status: **PARTIAL**
- Training works.
- The Welch-DEG evaluator in `src/DistributedscNOT` **fails** against its own `finnish_model.py`.
- The DEG evaluator from the 2026-10-06 tree `src/DistributedscNOT_saigum_source` works on the same checkpoint.

## Commands / wall time (see `run.sh`)
1. **Training.** GPU 0 of the interactive allocation, wall 19:13.
   - Command: `cd src/DistributedscNOT && python -u main.py --config_path smoke_tests/entmax/fold_0_smoke.yaml`.
   - This is the call `orchestrate_soft_retrieval_five_datasets.py` makes, with cwd = REPO_ROOT.
   - Budget: 1 pretrain epoch, 1 retrieval-pretrain epoch, 1 training epoch.
   - Native test metrics cover 14 scored conditions; `metrics/train_native_ot_gene_pert_metrics.json` has the full set.
2. **Welch DEG, as `run_entmax_deg_inference.sbatch` -> `infer_entmax_deg_metrics.py`.**
   - Same args: matched_test controls, top_non_dropout_de_20 / rank_genes_groups_cov_all, top-k 20, seed 0.
   - Run as a single process (no torchrun; the script falls back when RANK is unset), with a hand-written 1-task manifest (`manifest.json`). The orchestrator only scans `/scratch/saigum/...` run roots.
   - With `src/DistributedscNOT/benchmark_runs/infer_entmax_deg_metrics.py` (753aa0f1) it **FAILS after 37 s**:
     `ValueError: Retrieval bank shape mismatch for 'ARHGAP22+ctrl': indices=(55, 1) deltas=(55, 5060)` (`metrics/failure_src_DistributedscNOT_infer.json`).
   - Cause:
     - The 10-09 `finnish_model.prepare_ot_gene_pert_data` now builds `bank_gene_pert_idx` as a 2-D (n_bank, n_genes_per_pert) tensor; that is the multi-gene bank support (`bank_gene_pert_idx.ndim == 1` branches in finnish_model.py).
     - `infer_entmax_deg_metrics._validate_retrieval_inputs` still requires it to be 1-D.
     - So this evaluator cannot run with the finnish_model shipped next to it. The table's Entmax DEG ran 09-05 with older code.
3. **Retry with `src/DistributedscNOT_saigum_source`.** CPU, ~30 s. That tree is the Norman bundle, `/scratch/saigum/source/DistributedscNOT`, 2026-10-06, with infer script 4a7e90b8 and finnish_model 8838992c.
   - It loads the 10-09-trained checkpoint with strict=True and **succeeds**: 14 test conditions, 6885 test cells, 5060 genes.
   - Key set identical to `experiments/entmax_retrieval_pretrain_20260905/entmax_deg_inference/adamson/fold_0/deg_metrics.json`.
   - Output: `metrics/deg_metrics_saigum_source_infer.json`, with keys deg_overlap/accuracy/precision/recall/f1/jaccard/true/pred count, deg100/200 (delta) PCC and deg_scored_conditions.
   - deg_overlap is 0.0 after 1 epoch. The original fold 0 was also 0.0, so this is not alarming.
   - That tree has no `ot-gene-pert/dataset` link. A config copy (`fold_0_smoke_saigum_source_infer.yaml`) therefore changes only `model.ot_gene_pert_root`, pointing it at a smoke_out dir. That dir holds symlinks to `saigum_source/ot-gene-pert/*.py` and to `data/ot-gene-pert_dataset`.

## Changed config keys vs `experiments/entmax_retrieval_pretrain_20260905/generated_configs/adamson/retrieval_composed_delta_entmax_retrieval_pretrain/fold_0.yaml`
- data.h5ad_path -> /scratch/saigum_code/data/datasets/adamson/adamson/perturb_processed_embeddings.h5ad
- model.ot_gene_pert_hig2vec_path -> /scratch/saigum_code/data/gembeddings/hig2vec_human_1000dim.pth
- data.split_json_path -> /scratch/saigum_code/data/splits/adamson/fold_0.json
- data.go_root_path -> null (not read on the OTGenePert path)
- training.output_dir -> smoke_out/entmax/train/fold_0
- budget: num_epochs 100->1, ot_gene_pert_pretrain_epochs 20->1, ot_gene_pert_retrieval_pretrain_epochs 100->1
- (DEG retry config only) model.ot_gene_pert_root ./ot-gene-pert -> smoke_out/entmax/otgp_root_saigum_source

## entmax package
Not needed. The repo vendors Entmax as `models.entmax_bisect` (bisection, `ot_gene_pert_entmax_bisection_iterations: 50`). No file imports the `entmax` PyPI package, and gts does not have it.

## Code identity (`code_identity.md`)
Every executed or imported file matches PROVENANCE.tsv and its still-existing original:
- `src/DistributedscNOT/{main, finnish_model, models, utils, datasets, od_rsr, ot-gene-pert/{data,model,utils}, benchmark_runs/{infer_entmax_deg_metrics, entmax_deg_metrics}}`. Source: `/scratch/saigum_2/DistributedscNOT`.
- `src/DistributedscNOT_saigum_source/{finnish_model, models, utils, datasets, od_rsr, ot-gene-pert/*, benchmark_runs/{infer_entmax_deg_metrics, entmax_deg_metrics}}`. Source: `/scratch/saigum/source/DistributedscNOT`.

## Imports resolved
- Training: everything under `src/DistributedscNOT`. `gears` came from site-packages, imported by main.py.
- DEG retry: everything under `src/DistributedscNOT_saigum_source`.

## Problems / missing
- **The Entmax training and DEG-inference code of 09-05 is not in saigum_code.**
  - `src/DistributedscNOT` (10-09) post-dates it, and its own infer script is broken against it, as described above.
  - The 10-06 saigum_source tree runs, but it is also not the 09-05 code.
  - The column's DEG cells therefore cannot be re-derived with a verified-identical evaluator.
- main.py writes `./numba_cache` and `./matplotlib` into the cwd (src/) unless the env vars are set. The ones I created were removed, and run.sh now sets them.

## Update 2026-10-21: the run-era DEG code is rebuilt and verified (`run_era/`)
- **The run-era code is now rebuilt.** The table's DEG cells came from the 2026-09-11 run of `infer_entmax_deg_metrics.py` **d934419d** with `finnish_model.py` **7d527ef8**. Both were rebuilt byte-exact from the Codex transcripts and are in `recovered_20261021/entmax_deg_20260911/`; the evidence is in its README.
- **Why the 10-09 evaluator fails.** The multi-gene (2-D) retrieval bank was added on 09-16, after the DEG run. The 10-09 `src/DistributedscNOT` evaluator breaks only because of that change.
- **The 09-05 training-time finnish_model is also identified.** It is f5844771, the same as `entmax_retrieval_container/finnish_model.py`.
- **`run_era/run.sh` reproduces the saigum_source result exactly.** It runs the rebuilt pair inside a shadow of `src/DistributedscNOT_saigum_source` on this smoke checkpoint. The output `metrics` and `per_condition` are **identical** to `metrics/deg_metrics_saigum_source_infer.json`.
- **Decision.** The column's DEG provenance is `recovered_20261021/entmax_deg_20260911/` (exact code). `src/DistributedscNOT_saigum_source` is a verified functional stand-in; it differs only by OD-RSR additions that are off by default. The broken `src/DistributedscNOT` evaluator stays as-is, documented, and is not used for this column.
