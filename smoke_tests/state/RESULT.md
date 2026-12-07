# STATE smoke test: Adamson fold 0

Status: **PASS**

## What ran
- Commands: `run.sh` (setup_canonical_benchmark.py, then orchestrate_canonical_benchmark.py `--models state --mode all`, which runs `python -m state.__main__ tx train`, then `tx predict --checkpoint last.ckpt --predict-only`, then `scripts/compute_ptrag_metrics.py`). Log: `run.log` (orchestrator stdout followed by the full task log).
- Wall time 7m17s in total: train 93 s, predict 22 s, metrics 319 s (exact all-cell W2/EMD).
- Training: 100 steps (`Trainer.fit stopped: max_steps=100 reached`). Checkpoints at steps 50 and 100, plus last and final. GPU 2.
- Scored 18 test conditions, all 18 of the fold-0 test split (`test/n_test_conditions`=18, `deg_scored_conditions`=18, `n_de_missing_conditions`=0, 32793 test cells). These are the same counts as the original State Adamson fold-0 metrics.json (`experiments/state_adamson_ckpteval_20261016/runs/adamson/fold_0/state/metrics/metrics.json`).
- Evaluator: `/scratch/saigum_code/src/PT-RAG_ICLR/scripts/compute_ptrag_metrics.py`. It imports `approximate_distribution_metrics` from `/scratch/saigum_code/src/scLAMBDA/scripts/evaluate_sclambda_fixed_split_test_lowmem.py`, which it finds as a sibling of the repo; the original launcher set SCLAMBDA_SCRIPTS to the same file.
- Metric keys produced (`metrics.json`): every key in the original file. They are test/mse, de_mse, pseudo_bulked_pcc(_de), pseudo_bulked_delta_pcc(_de), signflip_percentage, singflip_percentage_de, wass2_dist, emd_dist, sinkhorn, sliced_wasserstein, mmd, and deg_overlap/accuracy/precision/recall/f1/jaccard, plus the n_* counts and the protocol fields (de_gene_source = rank_genes_groups_cov_all top 20; mean-based DEG vs real control; distribution_sample_size = 0).
- The DE values differ from the global ones (mse 0.026 vs de_mse 0.465; pcc 0.955 vs pcc_de 0.863). All values are finite. These are smoke values, not table values.

## Config vs the real fold-0 config
- Generated setup vs `experiments/ptrag_adamson_20261014/setup` (this is the same as `experiments/state_adamson_ckpteval_20261016/setup` apart from the run-root path). In `fold_0.toml` only the `# Source split` comment and `[datasets].canonical` (h5ad path) differ. The val/test lists are identical. In `manifest.json` only `canonical_splits`, `source_h5ad`, `canonical_split` and `toml_config` differ, and only fold 0 is present (`--folds 0`). Copies: `fold_0.toml`, `manifest.json`.
- Run config `run_config.yaml` vs the original `experiments/state_adamson_ckpteval_20261016/runs/adamson/fold_0/state/config.yaml`. Changed keys:
  - `data.kwargs.toml_config_path` and `output_dir` (paths);
  - `training.max_steps` 6000→100;
  - `training.val_freq` 500→50;
  - `training.ckpt_every_n_steps` 500→50.

  Nothing else differs.
- Orchestrator flags are the same as `experiments/state_ptrag_gnode074_launcher/run_state_ptrag_gnode074.sbatch` (`--in-memory-x`, batch 4, workers 0, `--resume`, `--mode all`) except `--max-steps/--val-freq/--ckpt-every-n-steps` and `--gpu-ids 2`.

## Which `state` package (site-packages vs repo)
- The orchestrator sets `PYTHONPATH=<repo-root>/src:...`, uses cwd=<repo-root> and runs `python -m state.__main__`. The original task log `/scratch/saigum_2/runs/state_ptrag_adamson_20261014/results/logs/adamson/fold_0_ptrag.log` shows the same command, with repo-root `/scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR`. So the original runs used the **repo's** `src/state`, not site-packages `state` (arc_state 0.10.2, `/home2/saigum/envs/gts/lib/python3.10/site-packages/state`). The smoke run resolves the same way. No editable/.pth hook in gts shadows PYTHONPATH.
- Imports resolved (from `imports.tsv`, logged at exit by `importlog/sitecustomize.py`, a smoke-only helper put on PYTHONPATH):
  - `state` -> /scratch/saigum_code/src/PT-RAG_ICLR/src/state/__init__.py (train and predict)
  - `__main__` -> /scratch/saigum_code/src/PT-RAG_ICLR/src/state/__main__.py
  - `evaluate_sclambda_fixed_split_test_lowmem` -> /scratch/saigum_code/src/scLAMBDA/scripts/...
  - torch, lightning, anndata, scanpy, cell_eval and **cell_load** (the STATE data module, 0.10.4) come from gts site-packages. The original used the same env, so this matches.
  - No module was loaded from /scratch/saigum, /scratch/saigum_2 or /scratch/finish.

## Code identity
80 files: every repo .py actually imported, plus all hydra yaml under `src/PT-RAG_ICLR/src/state/configs`. All 80 match PROVENANCE sha256, and each original src (`/scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/...`) still exists and has the same hash. Full table: `code_identity.tsv` (made by `hashcheck.py`).

<details><summary>table</summary>

| file executed | sha256 = PROVENANCE | original src (exists) | sha256 = original now |
|---|---|---|---|
| src/PT-RAG_ICLR/scripts/compute_ptrag_metrics.py | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/scripts/compute_ptrag_metrics.py (yes) | yes |
| src/PT-RAG_ICLR/scripts/orchestrate_canonical_benchmark.py | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/scripts/orchestrate_canonical_benchmark.py (yes) | yes |
| src/PT-RAG_ICLR/scripts/setup_canonical_benchmark.py | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/scripts/setup_canonical_benchmark.py (yes) | yes |
| src/PT-RAG_ICLR/src/state/__init__.py | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/__init__.py (yes) | yes |
| src/PT-RAG_ICLR/src/state/__main__.py | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/__main__.py (yes) | yes |
| src/PT-RAG_ICLR/src/state/_cli/__init__.py | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/_cli/__init__.py (yes) | yes |
| src/PT-RAG_ICLR/src/state/_cli/_emb/__init__.py | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/_cli/_emb/__init__.py (yes) | yes |
| src/PT-RAG_ICLR/src/state/_cli/_emb/_eval.py | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/_cli/_emb/_eval.py (yes) | yes |
| src/PT-RAG_ICLR/src/state/_cli/_emb/_fit.py | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/_cli/_emb/_fit.py (yes) | yes |
| src/PT-RAG_ICLR/src/state/_cli/_emb/_preprocess.py | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/_cli/_emb/_preprocess.py (yes) | yes |
| src/PT-RAG_ICLR/src/state/_cli/_emb/_query.py | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/_cli/_emb/_query.py (yes) | yes |
| src/PT-RAG_ICLR/src/state/_cli/_emb/_transform.py | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/_cli/_emb/_transform.py (yes) | yes |
| src/PT-RAG_ICLR/src/state/_cli/_tx/__init__.py | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/_cli/_tx/__init__.py (yes) | yes |
| src/PT-RAG_ICLR/src/state/_cli/_tx/_infer.py | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/_cli/_tx/_infer.py (yes) | yes |
| src/PT-RAG_ICLR/src/state/_cli/_tx/_predict.py | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/_cli/_tx/_predict.py (yes) | yes |
| src/PT-RAG_ICLR/src/state/_cli/_tx/_preprocess_infer.py | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/_cli/_tx/_preprocess_infer.py (yes) | yes |
| src/PT-RAG_ICLR/src/state/_cli/_tx/_preprocess_train.py | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/_cli/_tx/_preprocess_train.py (yes) | yes |
| src/PT-RAG_ICLR/src/state/_cli/_tx/_train.py | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/_cli/_tx/_train.py (yes) | yes |
| src/PT-RAG_ICLR/src/state/configs/config.yaml | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/configs/config.yaml (yes) | yes |
| src/PT-RAG_ICLR/src/state/configs/data/default.yaml | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/configs/data/default.yaml (yes) | yes |
| src/PT-RAG_ICLR/src/state/configs/data/perturbation.yaml | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/configs/data/perturbation.yaml (yes) | yes |
| src/PT-RAG_ICLR/src/state/configs/model/celltypemean.yaml | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/configs/model/celltypemean.yaml (yes) | yes |
| src/PT-RAG_ICLR/src/state/configs/model/context_mean.yaml | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/configs/model/context_mean.yaml (yes) | yes |
| src/PT-RAG_ICLR/src/state/configs/model/cpa.yaml | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/configs/model/cpa.yaml (yes) | yes |
| src/PT-RAG_ICLR/src/state/configs/model/decoder_only.yaml | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/configs/model/decoder_only.yaml (yes) | yes |
| src/PT-RAG_ICLR/src/state/configs/model/embedsum.yaml | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/configs/model/embedsum.yaml (yes) | yes |
| src/PT-RAG_ICLR/src/state/configs/model/globalsimplesum.yaml | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/configs/model/globalsimplesum.yaml (yes) | yes |
| src/PT-RAG_ICLR/src/state/configs/model/old_neuralot.yaml | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/configs/model/old_neuralot.yaml (yes) | yes |
| src/PT-RAG_ICLR/src/state/configs/model/pertsets.yaml | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/configs/model/pertsets.yaml (yes) | yes |
| src/PT-RAG_ICLR/src/state/configs/model/perturb_mean.yaml | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/configs/model/perturb_mean.yaml (yes) | yes |
| src/PT-RAG_ICLR/src/state/configs/model/scgpt-chemical.yaml | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/configs/model/scgpt-chemical.yaml (yes) | yes |
| src/PT-RAG_ICLR/src/state/configs/model/scgpt-genetic.yaml | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/configs/model/scgpt-genetic.yaml (yes) | yes |
| src/PT-RAG_ICLR/src/state/configs/model/scvi.yaml | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/configs/model/scvi.yaml (yes) | yes |
| src/PT-RAG_ICLR/src/state/configs/model/state.yaml | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/configs/model/state.yaml (yes) | yes |
| src/PT-RAG_ICLR/src/state/configs/model/state_lg.yaml | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/configs/model/state_lg.yaml (yes) | yes |
| src/PT-RAG_ICLR/src/state/configs/model/state_sm.yaml | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/configs/model/state_sm.yaml (yes) | yes |
| src/PT-RAG_ICLR/src/state/configs/model/tahoe_best.yaml | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/configs/model/tahoe_best.yaml (yes) | yes |
| src/PT-RAG_ICLR/src/state/configs/model/tahoe_llama_212693232.yaml | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/configs/model/tahoe_llama_212693232.yaml (yes) | yes |
| src/PT-RAG_ICLR/src/state/configs/model/tahoe_llama_62089464.yaml | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/configs/model/tahoe_llama_62089464.yaml (yes) | yes |
| src/PT-RAG_ICLR/src/state/configs/state-defaults.yaml | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/configs/state-defaults.yaml (yes) | yes |
| src/PT-RAG_ICLR/src/state/configs/training/cpa.yaml | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/configs/training/cpa.yaml (yes) | yes |
| src/PT-RAG_ICLR/src/state/configs/training/default.yaml | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/configs/training/default.yaml (yes) | yes |
| src/PT-RAG_ICLR/src/state/configs/training/scgpt.yaml | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/configs/training/scgpt.yaml (yes) | yes |
| src/PT-RAG_ICLR/src/state/configs/training/scvi.yaml | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/configs/training/scvi.yaml (yes) | yes |
| src/PT-RAG_ICLR/src/state/emb/__init__.py | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/emb/__init__.py (yes) | yes |
| src/PT-RAG_ICLR/src/state/emb/data/__init__.py | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/emb/data/__init__.py (yes) | yes |
| src/PT-RAG_ICLR/src/state/emb/data/loader.py | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/emb/data/loader.py (yes) | yes |
| src/PT-RAG_ICLR/src/state/emb/finetune_decoder.py | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/emb/finetune_decoder.py (yes) | yes |
| src/PT-RAG_ICLR/src/state/emb/inference.py | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/emb/inference.py (yes) | yes |
| src/PT-RAG_ICLR/src/state/emb/nn/__init__.py | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/emb/nn/__init__.py (yes) | yes |
| src/PT-RAG_ICLR/src/state/emb/nn/flash_transformer.py | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/emb/nn/flash_transformer.py (yes) | yes |
| src/PT-RAG_ICLR/src/state/emb/nn/loss.py | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/emb/nn/loss.py (yes) | yes |
| src/PT-RAG_ICLR/src/state/emb/nn/model.py | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/emb/nn/model.py (yes) | yes |
| src/PT-RAG_ICLR/src/state/emb/train/__init__.py | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/emb/train/__init__.py (yes) | yes |
| src/PT-RAG_ICLR/src/state/emb/train/callbacks.py | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/emb/train/callbacks.py (yes) | yes |
| src/PT-RAG_ICLR/src/state/emb/train/trainer.py | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/emb/train/trainer.py (yes) | yes |
| src/PT-RAG_ICLR/src/state/emb/utils.py | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/emb/utils.py (yes) | yes |
| src/PT-RAG_ICLR/src/state/tx/__init__.py | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/tx/__init__.py (yes) | yes |
| src/PT-RAG_ICLR/src/state/tx/callbacks/__init__.py | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/tx/callbacks/__init__.py (yes) | yes |
| src/PT-RAG_ICLR/src/state/tx/callbacks/batch_speed_monitor.py | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/tx/callbacks/batch_speed_monitor.py (yes) | yes |
| src/PT-RAG_ICLR/src/state/tx/callbacks/cumulative_flops.py | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/tx/callbacks/cumulative_flops.py (yes) | yes |
| src/PT-RAG_ICLR/src/state/tx/callbacks/gradient_checker.py | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/tx/callbacks/gradient_checker.py (yes) | yes |
| src/PT-RAG_ICLR/src/state/tx/callbacks/model_flops_utilization.py | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/tx/callbacks/model_flops_utilization.py (yes) | yes |
| src/PT-RAG_ICLR/src/state/tx/callbacks/wandb_loss.py | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/tx/callbacks/wandb_loss.py (yes) | yes |
| src/PT-RAG_ICLR/src/state/tx/data/in_memory_x.py | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/tx/data/in_memory_x.py (yes) | yes |
| src/PT-RAG_ICLR/src/state/tx/faiss_compat.py | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/tx/faiss_compat.py (yes) | yes |
| src/PT-RAG_ICLR/src/state/tx/models/__init__.py | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/tx/models/__init__.py (yes) | yes |
| src/PT-RAG_ICLR/src/state/tx/models/base.py | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/tx/models/base.py (yes) | yes |
| src/PT-RAG_ICLR/src/state/tx/models/context_mean.py | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/tx/models/context_mean.py (yes) | yes |
| src/PT-RAG_ICLR/src/state/tx/models/decoder_only.py | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/tx/models/decoder_only.py (yes) | yes |
| src/PT-RAG_ICLR/src/state/tx/models/decoders.py | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/tx/models/decoders.py (yes) | yes |
| src/PT-RAG_ICLR/src/state/tx/models/decoders_nb.py | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/tx/models/decoders_nb.py (yes) | yes |
| src/PT-RAG_ICLR/src/state/tx/models/embed_sum.py | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/tx/models/embed_sum.py (yes) | yes |
| src/PT-RAG_ICLR/src/state/tx/models/old_neural_ot.py | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/tx/models/old_neural_ot.py (yes) | yes |
| src/PT-RAG_ICLR/src/state/tx/models/perturb_mean.py | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/tx/models/perturb_mean.py (yes) | yes |
| src/PT-RAG_ICLR/src/state/tx/models/pseudobulk.py | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/tx/models/pseudobulk.py (yes) | yes |
| src/PT-RAG_ICLR/src/state/tx/models/state_transition.py | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/tx/models/state_transition.py (yes) | yes |
| src/PT-RAG_ICLR/src/state/tx/models/utils.py | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/tx/models/utils.py (yes) | yes |
| src/PT-RAG_ICLR/src/state/tx/utils/__init__.py | yes | /scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/src/state/tx/utils/__init__.py (yes) | yes |
| src/scLAMBDA/scripts/evaluate_sclambda_fixed_split_test_lowmem.py | yes | /scratch/saigum/source/scLAMBDA/scripts/evaluate_sclambda_fixed_split_test_lowmem.py (yes) | yes |
</details>

## Problems / caveats
- The table's **State Adamson** column was not trained by this code. It is a re-evaluation of the 09-05 step-6000 checkpoints (README). The training code and config for those checkpoints are not in /scratch/saigum_code (README says probably gnode075). This smoke test therefore validates the setup → train → predict → metrics pipeline that the table used for State K562/RPE1 and for the predict/metrics stages of the Adamson re-eval. It does not validate the 09-05 training itself.
- Nothing is missing for this method. Harmless warnings: cell_load "is_log1p ... no uns/log1p" and "No cell barcode information".
