# PT-RAG smoke test: Adamson fold 0

Status: **PASS**

## What ran
- Commands: `run.sh`, the same as ../state/run.sh with `MODEL=ptrag`, so it adds `--genept-path /scratch/saigum_code/data/embeddings/genept_gene_embeddings.pickle`. The orchestrator ran `--models ptrag --mode all`: `python -m state.__main__ tx train` with the PT-RAG overrides (rag/differentiable_rag/retrieve_than_predict/gumbel_sparsity_loss=true, gumbel weight 0.1, topk_rag 32, use_genept), then `tx predict`, then `compute_ptrag_metrics.py`. Log: `run.log` (orchestrator stdout and the full task log).
- Wall time 10m10s: train 199 s, predict 69 s, metrics 336 s. The run shared GPU 2 with the GEARS smoke run for part of that time.
- Training: 100 steps, val/ckpt every 50 steps.
- Scored **14** test conditions (`n_test_conditions`=14, `deg_scored_conditions`=14, 31148 test cells, `n_de_missing_conditions`=0). This is the same as the original PT-RAG Adamson fold-0 metrics.json (`experiments/ptrag_adamson_20261014/runs/adamson/fold_0/ptrag/metrics/metrics.json`: 14 conditions, 31148 cells). `tx predict` keeps only the perturbations that are in GenePT, so 4 of the 18 split test conditions are dropped. The log says: 13 perturbations not in GenePT; 76 replaced with GenePT embeddings.
- Evaluator: `/scratch/saigum_code/src/PT-RAG_ICLR/scripts/compute_ptrag_metrics.py` (+ `src/scLAMBDA/scripts/evaluate_sclambda_fixed_split_test_lowmem.py`). The metric keys are exactly the original's key set.
- DE values differ from the global ones (mse 0.0239 vs de_mse 0.381; pcc 0.960 vs pcc_de 0.895). All values are finite. These are smoke values, not table values.

## Config vs the real fold-0 config
- Setup is shared with the State smoke run (`smoke_out/setup`). Only paths differ from `experiments/ptrag_adamson_20261014/setup`, and only fold 0 is present. Copies: `fold_0.toml`, `manifest.json`.
- `run_config.yaml` vs `experiments/ptrag_adamson_20261014/runs/adamson/fold_0/ptrag/config.yaml`. Changed keys:
  - `data.kwargs.toml_config_path`, `output_dir` and `training.genept_path` (paths only; the GenePT pickle is byte-identical to `/scratch/finish/1_ptrag_replogle_de/data/genept_gene_embeddings.pickle`, checked with cmp);
  - `training.max_steps` 6000→100;
  - `val_freq` 500→50;
  - `ckpt_every_n_steps` 500→50.

  Everything else is identical, including all PT-RAG keys.

## Which `state` package
The same as for State (see ../state/RESULT.md). The original task log `/scratch/saigum_2/runs/state_ptrag_adamson_20261014/results/logs/adamson/fold_0_ptrag.log` ran `python -m state.__main__` with PYTHONPATH=<repo>/src, so it used the repo copy, not site-packages arc_state. Imports in this run (`imports.tsv`):
- `state` -> /scratch/saigum_code/src/PT-RAG_ICLR/src/state/__init__.py and `__main__` -> .../src/state/__main__.py, for both train and predict;
- third-party libraries (torch, lightning, cell_load, cell_eval, scanpy, anndata) come from gts site-packages, as in the original;
- nothing was loaded from /scratch/saigum*, /scratch/finish.

## Code identity
The executed set is the same 80 files as the State run. All 80 sha256 values equal PROVENANCE and the still-existing originals under `/scratch/finish/1_ptrag_replogle_de/code/PT-RAG_ICLR/`. Full table: `code_identity.tsv`.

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
- None blocking. `data/embeddings/genept_gene_embeddings.pickle` is a symlink into `/scratch/saigum/inputs/` (data, not code).
- The PT-RAG Adamson column scores 14/18 test conditions per fold-0 because of GenePT coverage. This is the original behaviour, not a smoke artefact.
