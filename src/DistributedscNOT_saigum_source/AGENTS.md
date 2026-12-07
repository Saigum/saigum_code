# AGENTS.md

## Scope

These instructions apply to the complete `entmax_retrieval_container/` tree.
This directory is a lightweight staging repository for Entmax retrieval model
training. Most code and data entries are relative symlinks into the parent
`DistributedscNOT` workspace.

## Symlink safety

- Before editing, use `readlink` or `readlink -f` to identify the real target.
- Edit source files in `/scratch/saigum/DistributedscNOT`, not replacement
  copies inside this directory.
- Do not replace symlinked datasets, embeddings, configs, or `ot-gene-pert`
  with copied files.
- Never modify `.h5ad`, HiG2Vec, GO, StringDB, split, or result artifacts in
  place.
- Preserve unrelated workspace changes. This repository may have concurrent
  experimental work and may not be a clean Git worktree.

## Environment

Use the requested environment for every Python command:

```bash
source ~/envs/gts/bin/activate
```

The corresponding interpreter is normally:

```text
/home2/saigum/envs/gts/bin/python
```

Run commands from `/scratch/saigum/DistributedscNOT` unless a launcher
explicitly sets `REPO_ROOT` to this staging directory. Generated configs contain
absolute paths under `/scratch/saigum/DistributedscNOT`, so containers must
bind-mount that path or provide equivalent paths.

## Current objective

The current research objective is to improve Entmax retrieval on DE metrics
with the smallest interpretable experiment set. Treat the rerun TxPert DE
metrics in `stor/final_resultset/txpert_metric_updates.csv` as valid.

Use the existing completed model as the no-cost control:

- **E0:** `retrieval_composed_delta_entmax_retrieval_pretrain`

The next two intended experimental variants are:

- **E1:** `retrieval_only_entmax_retrieval_pretrain_deweighted`
  - genuine retrieval-only prediction;
  - Entmax retrieval;
  - direct leave-one-bank-item-out retrieval pretraining;
  - all-gene anchor plus separately averaged DE loss;
  - no composed residual/refiner contribution.
- **E2:** `retrieval_composed_delta_entmax_retrieval_pretrain_deweighted`
  - same architecture and settings as E0;
  - same DE-aware objective as E1;
  - composed residual/refiner remains enabled.

Keep E1 and E2 identical in alpha, temperature, embeddings, splits, epochs,
optimizer settings, and DE loss definition. Their comparison must isolate the
presence of the composed residual pathway. Comparing E2 with E0 must isolate
the DE-aware objective.

Do not add alpha/temperature sweeps, learned alpha, additional epochs, new
embeddings, or a redesigned residual pathway to these two experiments. Those
changes would make the minimal comparison uninterpretable.

## DE-aware loss requirements

- Compute DE masks only from training perturbations.
- Never use observed validation or test responses to construct training masks,
  retrieval weights, or model inputs.
- Keep an all-gene anchor. Do not optimize only the DE subset.
- Average the all-gene and DE losses separately:

  ```text
  L = L_all_mean + lambda_de * L_de_mean
  ```

- Do not implement this as a naive `2x` or `4x` per-gene multiplier. With only
  about 20 DE genes among thousands, such a multiplier has negligible effect.
- Align the added final-training terms with the reported metrics: direct
  pseudobulk DE reconstruction loss and centered DE-delta Pearson loss.
- Retain existing full-gene, reconstruction, and distribution losses as
  guardrails.
- New configuration fields must default to disabled or zero so existing model
  aliases remain reproducible.

## Relevant implementation files

- `models.py`
  - `RetrievalComposedDeltaModel`
  - `RetrievalComposedDeltaEntmaxModel`
  - `RetrievalOnlyDeltaModel`
  - Entmax attention and retrieval diagnostics
- `finnish_model.py`
  - model construction
  - `_pretrain_retrieval_prior`
  - final OT-Gene-Pert training and validation losses
- `main.py`
  - Pydantic configuration fields
  - config propagation and metric serialization
- `benchmark_runs/run_fivefold_retrieval_prior_ablations.py`
  - model aliases and controlled overrides
- `benchmark_runs/orchestrate_soft_retrieval_five_datasets.py`
  - fold preparation and GPU orchestration
- `job_launch/run_entmax_retrieval_only_pretrain.sbatch`
  - current Slurm launcher and environment conventions
- `test_entmax_retrieval.py`
  - Entmax and retrieval regression tests

## Evaluation protocol

Primary model-selection metrics:

1. `test/pseudo_bulked_delta_pcc_de`
2. `test/de_mse`
3. `test/pseudo_bulked_pcc_de`
4. `test/singflip_percentage_de`

Guardrails:

1. global MSE and delta PCC;
2. global sign-flip percentage;
3. Wasserstein-2, EMD, and Sinkhorn distance.

Use validation metrics for architecture or coefficient selection. Do not tune
against held-out test metrics. Use paired fold comparisons when possible, and
distinguish five-fold-complete rows from incomplete result rows.

Exact-zero DE fields in the existing Dixit Entmax results are unreported
placeholders, not valid perfect or failed measurements. Do not use Dixit for DE
model selection until those metrics are recomputed.

## Minimal run schedule

1. Use E0's existing five-fold results; do not rerun it.
2. Screen E1 and E2 on fold 0 for Adamson, Norman, Replogle K562, and Replogle
   RPE1: eight new training runs.
3. Select using validation DE metrics while enforcing global-metric guardrails.
4. If one model clearly wins, run only its remaining folds.
5. If the result is split, run a second discriminator fold for Norman and K562
   before launching additional folds.

Do not submit Slurm jobs or launch full GPU training unless the user explicitly
requests execution.

## Required validation for code changes

After implementation, run at minimum:

```bash
source ~/envs/gts/bin/activate
python -m py_compile main.py models.py finnish_model.py \
  benchmark_runs/run_fivefold_retrieval_prior_ablations.py \
  benchmark_runs/orchestrate_soft_retrieval_five_datasets.py
pytest -q test_entmax_retrieval.py
```

Also run the orchestrator in `--prepare-only` or `--dry-run` mode for one
dataset/fold and verify that:

- E1 selects the retrieval-only model;
- E2 selects composed Entmax;
- both receive identical DE-loss settings;
- E0 remains unchanged;
- output paths do not overwrite existing completed results.

## Definition of done for E1/E2 implementation

- Both model aliases are registered and generate valid configs.
- Training-only DE masks are used without validation/test leakage.
- All-gene and DE losses are logged separately for pretraining and final
  training.
- Retrieval diagnostics and final common/DE metrics remain serialized.
- E1 has no active residual/refiner contribution.
- Existing Entmax tests pass and new tests cover DE-loss masking,
  normalization, empty masks, and backward compatibility.
- A separate Slurm run root is used for the new experiments.

