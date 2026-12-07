# AGENTS.md — C0-TA (C0 + target-aligned bank + retrieved self-knockdown)

## Scope

This file covers the run root `benchmark_runs/c0_target_aligned_20260928/`
and the C0-TA experiment it holds. C0-TA was trained and scored between
2026-09-28 and 2026-10-02. The work tested whether the self-knockdown
correction behind TAR's gains also helps the trained C0 model.

The C0 control is the alias
`retrieval_composed_delta_entmax_retrieval_pretrain_deweighted_v2` from
`benchmark_runs/signed_retrieval_v2/`. Its five-fold results already exist;
do not rerun it.

## What C0-TA changes

C0-TA is the C0 config with two flags enabled. Both default to off, so
existing aliases still reproduce.

- `ot_gene_pert_target_aligned_bank: true`. Before retrieval, each bank row's
  entry at its own target gene is replaced by the mean of the other bank rows
  at that gene. The code is `target_align_bank_deltas` in `finnish_model.py`.
- `ot_gene_pert_target_self_knockdown: true`. If the query's target gene is a
  measured feature, its prediction there is set to
  `(retrieval weights @ ρ_bank) · ctrl[target]`, where
  `ρ_b = self_effect_b / ctrl_b` at bank item b's target. The code is
  `enable_target_self_knockdown` / `_retrieve_delta_prior` in `models.py`.
  Tests are in `test_target_self_knockdown.py`.

Everything else matches C0: architecture, alpha, temperature, embeddings,
splits, epochs, optimizer and DE loss. Each config differs from its C0 config
only in these two flags, `output_dir` and `wandb_run_name`.

## Layout

- `configs/<dataset>__c0_target_aligned__fold_{0..4}.yaml`: 15 configs for
  `adamson`, `replogle_k562_essential` and `replogle_rpe1_essential`.
- `runs/<dataset>/c0_target_aligned/fold_k/`: training outputs. All 15
  contain `ot_gene_pert_metrics.json`.
- `run_queue.sh <queue> <wait_pid|0> ds:fold ...`: serial trainer that skips
  folds whose metrics already exist. It hard-codes `CUDA_VISIBLE_DEVICES=1`;
  remove that inside a 1-GPU Slurm allocation.
- `run_fold0.sh` and `run_serial_tail.sh`: earlier launchers.
- `logs/_progress.log`: `START`/`DONE ... rc=` lines for each run.

Related artifacts outside this directory:

- TxPert-convention re-scorer:
  `benchmark_runs/fast_retrieval_lab_20260928/rescore_c0_txpert_convention.py`.
  - Usage: `--dataset --alias [--config_pattern '<path with {ds} and {fold}>']`.
  - Outputs go to
    `fast_retrieval_lab_20260928/c0_rescore/<alias>/<ds>/fold_k/txpert_convention_{metrics,percond}.json`.
  - The alias is `c0_target_aligned` for C0-TA and the C0 alias above for C0.
- Paired four-way comparison:
  `fast_retrieval_lab_20260928/compare_c0_c0ta_tar_txpert.py <datasets...>`.
- Slurm finisher and summarizer: `~/c0ta_finish/`.
  - Contents: `c0ta_finish.sbatch`, `summarize_c0ta.py` and
    `compare_competitors.py`.
  - Job 210 ran it to completion on gnode071.
- Final tables: `~/c0ta_results/`.
  - Contents: `SUMMARY.md`, three CSVs, `paired_C0_C0TA_TAR_TxPert.txt` and
    `per_fold/`.

## Two scoring scopes — always state which one

1. **Native, from main.py.** Scoring keeps only held-out conditions whose
   target gene is a measured feature. Training and the bank still use every
   embeddable perturbation. Adamson scores 15 conditions per fold on average,
   K562 80 and RPE1 126.
2. **TxPert convention, from the re-scorer.** This scope matches how TxPert
   was evaluated:
   - every embeddable held-out condition, whether or not its target is
     measured;
   - the raw h5ad;
   - all control cells;
   - the evaluator's top-20 DE genes.

   It scores about 15/17 conditions on Adamson, 213/218 on K562 and 301/309
   on RPE1. Use this scope for comparisons with TxPert, scLAMBDA or TAR.

Do not put native-scope C0-TA numbers next to TxPert numbers as a comparison.

## Results (TxPert convention, five-fold mean)

| Dataset | Model | DE-Δ-PCC | DE-MSE | MSE | Δ-PCC | W2 | Sinkhorn |
|---|---|---:|---:|---:|---:|---:|---:|
| Adamson | C0-TA | 0.823 | 0.131 | 0.0053 | 0.704 | 22.36 | 9723 |
| Adamson | C0 | 0.826 | 0.124 | 0.0043 | 0.765 | 22.27 | 9683 |
| K562 | C0-TA | 0.741 | 0.076 | 0.0051 | 0.562 | 28.97 | 9667 |
| K562 | C0 | 0.676 | 0.093 | 0.0051 | 0.562 | 28.98 | 9662 |
| RPE1 | C0-TA | 0.744 | 0.082 | 0.0097 | 0.656 | 28.09 | 9457 |
| RPE1 | C0 | 0.680 | 0.094 | 0.0099 | 0.646 | 28.11 | 9463 |

The table below compares DE-Δ-PCC on the per-fold intersection of
conditions. "Measured" and "unmeasured" refer to whether the target gene is a
measured feature. Adamson targets are all measured.

| Dataset | Subset | C0 | C0-TA | TAR | TxPert |
|---|---|---:|---:|---:|---:|
| Adamson (5 folds) | all | 0.817 | 0.811 | 0.917 | 0.737 |
| K562 (folds 0–2) | all | 0.688 | 0.748 | 0.767 | 0.655 |
| K562 | measured | 0.618 | 0.804 | 0.818 | 0.582 |
| K562 | unmeasured | 0.731 | 0.714 | 0.735 | 0.699 |
| RPE1 (5 folds) | all | 0.679 | 0.743 | 0.755 | 0.681 |
| RPE1 | measured | 0.646 | 0.774 | 0.791 | 0.649 |
| RPE1 | unmeasured | 0.702 | 0.720 | 0.728 | 0.704 |

## Gains

- On K562 and RPE1, C0-TA beats C0 and TxPert on DE-Δ-PCC and DE-MSE when
  scored on all perturbations. MSE, Δ-PCC, W2 and Sinkhorn are unchanged or
  slightly better.
- On measured targets, the gain over C0 is +0.13 (RPE1) and +0.19 (K562).
  This confirms that the knockdown term is the mechanism. In test fold 0,
  the target is in the top-20 DE genes for 75/75 measured K562 conditions and
  120/125 RPE1 conditions. Its true change is −83% to −100% of control, while
  the average bank delta at that gene is about 0.

## Losses and caveats

- **Adamson.** C0-TA gives no DE gain and is worse than C0 on Δ-PCC (0.704 vs
  0.765) and MSE. It is unstable across folds: fold-2 DE-Δ-PCC is 0.617
  against C0's 0.927.
- **Unmeasured targets.** C0-TA is roughly tied with C0 there (K562 −0.017,
  RPE1 +0.018). It does not help with perturbations whose target is not
  assayed.
- **TAR.** The fast-harness TAR still beats C0-TA everywhere, by 0.01–0.02 on
  Replogle and 0.10 on Adamson.
  - TAR K562 predictions exist only for folds 0–2.
  - The K562 fold-0 TAR npz lacks PCC-DE, DE sign-flip and MSE (shown as NaN).
  - TAR has no W2 or Sinkhorn.
- **Target-gene inflation.** Part of the DE gain comes from correctly
  predicting the target gene itself. A DE metric that excludes the target
  gene has not been computed yet.
- **Test metrics.** All numbers above are test metrics and were not used for
  selection. The two flags were fixed in advance, not tuned.

## Operational notes

- **Environment.** Run `source ~/envs/gts/bin/activate`. Run from
  `/scratch/saigum/DistributedscNOT`.
- **Memory.**
  - A K562/RPE1 main.py run peaks at about 19 GB; a re-score at about 17 GB.
  - Processes started from inside an interactive Slurm job share its cgroup
    memory cap. More than two heavy processes cause silent OOM kills with no
    traceback; check `memory.events`.
  - Run one heavy process at a time, or submit a separate job.
- **GPU.** gnode071 has 2080 Ti GPUs (sm_75). Inside a 1-GPU allocation, do
  not force `CUDA_VISIBLE_DEVICES=1`.
- **Shell.** Capture `rc=$?` immediately after the python command. Kill
  processes by PID, not `pkill -f`, which can match its own shell.
- **Write safety.**
  - Do not overwrite `runs/`, `c0_rescore/` or `~/c0ta_results/`.
  - Put new variants under a new dated run root.
  - Never modify h5ad, embedding, split or result artifacts in place.
- **Approval.** Do not submit Slurm jobs or launch GPU training without
  explicit user approval.

## Open follow-ups (not started)

1. Compute DE metrics that exclude the target gene, for C0, C0-TA, TAR and
   TxPert, from the per-condition predictions.
2. Run TAR on K562 folds 3–4, which requires building their pipeline caches,
   and compute its W2 and Sinkhorn.
3. Update `~/c0ta_finish/competitor_comparison_interim.md` with the final
   TxPert-convention C0-TA rows.
4. Optionally, test a retrieval-only C0-TA variant.
