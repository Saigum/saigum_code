# Entmax DEG inference code as it ran on 2026-09-11 (rebuilt 2026-10-21 from Codex transcripts)

These are the files that produced the table's Entmax + retrieval-pretraining DEG cells
(`experiments/entmax_retrieval_pretrain_20260905/entmax_deg_inference/*/fold_*/deg_metrics.json`). The `.py` files are
**byte-exact rebuilds with no header added**, so their sha256 can be compared directly.

| file | sha256 | state |
|---|---|---|
| `infer_entmax_deg_metrics.py` | d934419d… | gnode071 `/scratch/saigum/DistributedscNOT/benchmark_runs/infer_entmax_deg_metrics.py` after its last edit before the run (2026-09-11T11:54:47Z) |
| `finnish_model.py` | 7d527ef8… | gnode071 `/scratch/saigum/DistributedscNOT/finnish_model.py` at 2026-09-11T11:36:03Z (state during the DEG run) |
| `finnish_model__train_20260905.py` | f5844771… | state at 2026-09-05T14:40Z; unchanged through the 09-05 14:55Z training launch. **Equals** `entmax_retrieval_container/finnish_model.py` (saigum_2, saigum/source, filtered_files.zip) |
| `finnish_model__pre_multigene_20260916T0708Z.py` | 0a7a6a78… | last state before the multi-gene (2-D) retrieval bank was added on 09-16 |
| `run_vs_saigum_source_finnish.diff` | | diff 7d527ef8 → 8838992c (src/DistributedscNOT_saigum_source): 252 lines added, 0 removed, all OD-RSR (off by default) |
| `tools/collect.py`, `tools/rebuild.py` | | extract `apply_patch` events from `~/.codex/sessions/**/*.jsonl` and replay them forward or backward |

`entmax_deg_metrics.py` at run time was fac9bdb1, identical to every copy already in `src/`.

## Evidence
- **Run date.** Main session: `~/.codex/sessions/2026/09/09/rollout-2026-09-09T16-09-09-01a085c0-*.jsonl`, cwd `/scratch/saigum/DistributedscNOT` on gnode071.
  - The infer script was created 09-11 08:02:24Z (line 603). It was edited 10 times; the last edit was at 11:54:47Z (line 1140), and the 11:53Z edit introduced `inference_schema_version` 2.
  - The first run failed at about 10:24Z.
  - The successful run started at about 12:04Z (`manifest.json` mtime 17:34 IST). It wrote the Adamson folds between 17:36 and 17:37 IST. `summary.json` `generated_at_utc` is 2026-09-11T13:49:10Z.
  - On 09-12 (line 1248) the session printed `stat` for both files: infer mtime 17:24:47 IST and finnish_model mtime 17:06:03 IST. These equal the rebuilt states.
- **The table came from that run.** The Adamson fold 0–4 values printed in the 09-12 transcript equal the table's `deg_metrics.json`, and no later session re-ran into that output root.
- **The multi-gene bank came later.** It was added on 2026-09-16 07:08–07:46Z (`rollout-2026-09-16T12-33-35`). That is why the 10-09 `src/DistributedscNOT` infer script (753aa0f1) fails against its own finnish_model (36446d4e).
- **The rebuilds were checked against known hashes at both ends.**
  - Infer script: d934419d plus the 09-13 07:22Z OD-RSR edit gives **4a7e90b8**, the saigum_source copy. Adding the 09-14 17:49Z edit gives **753aa0f1**, the src/DistributedscNOT copy.
  - finnish_model: I started from **000381b2** in `/scratch/saigum_2/DistributedscNOT/filtered_files.zip` (09-16 state) and reversed 79 edits with zero fuzz to reach 7d527ef8. Reversing further to 09-05 gives **f5844771**, which equals the archived container copy. Re-applying the edits forward gives 000381b2 again.
- **Functional check (2026-10-21, `smoke_tests/entmax/run_era/`).**
  - Setup: the rebuilt pair was dropped into a shadow of `src/DistributedscNOT_saigum_source` (all other files from that tree), and run on the Entmax smoke checkpoint with the same args as the original sbatch.
  - Result: `metrics` and `per_condition` are **identical** to the saigum_source run (`smoke_tests/entmax/metrics/deg_metrics_saigum_source_infer.json`).
  - So `src/DistributedscNOT_saigum_source` is a valid stand-in for the column's DEG step.

## Limits
- `models.py`, `utils.py` and `datasets.py` were not rebuilt for 09-11. The check used the 10-06 saigum_source copies.
- Edits made outside Codex `apply_patch` (manual edits, `sed -i`) would be invisible to this method. The exact hash matches at both ends of each chain make that unlikely for these two files.
- No Slurm job id or stdout survives for the 09-11 run; the user launched it outside Codex.
