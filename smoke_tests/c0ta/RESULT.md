# C0-TA — Adamson fold-0 smoke test

Status: **PASS** (train -> TxPert-convention rescore -> mean-based DEG, all end to end)

## Commands / wall time (2026-10-19, gnode074, GPU 0 of the then-active interactive allocation) — see `run.sh`
1. Train: `cd src/DistributedscNOT && python -u main.py --config_path smoke_tests/c0ta/adamson__c0_target_aligned__fold_0.yaml`. This is the same invocation as `experiments/c0ta_20260928/run_queue.sh`. Wall 14:31; most of it is main.py's CPU test evaluation (p-values, exact W2/EMD).
2. Rescore: `rescore_c0_txpert_convention.py --dataset adamson --folds 0 --alias c0_target_aligned --config_pattern ...`. This is the DSCNOT_REPO-patched copy, `src/DistributedscNOT_finish4_infer/benchmark_runs/fast_retrieval_lab_20260928/`. Wall 6:25.
3. DEG: `ckpt_infer.py --model c0ta --scope txpert`, as in queues.sh `c0tx`, followed by `deg_mean.py`. Wall 4:52.

What ran:
- Training: 1 pretrain epoch, 1 retrieval-pretrain epoch, 1 training epoch.
- Rescore: 14 conditions scored, 18 held out. These are the same counts as `experiments/c0ta_20260928/c0_rescore/adamson/fold_0/txpert_convention_metrics.json`, and the key set is the same.
- DEG: 14 conditions.

Outputs (`metrics/`):
- `txpert_convention_metrics.json`: test/mse, de_mse, pseudo_bulked_pcc(_de), pseudo_bulked_delta_pcc(_de), signflip_percentage, singflip_percentage_de, wass2_dist, emd_dist, sinkhorn, sliced_wasserstein, mmd, n_heldout/n_scored.
- `deg_mean_based.json`: deg_overlap, accuracy, precision, recall, f1, jaccard, true/predicted count, plus per-condition values.
- `train_native_ot_gene_pert_metrics.json`.

Sanity checks:
- The rescore's native-repro check matches the training-time metrics: mse 0.0067/0.0067, de_mse 0.1687/0.1695, dPCC 0.6482/0.6477.
- ckpt_infer's repro_check reproduces the rescore's TxPert-convention values exactly.

## Changed config keys vs `experiments/c0ta_20260928/configs/adamson__c0_target_aligned__fold_0.yaml`
- data.h5ad_path -> /scratch/saigum_code/data/datasets/adamson/adamson/perturb_processed_embeddings.h5ad
- model.ot_gene_pert_hig2vec_path -> /scratch/saigum_code/data/gembeddings/hig2vec_human_1000dim.pth
- data.split_json_path -> /scratch/saigum_code/data/splits/adamson/fold_0.json
- data.go_root_path -> null. The OTGenePert path never reads it, and GO for the model comes from ot-gene-pert/dataset/go_adamson.csv.
- training.output_dir -> smoke_out/c0ta/train/fold_0
- budget: training.num_epochs 50->1, ot_gene_pert_pretrain_epochs 20->1, ot_gene_pert_retrieval_pretrain_epochs 50->1

## Path handling
`rescore_c0_txpert_convention.py` and `ckpt_infer.py` use `REPO = $DSCNOT_REPO`. They chdir there, import main from it, read `REPO/datasets` and `REPO/benchmark_runs/retrieval_otgenepert_task_benchmark/splits`, and write to `REPO/benchmark_runs/fast_retrieval_lab_20260928/c0_rescore`. Pointing DSCNOT_REPO straight at finish4_infer would therefore write inside saigum_code. Instead, DSCNOT_REPO was a shadow dir in smoke_out containing symlinks into `src/DistributedscNOT_finish4_infer` and a writable lab dir. The configs were passed with `--config_pattern`, and the smoke checkpoint was found through the config's output_dir.

HOME was set to a shadow home, so `deg_mean.py` loaded `src/scLAMBDA_ada_ws/scripts/evaluate_prediction_artifact_lowmem.py`. That file is sha-identical to `~/ada_ws/...`.

## Code identity (`code_identity.md`)
Every executed or imported file matches PROVENANCE.tsv and its still-existing original:
- Training, from `src/DistributedscNOT` (src `/scratch/saigum_2/DistributedscNOT`): main, finnish_model, models, utils, datasets, od_rsr, benchmark_runs/entmax_deg_metrics, ot-gene-pert/{data,model,utils}.
- Rescore and DEG, from `src/DistributedscNOT_finish4_infer`: main, finnish_model, models, utils, datasets, od_rsr, rescore_c0_txpert_convention, ckpt_infer, deg_mean, evaluate_saved_txpert_checkpoints, benchmark_runs/gears/*.

Exception: `finish4_infer/ot-gene-pert/*.py` are NOT IN PROVENANCE. They are identical to the listed `finish4_train` copies.

## Imports resolved
- Training: everything under `src/DistributedscNOT`. `gears` resolved to **site-packages** gears.
- Rescore and ckpt_infer: everything under `src/DistributedscNOT_finish4_infer`. Because those scripts put `REPO/benchmark_runs` on sys.path, `gears` resolved to `src/DistributedscNOT_finish4_infer/benchmark_runs/gears/` (the patched copy), not site-packages. The original gnode071 run would have behaved the same way. PROVENANCE calls that copy "unused", but it **is imported**; main.py imports gears.

## Problems / caveats
- Training used `src/DistributedscNOT` (the 10-09 snapshot), as instructed. C0-TA was actually trained 09-28 to 10-05 with gnode071 `/scratch/saigum/DistributedscNOT`, and no copy from exactly that date exists. The top-level `*.py` in src/DistributedscNOT and finish4_infer are byte-identical; only `ot-gene-pert/data.py` differs (09c99152 vs a723aee6).
- `experiments/tar_fast_retrieval_lab_20260928/rescore_c0_txpert_convention.py` is the unpatched original, with REPO hard-coded. It is byte-identical to finish4_infer's `.orig_gnode071`, so the patched finish4_infer copy was used here. The only difference is the DSCNOT_REPO line.
- main.py defaults `NUMBA_CACHE_DIR=./numba_cache` and `MPLCONFIGDIR=./matplotlib`, which means inside `src/` when run from the repo root. The first runs created those two directories in `src/DistributedscNOT`. They were deleted afterwards, and run.sh now exports both variables to smoke_out.
