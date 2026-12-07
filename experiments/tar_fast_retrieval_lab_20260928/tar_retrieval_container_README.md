# TAR (Target-Aligned Retrieval) container

Symlink-only staging folder. All real files live in
`benchmark_runs/fast_retrieval_lab_20260928/` (TAR code, caches, results) and
the repo root (shared pipeline code). Edit the real targets, not the links.
Datasets (`.h5ad`) are not linked; paths to them are in `lab/build_cache.py:H5AD`.

```
lab/         TAR code
  tar.py            model: multi-source scoring, entmax retrieval, target alignment, LOO fit
  methods.py        similarity sources (emb / coexp / resp / eoq), de-selfed bank, entmax
  lab.py            cache loader + fast numpy ports of utils.py metrics
  build_cache.py    per-fold cache, pipeline conventions (main.py data path)
  build_cache_all.py per-fold cache, TxPert-recomputation conventions (all held-out conds)
  run_tar.py        fit TAR per fold, save val/test deltas -> results/preds/<tag>/
  final_eval.py     official eval: rebuild test split as main.py, generate cells, utils.py + compute_distribution_metrics
  compare_txpert.py paired per-condition TAR vs TxPert
  screen*.py        quick screening scripts used during development
  c0_folds.json     C0 per-fold test metrics for reference
repo_deps/   every repo file TAR loads at runtime (checked via sys.modules + static import scan):
             datasets.py, finnish_model.py, utils.py, main.py, models.py, od_rsr.py,
             benchmark_runs/{evaluate_saved_txpert_checkpoints,diagnose_relation_retrieval,entmax_deg_metrics}.py
             (the last two are lazy imports inside finnish_model.py), ot-gene-pert/ (model/data/utils.py
             loaded dynamically by finnish_model._load_ot_gene_pert_modules)
configs/splits  canonical 5-fold split JSONs (identical to TxPert's)
embeddings/  HiG2Vec, LLM gene embeddings, STRING
cache/       precomputed per-fold caches (*.npz, *_all.npz)
results/     preds/, final_eval/, txpert_percond/, logs/
```

Run (always `source ~/envs/gts/bin/activate`, GPU 1):

```bash
cd tar_retrieval_container/lab
CUDA_VISIBLE_DEVICES=1 python build_cache.py --dataset replogle_k562_essential --folds 3,4
CUDA_VISIBLE_DEVICES=1 python run_tar.py --dataset adamson            # tag tar_base
python compare_txpert.py --dataset adamson
CUDA_VISIBLE_DEVICES=1 python final_eval.py --dataset adamson --gens shrink0.3 --split test
```

Scripts resolve their own paths via `Path(__file__).resolve()`, so running
through these links reads/writes the real lab directory.
