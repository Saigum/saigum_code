# Canonical PT-RAG and STATE benchmark bundle

This directory collects symlinks to the inputs and code used for the 25
canonical full-gene folds (five datasets × five folds). The large H5AD files
and the GenePT embedding pickle are not copied.

Contents:

- `canonical_splits/splits/`: the 25 canonical train/validation/test JSON files.
- `configs/generated/`: the 25 generated PT-RAG/STATE TOML configurations.
- `manifest.json`: the benchmark task manifest.
- `datasets/`: source H5AD files for Adamson, Norman, Dixit, and both Replogle datasets.
- `embeddings/gene_embs.pickle`: GenePT embeddings used by PT-RAG.
- `src/`: the repository Python package, including the NumPy FAISS compatibility layer.
- `scripts/`: setup, orchestration, and metric-computation entry points.
- `ptrag_canonical_25_fullgene_gnode075.sbatch`: the two-GPU Slurm runner.

The generated manifest and TOML files retain the original absolute source
paths so they can be passed directly to the existing runner. The symlinked
dataset paths are convenient aliases for inspection and handoff.

Example from the repository root:

```bash
/home2/saigum/envs/gts/bin/python \
  scripts/orchestrate_canonical_benchmark.py \
  --manifest canonical_25_fullgene_bundle/manifest.json \
  --output-root runs/canonical_25_fullgene_results \
  --genept-path canonical_25_fullgene_bundle/embeddings/gene_embs.pickle \
  --python-bin /home2/saigum/envs/gts/bin/python \
  --models ptrag state --mode all --resume
```

The canonical split source used by the manifest is
`/scratch/saigum/canonical_splits/splits`.
