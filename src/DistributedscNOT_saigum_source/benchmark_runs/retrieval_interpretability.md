# Retrieval interpretability experiment

`analyze_retrieval_interpretability.py` is a standalone reader for trained OTGenePert retrieval checkpoints. It does not edit `main.py`, `finnish_model.py`, `models.py`, checkpoints, or AnnData files.

For every validation/test single-gene query, it records which training-bank perturbation genes receive the highest retrieval scores. It also records the model’s source-fusion weights, candidate-bank delta similarity to the held-out perturbation, and—when applicable—the graph mixer’s neighbors.

## What to prepare

Use one manifest row per dataset/variant/fold. Paths can be absolute or relative to the repository root:

```json
{
  "tasks": [
    {
      "dataset": "replogle_k562_essential",
      "variant": "retrieval_full",
      "fold": 0,
      "config_path": "configs/datasets/replogle_k562_essential/full_set/Replogle_K562_Essential_OTGenePert_RetrievalPrior.yaml",
      "split_path": "path/to/fold_0/split.json",
      "checkpoint_path": "path/to/fold_0/ot_gene_pert_model.pth"
    }
  ]
}
```

Repeat this for `replogle_rpe1_essential`, folds, and the variants you want to compare. The config must be the config used to train the checkpoint, especially for the embedding sources and model dimensions. Useful variants are the full retrieval model, retrieval-only, composed-delta, uniform-fusion, graph-mixed, and metric-pretraining variants.

## Run

From the repository root:

```bash
python benchmark_runs/analyze_retrieval_interpretability.py \
  --manifest benchmark_runs/retrieval_interpretability_manifest.json \
  --output-dir benchmark_runs/retrieval_interpretability/results \
  --topk-values 1 4 8 16 \
  --splits val test \
  --control-mode train_mean \
  --continue-on-error
```

`train_mean` gives a deterministic explanation using the exact training-control mean used to construct the bank. `split_mean` asks how explanations change when the validation/test control population is supplied. `sampled --control-repeats N` repeats the original cell-level conditioning with fixed seeded samples and is useful for measuring explanation stability.

Add `--include-raw-baseline` to save per-source raw embedding rankings alongside the learned adapter rankings. This helps distinguish “the GO/STRING/LLM embedding already put this gene nearby” from “the trained retrieval metric learned this neighborhood.”

## Outputs

- `retrieval_edges.csv`: one row per query, requested k, rank, and retrieved bank condition/gene. It includes learned similarity, retrieval weight, and candidate delta metrics against the held-out query delta.
- `query_summaries.csv`: one row per query/k/control repeat, including source-fusion weights, retrieved-prior metrics, and the model’s own debug top-k indices/weights.
- `graph_edges.csv`: graph-mixer neighbors for graph-mixed checkpoints.
- `raw_source_edges.csv`: optional raw per-source cosine rankings.
- `run_metadata.json`: exact tasks, settings, and any failed folds.

The primary analyses are: enrichment of retrieved genes by pathway/interaction annotations; whether top-1/top-k retrieved genes are biologically coherent for the query; correlation between retrieval similarity/weight and held-out delta similarity; overlap and stability across folds, k, and control repeats; and differences between learned source fusion and uniform/raw-source baselines. The retrieved bank gene is a candidate explanation, not a causal claim: the model combines its delta with sourcewise residual branches and, in some variants, a graph-mixed query representation.

For the no-prior variant, the script still emits the learned latent-neighbor ranking as a control, but marks it as `ranking_kind=latent_neighbor_control` and `retrieval_active=false`; those neighbors were not used by that model’s forward pass.
