# Entmax DE inference

`orchestrate_entmax_deg_inference.py` discovers the trained checkpoints for
the four Entmax variants and launches `infer_entmax_deg_metrics.py` with
two or three `torchrun` ranks. Each rank evaluates a disjoint set of
dataset/variant/fold tasks. Before launch it queries `nvidia-smi`, rejects
GPUs with compute processes or more than 1024 MiB in use, and waits up to ten
minutes for the requested number of free GPUs. The default Slurm job requests
three GPUs; submit with `--gres=gpu:2 --export=ALL,NPROC_PER_NODE=2` for a
two-GPU run.
The evaluator writes `runs/<dataset>/<variant>/fold_<fold>/deg_metrics.json`
and rank zero writes `summary.json` below the selected output root.

The default checkpoint families are:

- `retrieval_composed_delta_entmax`
- `retrieval_composed_delta_entmax_retrieval_pretrain` (E0)
- `retrieval_only_entmax_retrieval_pretrain_deweighted` (E1)
- `retrieval_composed_delta_entmax_retrieval_pretrain_deweighted` (E2)

Run the prepared Slurm job with `job_launch/run_entmax_deg_inference.sbatch`
after reviewing its manifest. The job is intentionally separate from the
training run roots and does not submit or modify training artifacts.

Inference is low-memory and streaming: each condition is processed in chunks,
and the number of generated cells is exactly the number of observed test cells
for that condition. Predictions are reduced to sufficient statistics rather
than retained as a full test matrix; loader construction is disabled during
evaluation.

The evaluator reports two protocols for every task:

- `computed`: observed and predicted perturbed cells are each compared with
  the same controls using absolute Welch t-statistic rankings.
- `precomputed`: predicted DEGs use the same Welch ranking, while observed
  labels use H5AD `top_non_dropout_de_20`; top-100/top-200 ranks use
  `rank_genes_groups_cov_all`.

`deg_overlap` is the true-positive count, `deg_accuracy` is binary accuracy
over all genes, and precision/recall/F1/Jaccard use the standard set
definitions. `deg100_delta_pcc` and `deg200delta_pcc` correlate centered
perturbation deltas over the observed top-100/top-200 genes. The requested
`deg_200delta_pcc` spelling is retained as a delta-PCC alias; the regular
top-200 PCC is also emitted as `deg_200_pcc`.

A local manifest/dry run is:

```bash
source ~/envs/gts/bin/activate
python benchmark_runs/orchestrate_entmax_deg_inference.py \
  --prepare-only --output-root benchmark_runs/entmax_deg_inference
python benchmark_runs/orchestrate_entmax_deg_inference.py \
  --dry-run --output-root benchmark_runs/entmax_deg_inference
```
