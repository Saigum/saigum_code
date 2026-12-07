#!/bin/bash
# RECOVERED from Codex rollout ~/.codex/sessions/2026/10/07/rollout-2026-10-07T04-58-27-01a1138c-0d28-7b22-943d-26b14c35b587.jsonl (approval-review transcript, ~2026-10-06T23:35Z); ran on gnode074.
# Generates /scratch/saigum/runs/norman_single_gene_20261005/state_ptrag/setup_rerun_20261007 (manifest.json + configs/norman/fold_k.toml, dated Oct 7 05:03 IST),
# which job 10447 (run_state_ptrag_norman_gears_replogle_2gpu_20261007.sbatch) then used for Norman State/PT-RAG.
/home2/saigum/envs/gts/bin/python /scratch/saigum/source/PT-RAG_ICLR/scripts/setup_canonical_benchmark.py \
  --canonical-splits /scratch/saigum/inputs/split_root \
  --output-root /scratch/saigum/runs/norman_single_gene_20261005/state_ptrag/setup_rerun_20261007 \
  --dataset-path norman=/scratch/saigum/runs/norman_single_gene_20261005/norman_single_gene_only.h5ad \
  --datasets norman --folds 0 1 2 3 4
