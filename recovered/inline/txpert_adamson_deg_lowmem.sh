#!/bin/bash
# RECOVERED inline commands from transcript /home2/saigum/.claude/projects/-scratch-saigum-DistributedscNOT/03a0c672-5b10-4e09-9985-8d32a9784ae4.jsonl
# at 2026-10-10T11:31:22Z (zip extraction) and 2026-10-10T11:33:00Z (scoring loop); ran on gnode071 in
# /scratch/saigum/DistributedscNOT/benchmark_runs/missing_metrics_inference_20261010.
# Produces TxPert Adamson DEG cells (mean-based DEG only; DE fields of the lowmem evaluator equal global ones and were NOT used).
# Aggregated into the table by scripts/aggregate_and_update_table.py (from_jsons("adamson","TxPert", out/txpert/adamson/fold_k/metrics.json)).
cd /scratch/saigum/DistributedscNOT/benchmark_runs/missing_metrics_inference_20261010
mkdir -p ckpt_extract/txpert_adamson && (cd ckpt_extract/txpert_adamson && unzip -q -o /scratch/saigum/perturbation-model-reproducibility-20260807.zip "txpert/otgenepert_metrics_eval_20260711/predictions/adamson/*")
# splits: od_rsr_canonical_fivefold/splits/adamson == retrieval_otgenepert_task_benchmark/splits/adamson (cmp-verified in the session)
source ~/envs/gts/bin/activate
setsid nohup bash -c 'for k in 0 1 2 3 4; do python -u ~/ada_ws/scLAMBDA/scripts/evaluate_prediction_artifact_lowmem.py --dataset adamson --fold $k --model txpert --data-path /scratch/saigum/DistributedscNOT/datasets/adamson/adamson/perturb_processed_embeddings.h5ad --split-path /scratch/saigum/DistributedscNOT/benchmark_runs/fivefold_retrieval_prior_ablations/od_rsr_canonical_fivefold/splits/adamson/fold_$k.json --results-pkl ckpt_extract/txpert_adamson/txpert/otgenepert_metrics_eval_20260711/predictions/adamson/fold_$k/test_results.pkl --output-path out/txpert/adamson/fold_$k/metrics.json > logs/txpert_adamson_lowmem_f$k.log 2>&1; echo "$(date -Iseconds) txpert_adamson_f$k rc=$?" >> logs/progress.txt; done' >/dev/null 2>&1 &
