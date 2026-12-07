#!/bin/bash
# RECOVERED from transcript /home2/saigum/.claude/projects/-scratch-saigum-DistributedscNOT/03a0c672-5b10-4e09-9985-8d32a9784ae4.jsonl at 2026-10-10T11:29:41.688Z; original path /scratch/saigum/DistributedscNOT/benchmark_runs/missing_metrics_inference_20261010/scripts/queues.sh on gnode071; history replayed in order: heredoc-cat@2026-10-10T11:29:41.688Z; may differ from final version if later edited outside the transcripts. 
# usage: queues.sh <queue> ; runs serially, logs to logs/
source ~/envs/gts/bin/activate
cd /scratch/saigum/DistributedscNOT/benchmark_runs/missing_metrics_inference_20261010
BR=/scratch/saigum/DistributedscNOT/benchmark_runs
C=$BR/c0_target_aligned_20260928/configs
RS=$BR/fast_retrieval_lab_20260928/c0_rescore/c0_target_aligned
NC=$BR/c0_target_aligned_norman_newsplit_20261004
run() { name=$1; shift; python -u scripts/ckpt_infer.py "$@" --out out > logs/$name.log 2>&1; rc=$?; echo "$(date -Iseconds) $name rc=$rc" >> logs/progress.txt; }
c0tx() { ds=$1; f=$2; run c0ta_${ds}_f$f --model c0ta --dataset $ds --folds $f --scope txpert --config_pattern "$C/${ds}__c0_target_aligned__fold_{fold}.yaml" --orig_metrics_pattern "$RS/$ds/fold_{fold}/txpert_convention_metrics.json"; }
case $1 in
A) export CUDA_VISIBLE_DEVICES=0; for f in 1 2 3 4; do c0tx adamson $f; done; for f in 0 1 2 3 4; do c0tx replogle_k562_essential $f; done ;;
B) export CUDA_VISIBLE_DEVICES=1; for f in 0 1 2 3 4; do c0tx replogle_rpe1_essential $f; done ;;
C) export CUDA_VISIBLE_DEVICES=2
   for f in 0 1 2 3 4; do run c0ta_norman_f$f --model c0ta --dataset norman --folds $f --scope native --config_pattern "$NC/configs/norman__c0_target_aligned__fold_{fold}.yaml" --orig_metrics_pattern "$NC/runs/norman/c0_target_aligned/fold_{fold}/ot_gene_pert_metrics.json"; done
   for f in 0 1 2 3 4; do run otgp_adamson_f$f --model otgenepert --dataset adamson --folds $f --scope native --config_pattern "$BR/fivefold_reruns/adamson_norman_dixit_rerun_20260630/generated_configs/adamson/baseline/fold_{fold}.yaml" --split_pattern "$BR/retrieval_otgenepert_task_benchmark/splits/adamson/fold_{fold}.json" --ckpt_pattern "$PWD/ckpt_extract/otgenepert_adamson/other_models/fivefold_reruns/adamson_norman_dixit_rerun_20260630/runs/adamson/baseline/fold_{fold}/ot_gene_pert_model.pth"; done
   for f in 0 1 2 3 4; do run otgp_norman_f$f --model otgenepert --dataset norman --folds $f --scope native --config_pattern "$PWD/otgenepert_norman_src/fold_{fold}/fold_{fold}.yaml" --split_pattern "$NC/splits/fold_{fold}.json" --h5ad "$PWD/otgenepert_norman_src/norman_xctrl_relabelled_single_gene_only.h5ad" --ckpt_pattern "/scratch/saigum/otgenepert_norman_newsplit_checkpoints/fold_{fold}/ot_gene_pert_model.pth"; done ;;
esac
