#!/bin/bash
# RECOVERED from transcript 57fb4e23-b414-4d3a-bc01-a19ff04e58aa.jsonl at 2026-10-16T10:30:35.952Z (tool_use toolu_01LeMVhbvSc3DFMYYt3W7nGg); ran on gnode074 as an inline Bash command. Creates state_adamson_ckpteval_20261016 run root: copies Adamson setup, rewrites manifest root, copies Sep-5 State checkpoints as last.ckpt, sed-edits launcher RUN_ROOT override.
set -e; R=/scratch/saigum_2/runs/state_adamson_ckpteval_20261016
mkdir -p $R; cp -r /scratch/saigum_2/runs/state_ptrag_adamson_20261014/setup $R/setup
sed -i "s#/scratch/saigum_2/runs/state_ptrag_adamson_20261014/setup#$R/setup#g" $R/setup/manifest.json
grep -c "$R/setup" $R/setup/manifest.json
for k in 0 1 2 3 4; do d=$R/results/runs/adamson/fold_$k/state/checkpoints; mkdir -p $d; cp /scratch/saigum/state_ptrag_checkpoints/adamson_fold_${k}_state.ckpt $d/last.ckpt; cmp /scratch/saigum/state_ptrag_checkpoints/adamson_fold_${k}_state.ckpt $d/last.ckpt && echo "fold $k copied"; done
# launcher: allow RUN_ROOT override for the adamson group
cd /scratch/finish/launchers_gnode074 && sed -i 's#^        RUN_ROOT=/scratch/saigum_2/runs/state_ptrag_adamson_20261014 ;;#        RUN_ROOT="${RUN_ROOT:-/scratch/saigum_2/runs/state_ptrag_adamson_20261014}" ;;#' run_state_ptrag_gnode074.sbatch && grep -n 'RUN_ROOT=' run_state_ptrag_gnode074.sbatch
