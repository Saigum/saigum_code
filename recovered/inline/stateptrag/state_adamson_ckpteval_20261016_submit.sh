#!/bin/bash
# RECOVERED from transcript 57fb4e23-b414-4d3a-bc01-a19ff04e58aa.jsonl at 2026-10-16T10:30:50.349Z (tool_use toolu_01BNNN2BeQcH12fv8J4aSuiN); ran on gnode074 as an inline Bash command. sbatch submission of job 23914 (state-adamson-ckpt) from /scratch/finish/launchers_gnode074.
sbatch -J state-adamson-ckpt --array=0-4 --export=ALL,MODEL=state,GROUP=adamson,RUN_ROOT=/scratch/saigum_2/runs/state_adamson_ckpteval_20261016 run_state_ptrag_gnode074.sbatch; sleep 5; squeue -u $USER -o "%.18i %.20j %.8T %.10M %.30R"
