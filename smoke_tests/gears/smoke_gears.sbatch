#!/bin/bash
#SBATCH -J smoke-gears-adamson
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --nodelist=gnode074
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/tmp/claude-3339/-scratch-finish/1da5abee-48cd-4da7-85e2-9e34c0c34ea6/scratchpad/smoke_out/gears/slurm-%j.out
set -Eeuo pipefail
echo "[$(date --iso-8601=seconds)] job=$SLURM_JOB_ID host=$(hostname) CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
export OMP_NUM_THREADS=4
cd /scratch/saigum_code/smoke_tests/gears
( time bash run.sh ) > run.log 2>&1
echo "[$(date --iso-8601=seconds)] rc=$?"
