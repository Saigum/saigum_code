#!/bin/bash
#SBATCH --job-name=smoke-dscnot
#SBATCH --nodelist=gnode074
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=/tmp/claude-3339/-scratch-finish/1da5abee-48cd-4da7-85e2-9e34c0c34ea6/scratchpad/smoke_out/slurm-smoke-dscnot-%j.out
# Smoke tests for OTGenePert / C0-TA / Entmax (Adamson fold 0). Each method's steps are skipped if their outputs already
# exist from the earlier interactive run (C0-TA and Entmax completed there; only OTGenePert inference + finish4_train remain).
set -x
SC=/scratch/saigum_code
OUT=/tmp/claude-3339/-scratch-finish/1da5abee-48cd-4da7-85e2-9e34c0c34ea6/scratchpad/smoke_out
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES host=$(hostname)"; nvidia-smi -L
# --- OTGenePert: retrain main (the interactive run was killed after the checkpoint save, so ckpt and metrics are re-made together),
#     then ckpt_infer native, rescore_native_deg, finish4_train 1 epoch. Uses smoke_tests/otgenepert/run.sh with the GPU Slurm gave us.
if [ ! -f $OUT/otgenepert/infer/otgenepert/adamson/fold_0/deg_mean_based_v2.json ]; then
  rm -rf $OUT/otgenepert/main_train $OUT/otgenepert/infer
  sed "s#^export CUDA_VISIBLE_DEVICES=0 #export CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES #; s#OMP_NUM_THREADS=8 MKL_NUM_THREADS=8#OMP_NUM_THREADS=4 MKL_NUM_THREADS=4#" \
     $SC/smoke_tests/otgenepert/run.sh > $OUT/otgenepert/run_slurm.sh
  bash $OUT/otgenepert/run_slurm.sh > $OUT/otgenepert/run_slurm.trace 2>&1
fi
# --- C0-TA (train, rescore, ckpt_infer) ---
if [ ! -f $OUT/c0ta/infer/c0ta/adamson/fold_0/deg_mean_based.json ]; then
  sed "s#^export CUDA_VISIBLE_DEVICES=0 #export CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES #" $SC/smoke_tests/c0ta/run.sh > $OUT/c0ta/run_slurm.sh
  bash $OUT/c0ta/run_slurm.sh > $OUT/c0ta/run_slurm.trace 2>&1
fi
# --- Entmax (train; DEG inference is run on CPU separately, see smoke_tests/entmax/run.sh) ---
if [ ! -f $OUT/entmax/train/fold_0/ot_gene_pert_metrics.json ]; then
  sed "s#^export CUDA_VISIBLE_DEVICES=0 #export CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES #" $SC/smoke_tests/entmax/run.sh > $OUT/entmax/run_slurm.sh
  bash $OUT/entmax/run_slurm.sh > $OUT/entmax/run_slurm.trace 2>&1
fi
echo ALL_DONE
