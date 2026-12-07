#!/bin/bash
cd /scratch/saigum/DistributedscNOT/benchmark_runs/fast_retrieval_lab_20260928
source ~/envs/gts/bin/activate
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=8
python -u rescore_c0_txpert_convention.py --dataset adamson --folds 1,2,3,4 > logs/c0_rescore_adamson.log 2>&1
python -u rescore_c0_txpert_convention.py --dataset replogle_k562_essential > logs/c0_rescore_k562.log 2>&1
python -u rescore_c0_txpert_convention.py --dataset replogle_rpe1_essential > logs/c0_rescore_rpe1.log 2>&1
echo ALL_DONE > logs/c0_rescore_done
