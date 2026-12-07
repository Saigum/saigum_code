#!/bin/bash
R=/scratch/saigum/DistributedscNOT/benchmark_runs/c0_target_aligned_20260928
L=/scratch/saigum/DistributedscNOT/benchmark_runs/fast_retrieval_lab_20260928
for p in 1327431 $(cat $R/logs/queue_A2.pid); do while kill -0 $p 2>/dev/null; do sleep 60; done; done
$R/run_queue.sh C 0 replogle_rpe1_essential:2 replogle_rpe1_essential:3 replogle_rpe1_essential:4 replogle_rpe1_essential:0 replogle_rpe1_essential:1
# rescoring, one process at a time
sed -i 's|^stream_ta & stream_c0 & wait|stream_ta; stream_c0|; /^for p in 1287315/,/^done$/d' $L/run_rescore_after_training.sh
$L/run_rescore_after_training.sh
