# RECOVERED inline command from transcript /home2/saigum/.claude/projects/-scratch-saigum-DistributedscNOT/b23ef22e-079e-428a-861b-96c2eb952279.jsonl at 2026-10-10T08:40:16.249Z (gnode071). tar_extra_metrics.py runs adamson f1-4, K562, RPE1 (W2/EMD shrink0.3 for TAR).
# Bash tool command, verbatim:
cd /scratch/saigum/DistributedscNOT/benchmark_runs/tar_missing_metrics_20261010; source ~/envs/gts/bin/activate; export PYTHONUNBUFFERED=1
CUDA_VISIBLE_DEVICES=0 setsid nohup bash -c "python tar_extra_metrics.py --dataset adamson --folds 1,2,3,4 > logs/adamson_f1-4.log 2>&1; python tar_extra_metrics.py --dataset replogle_k562_essential > logs/k562.log 2>&1" >/dev/null 2>&1 &
CUDA_VISIBLE_DEVICES=1 setsid nohup python tar_extra_metrics.py --dataset replogle_rpe1_essential > logs/rpe1.log 2>&1 &
sleep 1; pgrep -af tar_extra_metrics | grep python | cut -c1-120

# ---- recorded output (truncated) ----
# [1]-  Done                    CUDA_VISIBLE_DEVICES=0 setsid nohup bash -c "python tar_extra_metrics.py --dataset adamson --folds 1,2,3,4 > logs/adamson_f1-4.log 2>&1; python tar_extra_metrics.py --dataset replogle_k562_essential > logs/k562.log 2>&1" > /dev/null 2>&1
# [2]+  Done                    CUDA_VISIBLE_DEVICES=1 setsid nohup python tar_extra_metrics.py --dataset replogle_rpe1_essential > logs/rpe1.log 2>&1
# 835783 /bin/bash -c source /home2/saigum/.claude/shell-snapshots/snapshot-bash-1791620705552-d5xgon.sh 2>/dev/null || tr
# 835800 bash -c python tar_extra_metrics.py --dataset adamson --folds 1,2,3,4 > logs/adamson_f1-4.log 2>&1; python tar_ex
# 835801 python tar_extra_metrics.py --dataset replogle_rpe1_essential
# 835832 python tar_extra_metrics.py --dataset adamson --folds 1,2,3,4
# 835853 /bin/bash -c source /home2/saigum/.claude/shell-snapshots/snapshot-bash-1791620705552-d5xgon.sh 2>/dev/null || tr
