# RECOVERED inline command from transcript /home2/saigum/.claude/projects/-scratch-saigum-DistributedscNOT/03a0c672-5b10-4e09-9985-8d32a9784ae4.jsonl at 2026-10-10T11:31:17.072Z (gnode071). tar_deg_mean.py runs (default shrink0.3) for norman/K562/RPE1; Norman later re-run as v2 at 12:01:52.
# Bash tool command, verbatim:
cd /scratch/saigum/DistributedscNOT/benchmark_runs/missing_metrics_inference_20261010; setsid nohup bash -c 'source ~/envs/gts/bin/activate; export CUDA_VISIBLE_DEVICES=2; for d in norman replogle_k562_essential replogle_rpe1_essential; do python -u scripts/tar_deg_mean.py --dataset $d > logs/tar_deg_$d.log 2>&1; echo "$(date -Iseconds) tar_deg_$d rc=$?" >> logs/progress.txt; done' > /dev/null 2>&1 & echo $! > logs/tar_deg.pid; cat logs/progress.txt 2>/dev/null; free -g | head -2

# ---- recorded output (truncated) ----
#                total        used        free      shared  buff/cache   available
# Mem:             125          25           2           0          97          98
# [1]+  Done                    setsid nohup bash -c 'source ~/envs/gts/bin/activate; export CUDA_VISIBLE_DEVICES=2; for d in norman replogle_k562_essential replogle_rpe1_essential; do python -u scripts/tar_deg_mean.py --dataset $d > logs/tar_deg_$d.log 2>&1; echo "$(date -Iseconds) tar_deg_$d rc=$?" >> logs/progress.txt; done' > /dev/null 2>&1
