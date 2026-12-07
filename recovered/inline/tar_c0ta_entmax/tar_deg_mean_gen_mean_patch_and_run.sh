# RECOVERED inline command from transcript /home2/saigum/.claude/projects/-scratch-saigum-DistributedscNOT/03a0c672-5b10-4e09-9985-8d32a9784ae4.jsonl at 2026-10-10T11:35:37.524Z (gnode071). Patched tar_deg_mean.py (gen=mean) and launched tar_mean_metrics (K562/RPE1) + tar_deg_mean --gen mean.
# Bash tool command, verbatim:
cd /scratch/saigum/DistributedscNOT/benchmark_runs/missing_metrics_inference_20261010/scripts; python3 - <<'EOF'
p='tar_deg_mean.py'; s=open(p).read()
old="""        n = int((obs == c).sum())
        means[c] = FE.generate(ctrl_x[FE.sample_indices(len(ctrl_x), n)], delta[c], ctrl_mu, gen).mean(0)
    return means, ctrl_mu, deg_mean.truth_sets(test_adata), test_adata.n_vars"""
new="""        if gen == "mean":  # deterministic ctrl mean + delta, as the table's TAR txpert-scope column
            means[c] = ctrl_mu + delta[c]
            continue
        n = int((obs == c).sum())
        means[c] = FE.generate(ctrl_x[FE.sample_indices(len(ctrl_x), n)], delta[c], ctrl_mu, gen).mean(0)
    return means, ctrl_mu, deg_mean.truth_sets(test_adata), test_adata.n_vars"""
assert old in s; open(p,'w').write(s.replace(old,new))
EOF
cd ..; source ~/envs/gts/bin/activate; setsid nohup bash -c 'source ~/envs/gts/bin/activate; python scripts/tar_mean_metrics.py replogle_k562_essential replogle_rpe1_essential > logs/tar_mean_metrics_replogle.log 2>&1; echo "$(date -Iseconds) tar_mean_metrics rc=$?" >> logs/progress.txt; for d in adamson replogle_k562_essential replogle_rpe1_essential; do python -u scripts/tar_deg_mean.py --dataset $d --gen mean > logs/tar_degmean_$d.log 2>&1; echo "$(date -Iseconds) tar_degmean_$d rc=$?" >> logs/progress.txt; done' >/dev/null 2>&1 &
sleep 1; cat logs/progress.txt

# ---- recorded output (truncated) ----
# [1]+  Done                    setsid nohup bash -c 'source ~/envs/gts/bin/activate; python scripts/tar_mean_metrics.py replogle_k562_essential replogle_rpe1_essential > logs/tar_mean_metrics_replogle.log 2>&1; echo "$(date -Iseconds) tar_mean_metrics rc=$?" >> logs/progress.txt; for d in adamson replogle_k562_essential replogle_rpe1_essential; do python -u scripts/tar_deg_mean.py --dataset $d --gen mean > logs/tar_degmean_$d.log 2>&1; echo "$(date -Iseconds) tar_degmean_$d rc=$?" >> logs/progress.txt; done' > /dev/null 2>&1
# 2026-10-10T17:03:05+05:30 tar_deg_norman rc=0
# 2026-10-10T17:04:09+05:30 txpert_adamson_f0 rc=0
# 2026-10-10T17:04:52+05:30 c0ta_norman_f0 rc=0
# 2026-10-10T17:05:33+05:30 tar_deg_replogle_k562_essential rc=0
