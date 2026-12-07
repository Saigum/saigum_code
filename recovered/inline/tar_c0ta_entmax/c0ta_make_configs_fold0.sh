# RECOVERED inline command from transcript /home2/saigum/.claude/projects/-scratch-saigum-DistributedscNOT/dc70fcd2-337e-4071-822d-808d7998b672.jsonl at 2026-09-28T12:38:33.246Z (gnode071). Generated C0-TA fold-0 configs (adamson/K562/RPE1) from C0 configs in signed_retrieval_v2.
# Bash tool command, verbatim:
cd /scratch/saigum/DistributedscNOT; source ~/envs/gts/bin/activate; R=benchmark_runs/c0_target_aligned_20260928; mkdir -p $R/configs $R/logs $R/runs; python - <<'EOF'
import yaml
from pathlib import Path
REPO=Path('/scratch/saigum/DistributedscNOT'); R=REPO/'benchmark_runs/c0_target_aligned_20260928'
C0=REPO/'benchmark_runs/signed_retrieval_v2/signed_retrieval_v2_all_folds/generated_configs'
alias='retrieval_composed_delta_entmax_retrieval_pretrain_deweighted_v2'
new='c0_target_aligned'
for ds in ['adamson','replogle_k562_essential','replogle_rpe1_essential']:
    for fold in [0]:
        cfg=yaml.safe_load(open(C0/ds/alias/f'fold_{fold}.yaml'))
        cfg['model']['ot_gene_pert_target_aligned_bank']=True
        cfg['model']['ot_gene_pert_target_self_knockdown']=True
        out=R/'runs'/ds/new/f'fold_{fold}'
        assert not (out/'ot_gene_pert_metrics.json').exists()
        cfg['training']['output_dir']=str(out)
        cfg['training']['wandb_run_name']=f'{new}_{ds}_fold_{fold}'
        p=R/'configs'/f'{ds}__{new}__fold_{fold}.yaml'
        yaml.safe_dump(cfg,open(p,'w'),sort_keys=False)
        print(p)
EOF
diff <(python -c "import yaml,json;print(json.dumps(yaml.safe_load(open('benchmark_runs/signed_retrieval_v2/signed_retrieval_v2_all_folds/generated_configs/adamson/retrieval_composed_delta_entmax_retrieval_pretrain_deweighted_v2/fold_0.yaml')),indent=0,sort_keys=True))") <(python -c "import yaml,json;print(json.dumps(yaml.safe_load(open('$R/configs/adamson__c0_target_aligned__fold_0.yaml')),indent=0,sort_keys=True))"); nvidia-smi --query-gpu=index,memory.used --format=csv

# ---- recorded output (truncated) ----
# /scratch/saigum/DistributedscNOT/benchmark_runs/c0_target_aligned_20260928/configs/adamson__c0_target_aligned__fold_0.yaml
# /scratch/saigum/DistributedscNOT/benchmark_runs/c0_target_aligned_20260928/configs/replogle_k562_essential__c0_target_aligned__fold_0.yaml
# /scratch/saigum/DistributedscNOT/benchmark_runs/c0_target_aligned_20260928/configs/replogle_rpe1_essential__c0_target_aligned__fold_0.yaml
# 40a41,42
# > "ot_gene_pert_target_aligned_bank": true,
# > "ot_gene_pert_target_self_knockdown": true,
# 98c100
# < "output_dir": "/scratch/saigum/DistributedscNOT/benchmark_runs/signed_retrieval_v2/signed_retrieval_v2_all_folds/runs/adamson/retrieval_composed_delta_entmax_retrieval_pretrain_deweighted_v2/fold_0",
# ---
# > "output_dir": "/scratch/saigum/DistributedscNOT/benchmark_runs/c0_target_aligned_20260928/runs/adamson/c0_target_aligned/fold_0",
# 107c109
# < "wandb_run_name": "entmax_adamson_retrieval_composed_delta_entmax_retrieval_pretrain_deweighted_v2_fold_0",
# ---
# > "wandb_run_name": "c0_target_aligned_adamson_fold_0",
# index, memory.used [MiB]
# 0, 855 MiB
# 1, 3 MiB
