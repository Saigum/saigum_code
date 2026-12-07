# RECOVERED inline command from transcript /home2/saigum/.claude/projects/-scratch-saigum-DistributedscNOT/dc70fcd2-337e-4071-822d-808d7998b672.jsonl at 2026-09-28T14:54:37.954Z (gnode071). Generated C0-TA fold 1-4 configs by text substitution from C0 configs.
# Bash tool command, verbatim:
cd /scratch/saigum/DistributedscNOT/benchmark_runs/c0_target_aligned_20260928; source ~/envs/gts/bin/activate; python - <<'EOF'
import re
from pathlib import Path
SRC=Path('../signed_retrieval_v2/signed_retrieval_v2_all_folds/generated_configs')
A='retrieval_composed_delta_entmax_retrieval_pretrain_deweighted_v2'
R='/scratch/saigum/DistributedscNOT/benchmark_runs/c0_target_aligned_20260928'
for ds in ['adamson','replogle_k562_essential','replogle_rpe1_essential']:
    ref=Path(f'configs/{ds}__c0_target_aligned__fold_0.yaml').read_text()
    for k in range(1,5):
        t=(SRC/ds/A/f'fold_{k}.yaml').read_text()
        # reproduce the fold-0 recipe exactly: check fold-0 source transforms to ref
        def xf(t,k):
            t=t.replace(f'signed_retrieval_v2/signed_retrieval_v2_all_folds/runs/{ds}/{A}/fold_{k}', f'c0_target_aligned_20260928/runs/{ds}/c0_target_aligned/fold_{k}')
            t=t.replace(f'entmax_{ds}_{A}_fold_{k}', f'c0_target_aligned_{ds}_fold_{k}')
            return t
        if k==1:
            f0=xf((SRC/ds/A/'fold_0.yaml').read_text(),0)
            # insert flags at same place as ref
            assert 'ot_gene_pert_target_aligned_bank' not in f0
        t=xf(t,k)
        # insert flags after the same line that precedes them in ref
        lines=ref.splitlines(); i=[j for j,l in enumerate(lines) if 'ot_gene_pert_target_aligned_bank' in l][0]
        anchor=lines[i-1]; key=anchor.split(':')[0]
        tl=t.splitlines(); j=[n for n,l in enumerate(tl) if l.split(':')[0]==key][0]
        tl[j+1:j+1]=lines[i:i+2]
        t='\n'.join(tl)+'\n'
        assert 'signed_retrieval_v2_all_folds' not in t
        out=Path(f'configs/{ds}__c0_target_aligned__fold_{k}.yaml'); out.write_text(t)
    # sanity: fold-0 recipe reproduces ref
    f0=xf((SRC/ds/A/'fold_0.yaml').read_text(),0).splitlines()
    lines=ref.splitlines(); i=[j for j,l in enumerate(lines) if 'ot_gene_pert_target_aligned_bank' in l][0]
    key=lines[i-1].split(':')[0]; j=[n for n,l in enumerate(f0) if l.split(':')[0]==key][0]; f0[j+1:j+1]=lines[i:i+2]
    print(ds, 'fold0 recipe matches ref:', '\n'.join(f0).strip()==ref.strip())
EOF
diff configs/replogle_k562_essential__c0_target_aligned__fold_0.yaml configs/replogle_k562_essential__c0_target_aligned__fold_3.yaml

# ---- recorded output (truncated) ----
# adamson fold0 recipe matches ref: True
# replogle_k562_essential fold0 recipe matches ref: True
# replogle_rpe1_essential fold0 recipe matches ref: True
# 52c52
# <   split_json_path: /scratch/saigum/DistributedscNOT/benchmark_runs/retrieval_otgenepert_task_benchmark/splits/replogle_k562_essential/fold_0.json
# ---
# >   split_json_path: /scratch/saigum/DistributedscNOT/benchmark_runs/retrieval_otgenepert_task_benchmark/splits/replogle_k562_essential/fold_3.json
# 75c75
# <   output_dir: /scratch/saigum/DistributedscNOT/benchmark_runs/c0_target_aligned_20260928/runs/replogle_k562_essential/c0_target_aligned/fold_0
# ---
# >   output_dir: /scratch/saigum/DistributedscNOT/benchmark_runs/c0_target_aligned_20260928/runs/replogle_k562_essential/c0_target_aligned/fold_3
# 81c81
# <   wandb_run_name: c0_target_aligned_replogle_k562_essential_fold_0
# ---
# >   wandb_run_name: c0_target_aligned_replogle_k562_essential_fold_3
