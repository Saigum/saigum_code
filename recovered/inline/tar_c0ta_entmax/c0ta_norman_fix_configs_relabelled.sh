# RECOVERED inline command from transcript /home2/saigum/.claude/projects/-scratch-saigum-DistributedscNOT/b23ef22e-079e-428a-861b-96c2eb952279.jsonl at 2026-10-04T06:23:24.817Z (gnode071). Pointed C0-TA Norman configs at relabelled X+ctrl h5ad and relabelled splits; moved failed-orientation logs.
# Bash tool command, verbatim:
cd /scratch/saigum/DistributedscNOT; R=benchmark_runs/c0_target_aligned_norman_newsplit_20261004; source ~/envs/gts/bin/activate; python - <<'EOF'
import anndata as ad, json, numpy as np
R='benchmark_runs/c0_target_aligned_norman_newsplit_20261004'
n=ad.read_h5ad(f'{R}/data/norman_xctrl_relabelled.h5ad', backed='r')
o=ad.read_h5ad('datasets/norman/norman/perturb_processed_embeddings.h5ad', backed='r')
vc=n.obs['condition'].astype(str).value_counts(); ovc=o.obs['condition'].astype(str).value_counts()
keys=set(n.uns['rank_genes_groups_cov_all'].keys())
for k in range(5):
    s=json.load(open(f'{R}/splits/fold_{k}.json')); so=json.load(open(f'norman/fold_{k}.json'))
    for part in s:
        for c,co in zip(s[part],so[part]):
            assert vc[c]==ovc[co], (c,co)
            if c!='ctrl':
                nm=set(n.obs.loc[n.obs['condition']==c,'condition_name'].astype(str)); assert len(nm)==1 and nm.pop() in keys, c
print('splits ok; shapes', n.shape, o.shape, 'obs_names equal', (n.obs_names==o.obs_names).all(), 'var equal', (n.var_names==o.var_names).all())
EOF
for k in 0 1 2 3 4; do sed -i "s#h5ad_path: .*#h5ad_path: /scratch/saigum/DistributedscNOT/$R/data/norman_xctrl_relabelled.h5ad#; s#split_json_path: .*#split_json_path: /scratch/saigum/DistributedscNOT/$R/splits/fold_$k.json#" $R/configs/norman__c0_target_aligned__fold_$k.yaml; done
grep -h "h5ad_path\|split_json_path" $R/configs/*fold_2.yaml; ls $R/runs/norman/c0_target_aligned/*; rm -rf $R/runs/norman/c0_target_aligned/fold_0 $R/runs/norman/c0_target_aligned/fold_2; mkdir -p $R/logs/failed_orientation; mv $R/logs/norman_fold*.log $R/logs/_progress.log $R/logs/failed_orientation/

# ---- recorded output (truncated) ----
# splits ok; shapes (91205, 5045) (91205, 5045) obs_names equal True var equal True
#   h5ad_path: /scratch/saigum/DistributedscNOT/benchmark_runs/c0_target_aligned_norman_newsplit_20261004/data/norman_xctrl_relabelled.h5ad
#   split_json_path: /scratch/saigum/DistributedscNOT/benchmark_runs/c0_target_aligned_norman_newsplit_20261004/splits/fold_2.json
# split.json
