# RECOVERED from transcript 57fb4e23-b414-4d3a-bc01-a19ff04e58aa.jsonl at 2026-10-16T10:37:21.878Z (tool_use toolu_01851eraNSppkTj6Vfb2vhUL); ran on gnode074 as an inline Bash command. Checks resumed run did zero extra steps (weights identical) and prints fold-0 metrics.
# Original shell wrapper:
#   R=/scratch/saigum_2/runs/state_adamson_ckpteval_20261016/results/runs/adamson/fold_0/state; cmp $R/checkpoints/last.ckpt /scratch/saigum/state_ptrag_checkpoints/adamson_fold_0_state.ckpt && echo "last.ckpt unchanged"; sed -n 78,100p /scratch/saigum_2/runs/state_adamson_ckpteval_20261016/results/logs/adamson/fold_0_state.log | grep -vE "^\s*$" | cut -c1-200 | head -20; cd /tmp && /home2/saigum/envs/gts/bin/python - <<'EOF' 2>&1 | grep -v Warn
#   <python body below>
#   
#   EOF

import torch, json
R="/scratch/saigum_2/runs/state_adamson_ckpteval_20261016/results/runs/adamson/fold_0/state"
a=torch.load(R+"/checkpoints/last.ckpt",map_location="cpu",weights_only=False); b=torch.load(R+"/checkpoints/final.ckpt",map_location="cpu",weights_only=False)
print("final step",b["global_step"],"weights identical:",all(torch.equal(a["state_dict"][k],b["state_dict"][k]) for k in a["state_dict"]))
pm=torch.load(R+"/pert_onehot_map.pt",weights_only=False); print("pert map",len(pm), "dim", next(iter(pm.values())).shape, "ckpt pert_encoder in-dim", a["state_dict"]["pert_encoder.0.weight"].shape)
m=json.load(open(R+"/metrics/metrics.json"))
for k in ["test/n_test_conditions","test/mse","test/de_mse","test/pseudo_bulked_pcc","test/pseudo_bulked_pcc_de","test/pseudo_bulked_delta_pcc","test/pseudo_bulked_delta_pcc_de","test/signflip_percentage","test/singflip_percentage_de","test/wass2_dist","test/deg_overlap","test/deg_f1","test/de_gene_source"]: print(" ",k,m.get(k))
