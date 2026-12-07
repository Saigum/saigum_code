# RECOVERED inline code from transcript /home2/saigum/.claude/projects/-scratch-finish/57fb4e23-b414-4d3a-bc01-a19ff04e58aa.jsonl
# tool_use id toolu_01HekmSSDBUjSoBaHNxdf2ff at 2026-10-16T11:02:31.079Z (UTC); ran on gnode074 unless noted
# Purpose: Read State Adamson ckpt-eval metrics.json (5 folds), verify, build cells -> state_adamson_cells.json
# Full original Bash command (shell context) is reproduced below as comments; the python heredoc body follows.
#
# | cat /tmp/claude-3339/-scratch-finish/57fb4e23-b414-4d3a-bc01-a19ff04e58aa/tasks/bbi4pz2cu.output; cd /tmp/claude-3339/-scratch-finish/57fb4e23-b414-4d3a-bc01-a19ff04e58aa/scratchpad && /home2/saigum/envs/gts/bin/python - <<'EOF' 2>&1 | grep -v Warn
# |    [python body below]
# | EOF

import json, torch, subprocess
from cells import column, ROWS
R="/scratch/saigum_2/runs/state_adamson_ckpteval_20261016/results/runs/adamson/fold_{k}/state"
ms=[]
for k in range(5):
    d=R.format(k=k); m=json.load(open(d+"/metrics/metrics.json"))
    sp=json.load(open(f"/scratch/finish/2_state_ptrag_adamson_de/splits/adamson/fold_{k}.json")); n=len([c for c in sp["test_conds"] if c!="ctrl"])
    same=subprocess.run(["cmp","-s",d+"/checkpoints/last.ckpt",f"/scratch/saigum/state_ptrag_checkpoints/adamson_fold_{k}_state.ckpt"]).returncode==0
    log=open(f"/scratch/saigum_2/runs/state_adamson_ckpteval_20261016/results/logs/adamson/fold_{k}_state.log").read()
    print(k, "dataset",m["dataset"],"fold",m["fold"],"n",m["test/n_test_conditions"],"/",n,"ckpt-unchanged",same,"max_steps-reached","max_steps=6000` reached" in log,
          "DE!=global", m["test/de_mse"]!=m["test/mse"], m["test/de_gene_source"])
    assert m["test/n_test_conditions"]==n and same and m["test/de_mse"]!=m["test/mse"]
    ms.append(m)
new=column(ms)
tab={}
for l in open("/home2/saigum/comparison_full.tex").read().split("\n")[19:41]:
    for lab,_ in ROWS:
        if l.startswith(lab): tab[lab]=l.split("&")[6].strip()
print(f"\n{'metric':26}{'table (old run)':>24}{'re-evaluated ckpts':>24}")
for lab,_ in ROWS: print(f"{lab:26}{tab.get(lab,''):>24}{new[lab]:>24}")
json.dump({"folds":ms,"cells":new},open("state_adamson_cells.json","w"),indent=1)

# ---- recorded output (truncated) ----
# >      23914_0  COMPLETED   00:05:35      0:0 
# >      23914_1  COMPLETED   00:06:03      0:0 
# >      23914_2  COMPLETED   00:05:35      0:0 
# >      23914_3  COMPLETED   00:07:15      0:0 
# >      23914_4  COMPLETED   00:06:41      0:0 
# > 
# > [exited with code 0]
# > 0 dataset adamson fold 0 n 18 / 18 ckpt-unchanged True max_steps-reached True DE!=global True rank_genes_groups_cov_all top 20
# > 1 dataset adamson fold 1 n 17 / 17 ckpt-unchanged True max_steps-reached True DE!=global True rank_genes_groups_cov_all top 20
# > 2 dataset adamson fold 2 n 17 / 17 ckpt-unchanged True max_steps-reached True DE!=global True rank_genes_groups_cov_all top 20
# > 3 dataset adamson fold 3 n 17 / 17 ckpt-unchanged True max_steps-reached True DE!=global True rank_genes_groups_cov_all top 20
# > 4 dataset adamson fold 4 n 17 / 17 ckpt-unchanged True max_steps-reached True DE!=global True rank_genes_groups_cov_all top 20
# > 
# > metric                             table (old run)      re-evaluated ckpts
# > MSE $                            $0.0063\pm0.0021$       $0.0057\pm0.0019$
# > DE MSE $                                        --         $0.185\pm0.072$
# > Average $p$-value                  $0.306\pm0.060$                      --
# > PCC $                             $0.989\pm0.0035$        $0.991\pm0.0030$
# > DE PCC $                                        --         $0.949\pm0.020$
# > $\Delta$PCC $                      $0.583\pm0.084$         $0.616\pm0.068$
# > DE $\Delta$PCC $                                --         $0.551\pm0.080$
# > Sign-flip fraction $               $0.342\pm0.022$         $0.334\pm0.030$
# > DE sign-flip fraction $                         --         $0.107\pm0.032$
# > Wasserstein-2 $                    $30.95\pm0.559$         $30.70\pm0.462$
# > EMD $                              $30.67\pm0.558$         $30.42\pm0.473$
# > Sinkhorn $                        $8946.5\pm109.3$        $8523.7\pm148.5$
# > Sliced Wasserstein $               $0.091\pm0.012$         $0.081\pm0.013$
# > MMD $                     $0.0079\pm8.14\times10^{-5}$$0.0000\pm6.11\times10^{-6}$
# > DEG overlap $                        $6.26\pm1.81$           $7.11\pm1.38$
# > DEG accuracy $                    $0.995\pm0.0007$        $0.995\pm0.0005$
# > DEG precision $                    $0.313\pm0.090$         $0.355\pm0.069$
# > DEG recall $                       $0.313\pm0.090$         $0.355\pm0.069$
# > DEG F1 $                           $0.313\pm0.090$         $0.355\pm0.069$
# > DEG Jaccard $                      $0.192\pm0.061$         $0.223\pm0.052$
# > Shell cwd was reset to /scratch/finish
