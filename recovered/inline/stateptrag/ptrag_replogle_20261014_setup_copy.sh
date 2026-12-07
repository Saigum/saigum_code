#!/bin/bash
# RECOVERED from transcript 57fb4e23-b414-4d3a-bc01-a19ff04e58aa.jsonl at 2026-10-14T13:17:16.510Z (tool_use toolu_01AgCW5SdjF3gEuwP4xdSZED); ran on gnode074 as an inline Bash command. Creates /scratch/saigum_2/runs/ptrag_replogle_20261014/setup by copying state_replogle_20261010 setup with paths rewritten.
set -e
R1=/scratch/saigum_2/runs/ptrag_replogle_20261014
mkdir -p /scratch/saigum_2/runs/slurm_logs $R1
cp -r /scratch/finish/1_ptrag_replogle_de/configs/state_ptrag_setup $R1/setup
rm -f $R1/setup/.setup.lock
cd $R1/setup
find . -type f \( -name '*.toml' -o -name manifest.json \) -exec sed -i -E \
  -e 's#/scratch/saigum_2/source/DistributedscNOT/datasets/(replogle_[a-z0-9]+_essential)/\1/perturb_processed_embeddings\.h5ad#/scratch/finish/1_ptrag_replogle_de/data/\1/perturb_processed_embeddings.h5ad#g' \
  -e 's#/scratch/saigum_2/runs/state_replogle_20261010/setup#'"$R1"'/setup#g' \
  -e 's#/scratch/saigum_2/source/DistributedscNOT/benchmark_runs/retrieval_otgenepert_task_benchmark/splits#/scratch/finish/1_ptrag_replogle_de/splits#g' {} +
echo "leftover old paths:"; grep -rn "/scratch/saigum_2/source\|state_replogle_20261010" . || echo none
echo "diff vs original (path lines only expected):"
diff -r /scratch/finish/1_ptrag_replogle_de/configs/state_ptrag_setup . -x .setup.lock | grep -E '^[<>]' | sed -E 's#"(/[^"]+)"#PATH#g' | sort | uniq -c | sort -rn | head
/home2/saigum/envs/gts/bin/python - <<'EOF'
import json,os
m=json.load(open("manifest.json"))
for t in m["tasks"]:
    for k in ("source_h5ad","toml_config"): assert os.path.exists(t[k]),t[k]
print(len(m["tasks"]),"tasks, all paths exist")
EOF
