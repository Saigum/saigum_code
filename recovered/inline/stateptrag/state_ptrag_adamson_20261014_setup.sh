#!/bin/bash
# RECOVERED from transcript 57fb4e23-b414-4d3a-bc01-a19ff04e58aa.jsonl at 2026-10-14T13:17:23.745Z (tool_use toolu_01DH9w92cypVnDdhxTDVYHrF); ran on gnode074 as an inline Bash command. Generates /scratch/saigum_2/runs/state_ptrag_adamson_20261014/setup via setup_canonical_benchmark.py.
R2=/scratch/saigum_2/runs/state_ptrag_adamson_20261014; mkdir -p $R2
cd /scratch/finish/2_state_ptrag_adamson_de && /home2/saigum/envs/gts/bin/python code/PT-RAG_ICLR/scripts/setup_canonical_benchmark.py \
  --canonical-splits /scratch/finish/2_state_ptrag_adamson_de/splits \
  --output-root $R2/setup \
  --dataset-path adamson=/scratch/finish/2_state_ptrag_adamson_de/data/adamson/perturb_processed_embeddings.h5ad \
  --datasets adamson --folds 0 1 2 3 4 2>&1 | tail -15; ls -R $R2/setup | head; /home2/saigum/envs/gts/bin/python -c "
import json;m=json.load(open('$R2/setup/manifest.json'))
for t in m['tasks']:
    sp=json.load(open('/scratch/finish/2_state_ptrag_adamson_de/splits/adamson/fold_%d.json'%t['fold']))
    print(t['fold'],len(t.get('val_conditions',[])),len(t.get('test_conditions',[])), {k:len(v) for k,v in sp.items() if isinstance(v,list)})"
