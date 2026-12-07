# RECOVERED from transcript 03a0c672-5b10-4e09-9985-8d32a9784ae4.jsonl at 2026-10-12T04:22:17.745Z (tool_use toolu_017Ar3auYVBxnkDeKMinHACA); ran as an inline Bash command. gnode071. Copies tex to ~/updated_comparison_full.tex and adds state_replogle_retrain_20261012 block to ~/updated_new_cells.json.
# Original shell wrapper:
#   cd /scratch/saigum/DistributedscNOT/benchmark_runs/missing_metrics_inference_20261010; cmp -s out/new_cells.json ~/updated_new_cells.json && echo new_cells_same_as_out
#   cp ~/comparison_full.tex ~/updated_comparison_full.tex
#   cp /scratch/saigum/DistributedscNOT/incomplete_metric_triples.md ~/updated_incomplete_metric_triples.md
#   python3 - <<'EOF'
#   <python body below>
#   
#   EOF
#   ls -la ~/updated_*

import json
from pathlib import Path
p=Path.home()/"updated_new_cells.json"; d=json.load(open(p))
st=json.load(open("out/state_replogle_cells.json"))
import numpy as np
summ={ds:{k:{"per_fold":v,"mean":float(np.mean(v)),"std":float(np.std(v))} for k,v in m.items()} for ds,m in st["per_fold"].items()}
d["state_replogle_retrain_20261012"]={
 "note":"Whole State column of the K562/RPE1 tables replaced with the 2026-10-11 retrain (canonical five-fold splits, 6000 steps, compute_ptrag_metrics.py: top-20 rank_genes_groups_cov_all DE, mean-based DEG, exact all-cell W2/EMD). Average p-value and MMD shown as '--'. std is np.std (population).",
 "source":st["source"],"script":"scripts/replace_state_replogle.py","replaced_cells":st["replaced"],"summary":summ}
json.dump(d,open(p,"w"),indent=1)
