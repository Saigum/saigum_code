#!/bin/bash
# RECOVERED from transcript 03a0c672-5b10-4e09-9985-8d32a9784ae4.jsonl at 2026-10-12T04:21:28.726Z (tool_use toolu_01NLazipLrjsHmQEm9KmPtZx); ran as an inline Bash command. gnode071. Applies MMD->'--' edit to replace_state_replogle.py, restores backup, reruns (this is the final State K562/RPE1 column write).
cd /scratch/saigum/DistributedscNOT/benchmark_runs/missing_metrics_inference_20261010; python3 - <<'EOF'
p="scripts/replace_state_replogle.py"; s=open(p).read()
s=s.replace('''run (pvalue_skipped) and is set to "--".''','''run (pvalue_skipped) and is set to "--". MMD is also set to "--": the retrain computes it over
all cells, and the sample-size-biased MMD estimator is not comparable with the bounded-sample
MMD of the other columns (W2/EMD/Sinkhorn/sliced W agree across the two protocols).''')
s=s.replace('''        if label == "Average $p$-value":''','''        if label in ("Average $p$-value", "MMD"):''')
open(p,"w").write(s)
EOF
cp ~/comparison_full.before_state_replogle_20261012.tex ~/comparison_full.tex && source ~/envs/gts/bin/activate && python scripts/replace_state_replogle.py | tail -1 && grep -n "^MMD" ~/comparison_full.tex
