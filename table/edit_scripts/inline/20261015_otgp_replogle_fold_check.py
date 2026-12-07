# RECOVERED inline code from transcript /home2/saigum/.claude/projects/-scratch-finish/57fb4e23-b414-4d3a-bc01-a19ff04e58aa.jsonl
# tool_use id toolu_01EvC4SyxQM8CYvGehHjqmcu at 2026-10-15T03:55:01.484Z (UTC); ran on gnode074 unless noted
# Purpose: Inspect OTGenePert Replogle retrain per-fold metrics before table edit
# Full original Bash command (shell context) is reproduced below as comments; the python heredoc body follows.
#
# | /home2/saigum/envs/gts/bin/python - <<'EOF'
# |    [python body below]
# | EOF
# | grep -nE "^(MSE|DE MSE|PCC|DE PCC|W2|DEG F1|DEG overlap|Test conditions)" ~/updated_comparison_full.tex | sed -n 1,40p | awk -F'&' '{print NR": "$1" | OTGP:"$NF}' | head -30

import json
R="/scratch/saigum_2/runs/otgenepert_replogle_20261014/infer/otgenepert"
for ds in ["replogle_k562_essential","replogle_rpe1_essential"]:
  for k in range(5):
    t=json.load(open(f"{R}/{ds}/fold_{k}/txpert_convention_metrics.json")); d=json.load(open(f"{R}/{ds}/fold_{k}/deg_mean_based.json"))
    print(ds[9:13],k,"held",t["test/n_heldout_conditions"],"scored",t["test/n_scored_conditions"],"deg_n",d["n_conditions"],
      "| mse %.4f de %.4f | pcc %.4f de %.4f | dpcc %.4f de %.4f | flip %.4f de %.4f | w2 %.2f | deg f1 %.4f ov %.4f jac %.4f"%(
      t["test/mse"],t["test/de_mse"],t["test/pseudo_bulked_pcc"],t["test/pseudo_bulked_pcc_de"],t["test/pseudo_bulked_delta_pcc"],
      t["test/pseudo_bulked_delta_pcc_de"],t["test/signflip_percentage"],t["test/singflip_percentage_de"],t["test/wass2_dist"],
      d.get("f1",d.get("deg_f1",float('nan'))),d.get("overlap",d.get("deg_overlap",float('nan'))),d.get("jaccard",d.get("deg_jaccard",float('nan')))),
      d["split"].split("/")[-2:], "DE==GLOBAL!" if t["test/de_mse"]==t["test/mse"] else "")
print(sorted(k for k in d if k!="per_condition"))

# ---- recorded output (truncated) ----
# > k562 0 held 219 scored 213 deg_n 213 | mse 0.0059 de 0.1341 | pcc 0.9894 de 0.9276 | dpcc 0.4566 de 0.5511 | flip 0.3783 de 0.2695 | w2 28.99 | deg f1 nan ov nan jac nan ['replogle_k562_essential', 'fold_0.json'] 
# > k562 1 held 219 scored 215 deg_n 215 | mse 0.0059 de 0.1465 | pcc 0.9893 de 0.9189 | dpcc 0.4510 de 0.5373 | flip 0.3860 de 0.2540 | w2 29.19 | deg f1 nan ov nan jac nan ['replogle_k562_essential', 'fold_1.json'] 
# > k562 2 held 218 scored 212 deg_n 212 | mse 0.0062 de 0.1217 | pcc 0.9888 de 0.9261 | dpcc 0.5004 de 0.6256 | flip 0.3656 de 0.2396 | w2 29.16 | deg f1 nan ov nan jac nan ['replogle_k562_essential', 'fold_2.json'] 
# > k562 3 held 218 scored 212 deg_n 212 | mse 0.0060 de 0.1156 | pcc 0.9892 de 0.9278 | dpcc 0.4453 de 0.5505 | flip 0.3865 de 0.2755 | w2 28.92 | deg f1 nan ov nan jac nan ['replogle_k562_essential', 'fold_3.json'] 
# > k562 4 held 218 scored 215 deg_n 215 | mse 0.0054 de 0.1270 | pcc 0.9903 de 0.9322 | dpcc 0.4745 de 0.5340 | flip 0.3710 de 0.2702 | w2 28.94 | deg f1 nan ov nan jac nan ['replogle_k562_essential', 'fold_4.json'] 
# > rpe1 0 held 309 scored 300 deg_n 300 | mse 0.0115 de 0.1169 | pcc 0.9767 de 0.7101 | dpcc 0.6334 de 0.6157 | flip 0.3321 de 0.2097 | w2 28.26 | deg f1 nan ov nan jac nan ['replogle_rpe1_essential', 'fold_0.json'] 
# > rpe1 1 held 309 scored 304 deg_n 304 | mse 0.0105 de 0.1191 | pcc 0.9790 de 0.7630 | dpcc 0.5970 de 0.5903 | flip 0.3459 de 0.2069 | w2 28.09 | deg f1 nan ov nan jac nan ['replogle_rpe1_essential', 'fold_1.json'] 
# > rpe1 2 held 309 scored 304 deg_n 304 | mse 0.0113 de 0.1289 | pcc 0.9774 de 0.7114 | dpcc 0.5799 de 0.6390 | flip 0.3471 de 0.2143 | w2 28.27 | deg f1 nan ov nan jac nan ['replogle_rpe1_essential', 'fold_2.json'] 
# > rpe1 3 held 308 scored 302 deg_n 302 | mse 0.0111 de 0.1197 | pcc 0.9778 de 0.6984 | dpcc 0.6091 de 0.6368 | flip 0.3376 de 0.2108 | w2 28.34 | deg f1 nan ov nan jac nan ['replogle_rpe1_essential', 'fold_3.json'] 
# > rpe1 4 held 308 scored 297 deg_n 297 | mse 0.0112 de 0.1194 | pcc 0.9778 de 0.7214 | dpcc 0.6024 de 0.6661 | flip 0.3451 de 0.2025 | w2 28.21 | deg f1 nan ov nan jac nan ['replogle_rpe1_essential', 'fold_4.json'] 
# > ['checkpoint', 'feature_space', 'h5ad', 'n_conditions', 'n_control_cells', 'scope', 'split', 'test/deg_accuracy', 'test/deg_f1', 'test/deg_jaccard', 'test/deg_method', 'test/deg_overlap', 'test/deg_precision', 'test/deg_predicted_count', 'test/deg_recall', 'test/deg_scored_conditions', 'test/deg_true_count']
# > 1: 20:MSE $\downarrow$  | OTGP: $0.0040\pm0.0016$ \\
# > 2: 21:DE MSE $\downarrow$  | OTGP: $0.133\pm0.056$ \\
# > 3: 23:PCC $\uparrow$  | OTGP: $0.994\pm0.0024$ \\
# > 4: 24:DE PCC $\uparrow$  | OTGP: $0.967\pm0.011$ \\
# > 5: 36:DEG overlap $\uparrow$  | OTGP: $8.02\pm1.93$ \\
# > 6: 40:DEG F1 $\uparrow$  | OTGP: $0.401\pm0.097$ \\
# > 7: 62:MSE $\downarrow$  | OTGP: $0.0059\pm0.0006$ \\
# > 8: 63:DE MSE $\downarrow$  | OTGP: $0.158\pm0.0082$ \\
# > 9: 65:PCC $\uparrow$  | OTGP: $0.989\pm0.0011$ \\
# > 10: 66:DE PCC $\uparrow$  | OTGP: $0.917\pm0.0033$ \\
# > 11: 78:DEG overlap $\uparrow$  | OTGP: -- \\
# > 12: 82:DEG F1 $\uparrow$  | OTGP: -- \\
# > 13: 104:MSE $\downarrow$  | OTGP: $0.011\pm0.0008$ \\
# > 14: 105:DE MSE $\downarrow$  | OTGP: $0.128\pm0.0088$ \\
# > 15: 107:PCC $\uparrow$  | OTGP: $0.978\pm0.0017$ \\
# > 16: 108:DE PCC $\uparrow$  | OTGP: $0.703\pm0.032$ \\
# > 17: 120:DEG overlap $\uparrow$  | OTGP: -- \\
# > 18: 124:DEG F1 $\uparrow$  | OTGP: -- \\
# > 19: 145:Test conditions per fold  | OTGP: 19--21 \\
# > 20: 148:MSE $\downarrow$  | OTGP: $0.0030\pm0.0008$ \\
# > 21: 149:DE MSE $\downarrow$  | OTGP: $0.218\pm0.046$ \\
# > 22: 151:PCC $\uparrow$  | OTGP: $0.992\pm0.0019$ \\
# > 23: 152:DE PCC $\uparrow$  | OTGP: $0.894\pm0.042$ \\
# > 24: 164:DEG overlap $\uparrow$  | OTGP: $3.93\pm0.552$ \\
# > 25: 168:DEG F1 $\uparrow$  | OTGP: $0.196\pm0.028$ \\
