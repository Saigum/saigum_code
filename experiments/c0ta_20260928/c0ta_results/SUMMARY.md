# C0-TA (C0 + target-aligned bank + retrieved self-knockdown) results
mean ± std over available folds (population std). Lower better: mse, de_mse, flips, W2, Sinkhorn.

## c0ta_native_scores

| dataset | folds | pseudo_bulked_delta_pcc_de | de_mse | pseudo_bulked_pcc_de | singflip_percentage_de | mse | pseudo_bulked_delta_pcc | signflip_percentage | wass2_dist | sinkhorn_dist | deg_scored_conditions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| adamson | 5/5 | 0.8241 ± 0.1276 | 0.1298 ± 0.0735 | 0.9712 ± 0.0150 | 0.1002 ± 0.0583 | 0.0053 ± 0.0016 | 0.7041 ± 0.0870 | 0.3236 ± 0.0269 | 22.3087 ± 0.2643 | 9763.2602 ± 83.5382 | 15.0000 ± 1.4142 |
| replogle_k562_essential | 5/5 | 0.7962 ± 0.0288 | 0.0819 ± 0.0043 | 0.9455 ± 0.0041 | 0.1862 ± 0.0201 | 0.0051 ± 0.0004 | 0.5671 ± 0.0212 | 0.3496 ± 0.0078 | 29.0878 ± 0.2124 | 9735.0454 ± 10.7422 | 79.8000 ± 6.6753 |
| replogle_rpe1_essential | 5/5 | 0.7738 ± 0.0333 | 0.0782 ± 0.0067 | 0.7334 ± 0.0290 | 0.1583 ± 0.0112 | 0.0096 ± 0.0005 | 0.6668 ± 0.0072 | 0.3164 ± 0.0012 | 27.9115 ± 0.1552 | 9531.5642 ± 31.1806 | 126.2000 ± 11.5135 |

## c0ta_txpert_convention_rescored

| dataset | folds | pseudo_bulked_delta_pcc_de | de_mse | pseudo_bulked_pcc_de | singflip_percentage_de | mse | pseudo_bulked_delta_pcc | signflip_percentage | wass2_dist | sinkhorn_dist | n_scored_conditions | n_heldout_conditions |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| adamson | 5/5 | 0.8229 ± 0.1296 | 0.1309 ± 0.0747 | 0.9709 ± 0.0153 | 0.0986 ± 0.0555 | 0.0053 ± 0.0016 | 0.7043 ± 0.0888 | 0.3227 ± 0.0275 | 22.3556 ± 0.2586 | 9722.5131 ± 75.5460 | 15.0000 ± 1.4142 | 17.2000 ± 0.4000 |
| replogle_k562_essential | 5/5 | 0.7414 ± 0.0291 | 0.0760 ± 0.0058 | 0.9427 ± 0.0026 | 0.1870 ± 0.0142 | 0.0051 ± 0.0003 | 0.5617 ± 0.0179 | 0.3503 ± 0.0053 | 28.9735 ± 0.1275 | 9667.1968 ± 17.8643 | 213.4000 ± 1.3565 | 218.4000 ± 0.4899 |
| replogle_rpe1_essential | 5/5 | 0.7440 ± 0.0226 | 0.0821 ± 0.0058 | 0.7408 ± 0.0219 | 0.1653 ± 0.0084 | 0.0097 ± 0.0003 | 0.6557 ± 0.0127 | 0.3178 ± 0.0027 | 28.0945 ± 0.0777 | 9456.8154 ± 26.0561 | 301.4000 ± 2.6533 | 308.6000 ± 0.4899 |

## c0_txpert_convention_rescored_reference

| dataset | folds | pseudo_bulked_delta_pcc_de | de_mse | pseudo_bulked_pcc_de | singflip_percentage_de | mse | pseudo_bulked_delta_pcc | signflip_percentage | wass2_dist | sinkhorn_dist | n_scored_conditions | n_heldout_conditions |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| adamson | 5/5 | 0.8259 ± 0.1096 | 0.1242 ± 0.0692 | 0.9654 ± 0.0157 | 0.0799 ± 0.0452 | 0.0043 ± 0.0012 | 0.7648 ± 0.0564 | 0.3041 ± 0.0108 | 22.2709 ± 0.2145 | 9682.8944 ± 112.7369 | 15.0000 ± 1.4142 | 17.2000 ± 0.4000 |
| replogle_k562_essential | 5/5 | 0.6760 ± 0.0256 | 0.0928 ± 0.0057 | 0.9358 ± 0.0030 | 0.1841 ± 0.0155 | 0.0051 ± 0.0003 | 0.5616 ± 0.0155 | 0.3483 ± 0.0040 | 28.9767 ± 0.1286 | 9662.1887 ± 10.5595 | 213.4000 ± 1.3565 | 218.4000 ± 0.4899 |
| replogle_rpe1_essential | 5/5 | 0.6796 ± 0.0248 | 0.0935 ± 0.0112 | 0.7289 ± 0.0210 | 0.1770 ± 0.0096 | 0.0099 ± 0.0006 | 0.6462 ± 0.0182 | 0.3208 ± 0.0060 | 28.1125 ± 0.1268 | 9462.5253 ± 40.0852 | 301.4000 ± 2.6533 | 308.6000 ± 0.4899 |
