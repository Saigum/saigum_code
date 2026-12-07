# C0-TA vs competitors (fold means)

Bold = best per column within a dataset. `–` = not reported. Scope differs by row (see column); see the matched-condition table for an apples-to-apples comparison.

## adamson

| Model | Folds | DE-Δ-PCC ↑ | DE-MSE ↓ | PCC-DE ↑ | DE flip ↓ | MSE ↓ | Δ-PCC ↑ | W2 ↓ | Sinkhorn ↓ | Scope |
|---|---|---|---|---|---|---|---|---|---|---|
| C0-TA (ours) | 5 | 0.824 | 0.130 | 0.971 | 0.100 | 0.0053 | 0.704 | 22.31 | 9763 | measured targets |
| C0 (ours) | 5 | 0.823 | 0.124 | 0.965 | 0.082 | 0.0043 | 0.764 | 22.23 | **9707** | measured targets |
| TAR (ours, provisional) | 5 | **0.921** | **0.072** | **0.982** | **0.052** | **0.0029** | **0.836** | – | – | measured targets, fast harness |
| TxPert | 5 | 0.745 | 0.310 | 0.958 | 0.139 | 0.0100 | 0.655 | 23.91 | 11100 | all held-out (recomputed) |
| scLAMBDA | 5 | 0.847 | 0.137 | 0.958 | – | 0.0043 | 0.731 | **22.01** | 48700 | all held-out (DE recomputed) |
| GEARS | 5 | 0.789 | 0.159 | 0.959 | – | 0.0060 | 0.692 | 29.06 | – | own pipeline |
| OTGenePert | 5 | 0.808 | 0.133 | 0.967 | 0.101 | 0.0040 | 0.757 | 22.29 | 9740 | own pipeline |
| State | 5 | – | – | – | – | 0.0063 | 0.583 | – | – | own pipeline |
| PT-RAG | 5 | – | – | – | – | 0.0042 | 0.691 | – | – | own pipeline |

## replogle_k562_essential

| Model | Folds | DE-Δ-PCC ↑ | DE-MSE ↓ | PCC-DE ↑ | DE flip ↓ | MSE ↓ | Δ-PCC ↑ | W2 ↓ | Sinkhorn ↓ | Scope |
|---|---|---|---|---|---|---|---|---|---|---|
| C0-TA (ours) | 5 | 0.796 | **0.082** | 0.946 | 0.186 | 0.0051 | 0.567 | 29.09 | 9735 | measured targets |
| C0 (ours) | 5 | 0.589 | 0.125 | 0.925 | 0.197 | 0.0053 | 0.553 | 29.10 | 9732 | measured targets |
| TAR (ours, provisional) | 3 | **0.818** | 0.086 | **0.946** | **0.169** | **0.0051** | **0.593** | – | – | measured targets, fast harness |
| TxPert | 5 | 0.642 | 0.114 | 0.931 | 0.206 | 0.0053 | 0.449 | 29.54 | 10100 | all held-out (recomputed) |
| scLAMBDA | 5 | 0.576 | 0.129 | 0.926 | – | 0.0057 | 0.406 | **29.07** | 129000 | all held-out (DE recomputed) |
| OTGenePert | 5 | 0.488 | 0.158 | 0.917 | 0.257 | 0.0059 | 0.468 | 29.16 | **9710** | own pipeline |
| State | 5 | – | – | – | – | 0.0113 | 0.134 | – | – | own pipeline |

## replogle_rpe1_essential

| Model | Folds | DE-Δ-PCC ↑ | DE-MSE ↓ | PCC-DE ↑ | DE flip ↓ | MSE ↓ | Δ-PCC ↑ | W2 ↓ | Sinkhorn ↓ | Scope |
|---|---|---|---|---|---|---|---|---|---|---|
| C0-TA (ours) | 5 | 0.774 | **0.078** | 0.733 | 0.158 | 0.0096 | 0.667 | **27.91** | 9532 | measured targets |
| C0 (ours) | 5 | 0.641 | 0.097 | 0.711 | 0.181 | 0.0097 | 0.655 | 27.92 | 9532 | measured targets |
| TAR (ours, provisional) | 5 | **0.791** | 0.080 | **0.741** | **0.156** | **0.0088** | **0.681** | – | – | measured targets, fast harness |
| TxPert | 5 | 0.682 | 0.105 | 0.729 | 0.184 | 0.0102 | 0.577 | 29.02 | 10300 | all held-out (recomputed) |
| scLAMBDA | 5 | 0.665 | 0.119 | 0.733 | – | 0.0106 | 0.559 | 28.24 | 117000 | all held-out (DE recomputed) |
| OTGenePert | 5 | 0.622 | 0.128 | 0.704 | 0.207 | 0.0109 | 0.623 | 28.07 | **9530** | own pipeline |
| State | 5 | – | – | – | – | 0.0216 | 0.252 | – | – | own pipeline |

