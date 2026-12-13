# Target-Aligned Retrieval for single-cell perturbation prediction

How much can a single-cell screen tell us about the response to a gene perturbation it never tested?

We built **Target-Aligned Retrieval (TAR)** to predict how mean gene expression changes when we perturb a new gene in the same cellular background. TAR combines responses to related perturbations and estimates the direct effect on the new target separately.

With **at most 10 fitted parameters** per fold, TAR achieved the highest mean correlation between predicted and measured expression changes (ΔPCC) in all four benchmark tables. It also ranked first on each dataset when we restricted the comparison to the 20 reference differentially expressed genes per perturbation.

[Model code](experiments/tar_fast_retrieval_lab_20260928/tar.py) · [Full results](table/updated_comparison_full.tex) · [Benchmark guide](docs/benchmark.md)

## How target alignment works

If genes A and B belong to the same pathway, knocking down A might tell us how other genes will respond when we knock down B. Copying the whole profile would also copy the drop in A's own expression.

TAR sets that direct effect aside by replacing the change at A with A's average change when other genes were perturbed. It repeats this step for each training target to build a bank of reference responses.

To predict the response to B, TAR combines several measures of gene similarity and uses entmax to assign sparse weights to the reference profiles. Those weights determine both the average response and how much each reference's direct effect contributes to the estimate for B. If the screen measures B's expression, TAR replaces the prediction for B with that estimate.

![TAR combines training responses using sparse retrieval weights, sets the new target's entry and adds the control mean to predict mean expression.](docs/tar-workflow.png)

The full model fits seven similarity weights, a temperature, a response amplitude and a target scale. K562 uses six similarity sources and nine fitted parameters. The response bank and fixed gene embeddings are inputs to the model.

## Results on held-out perturbations

For each perturbation, we compare predicted and observed changes from control across genes using Pearson correlation (ΔPCC). We then average over perturbations. DE ΔPCC measures the same agreement on the 20 reference differentially expressed genes.

| Dataset | TAR ΔPCC | Next highest ΔPCC | TAR DE ΔPCC |
| --- | ---: | ---: | ---: |
| Adamson | **0.837 ± 0.052** | 0.757 (OTGenePert) | 0.921 ± 0.063 |
| Replogle K562 | **0.577 ± 0.011** | 0.562 (C0-TA) | 0.759 ± 0.021 |
| Replogle RPE1 | **0.667 ± 0.015** | 0.657 (Entmax + retrieval pretraining) | 0.755 ± 0.020 |
| Norman, single gene | **0.509 ± 0.047** | 0.467 (TxPert) | 0.600 ± 0.089 |

TAR scores show the mean ± population standard deviation across five folds. Each method uses its reported set of test conditions. TAR follows the TxPert evaluation convention on Adamson and Replogle and uses the [native evaluation with 0.3 shrinkage](experiments/tar_fast_retrieval_lab_20260928/final_eval/tar_base__shrink0.3/test/) on Norman.

On Adamson, we [matched TAR and TxPert by fold and perturbation](experiments/tar_fast_retrieval_lab_20260928/preds/tar_base/adamson_vs_txpert_percond.csv). Across 72 matched pairs, mean ΔPCC was **0.833 for TAR and 0.665 for TxPert**, with each fold weighted equally.

## Which similarities matter most?

A different source led on each screen when we averaged the [fitted weights](table/results_json/updated_tar_results.json) across five folds. On RPE1, TAR gave more than half the weight to STRING protein associations (54.7%). Gene Ontology led on Adamson (34.3%) and language model embeddings on K562 (41.9%). On Norman, TAR gave the most weight to how similarly genes responded across training perturbations (27.8%).

## Recompute the four TAR scores

Run this from the repository root with Python 3. It reads the saved fold results using only the standard library.

```bash
python3 - <<'PY'
import json
from pathlib import Path
from statistics import mean, pstdev

lab = Path("experiments/tar_fast_retrieval_lab_20260928")
for dataset in ("adamson", "replogle_k562_essential", "replogle_rpe1_essential", "norman"):
    scores = []
    for fold in range(5):
        name = f"{dataset}_fold{fold}.json"
        if dataset == "norman":
            path = lab / "final_eval/tar_base__shrink0.3/test" / name
            score = json.loads(path.read_text())["test/pseudo_bulked_delta_pcc"]
        else:
            path = lab / "preds/tar_base" / name
            score = json.loads(path.read_text())["test_all"]["dpcc"]
        scores.append(score)
    print(f"{dataset:26} {mean(scores):.3f} ± {pstdev(scores):.3f}")
PY
```

## Explore the repository

| To explore | Start here |
| --- | --- |
| How TAR selects and combines references | [Similarity functions](experiments/tar_fast_retrieval_lab_20260928/methods.py) and [model](experiments/tar_fast_retrieval_lab_20260928/tar.py) |
| What TAR learned in a particular fold | [Fitting code](experiments/tar_fast_retrieval_lab_20260928/run_tar.py) and [20 fold summaries](experiments/tar_fast_retrieval_lab_20260928/preds/tar_base/) |
| How the nine methods were evaluated | [Column guide](docs/benchmark.md#from-each-column-to-the-code) and [225 configuration records](configs/INDEX.tsv) |
| How to trace a score back to a run | [Adamson reproduction](smoke_tests/tar/RESULT.md) and [file provenance](provenance/PROVENANCE.tsv) |
