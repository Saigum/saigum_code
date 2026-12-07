#!/usr/bin/env python3
"""Compare ranked DEG lists used by datasets.py with stored DEG label lists."""

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd


def main() -> None:
    rows = []
    for path in sorted(Path("datasets").rglob("*.h5ad")):
        dataset = path.parent.parent.name
        print(f"[{dataset}] reading", flush=True)
        a = ad.read_h5ad(path, backed="r")
        cov = a.uns["rank_genes_groups_cov_all"]
        condition_names = a.obs["condition_name"].astype(str)
        conditions = a.obs["condition"].astype(str)
        for condition in pd.unique(conditions):
            if condition.lower() == "ctrl":
                continue
            condition_name = condition_names.loc[conditions.eq(condition)].iloc[0]
            computed = np.asarray(cov[condition_name]).astype(str)[:20]
            row = {
                "dataset": dataset,
                "condition": condition,
                "condition_name": condition_name,
                "n_computed": len(computed),
            }
            for label_name in ("top_non_dropout_de_20", "top_non_zero_de_20"):
                label = np.asarray(a.uns[label_name][condition_name]).astype(str)[:20]
                intersection = len(set(computed) & set(label))
                row[f"{label_name}_exact"] = bool(np.array_equal(computed, label))
                row[f"{label_name}_matches"] = intersection
                row[f"{label_name}_match_rate"] = intersection / len(computed) if len(computed) else np.nan
            rows.append(row)
        if getattr(a, "isbacked", False):
            a.file.close()

    per_perturbation = pd.DataFrame(rows)
    out = Path("analysis/deg_label_agreement")
    out.mkdir(parents=True, exist_ok=True)
    per_perturbation.to_csv(out / "per_perturbation.csv", index=False)

    summaries = []
    for dataset, group in per_perturbation.groupby("dataset", sort=False):
        row = {"dataset": dataset, "n_perturbations": len(group)}
        for label_name in ("top_non_dropout_de_20", "top_non_zero_de_20"):
            exact = group[f"{label_name}_exact"]
            rates = group[f"{label_name}_match_rate"]
            mismatches = ~exact
            row[f"{label_name}_exact_count"] = int(exact.sum())
            row[f"{label_name}_exact_rate"] = 100 * exact.mean()
            row[f"{label_name}_mean_match_rate_all"] = 100 * rates.mean()
            row[f"{label_name}_mismatch_count"] = int(mismatches.sum())
            row[f"{label_name}_mean_match_rate_mismatches"] = (
                100 * rates[mismatches].mean() if mismatches.any() else np.nan
            )
        summaries.append(row)
    pd.DataFrame(summaries).to_csv(out / "dataset_summary.csv", index=False)
    print(pd.DataFrame(summaries).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
