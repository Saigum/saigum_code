#!/usr/bin/env python3
# RECOVERED from transcript /home2/saigum/.claude/projects/-scratch-saigum-DistributedscNOT/03a0c672-5b10-4e09-9985-8d32a9784ae4/subagents/agent-ac84fd1b4ce655b2d.jsonl at 2026-10-10T11:39:04.325Z; original path /scratch/saigum/DistributedscNOT/benchmark_runs/sclambda_inference_20261010/scripts/aggregate.py on gnode071; history replayed in order: Write@2026-10-10T11:39:04.325Z; may differ from final version if later edited outside the transcripts. 
"""Aggregate per-fold scLAMBDA inference metrics and compare to existing results."""
import csv
import json
from pathlib import Path

import numpy as np

R = Path("/scratch/saigum/DistributedscNOT/benchmark_runs/sclambda_inference_20261010")
DATASETS = ("adamson", "replogle_k562_essential", "replogle_rpe1_essential")
NEW = ["signflip_de", "deg_overlap", "deg_accuracy", "deg_precision", "deg_recall", "deg_f1", "deg_jaccard"]
OTHER = ["mse", "de_mse", "pcc", "pcc_de", "delta_pcc", "delta_pcc_de", "delta_pcc_mean", "delta_pcc_mean_de",
         "signflip", "deg_scored_conditions"]
# (our key, existing key in ~/sclambda_results.json fold metrics)
CHECK = [("mse", "test/mse"), ("pcc", "test/pseudo_bulked_pcc"), ("delta_pcc", "test/pseudo_bulked_delta_pcc"),
         ("delta_pcc_mean", "test/pseudo_bulked_delta_pcc"), ("signflip", "test/signflip_percentage"),
         ("n_test_conditions_scored", "test/n_test_conditions")]
CHECK_DE = [("de_mse", "test/de_mse"), ("pcc_de", "test/pseudo_bulked_pcc_de"),
            ("delta_pcc_de", "test/pseudo_bulked_delta_pcc_de"), ("delta_pcc_mean_de", "test/pseudo_bulked_delta_pcc_de"),
            ("n_test_conditions_scored", "test/n_de_scored_conditions")]


def get(m, k):
    if k in m:
        return m[k]
    return m.get(f"test/{k}")


def main():
    old = json.loads((Path.home() / "sclambda_results.json").read_text())["datasets"]
    old_de = {(r["dataset"], int(r["fold"])): r
              for r in json.loads((Path.home() / "sclambda_de_metrics.json").read_text())["records"]}
    fold_rows, summary, checks = [], {}, []
    for ds in DATASETS:
        per = {}
        for k in range(5):
            p = R / "out" / ds / f"fold_{k}" / "metrics.json"
            if not p.exists():
                continue
            m = json.loads(p.read_text())
            row = {"dataset": ds, "fold": k, "n_test_conditions_scored": m["n_test_conditions_scored"]}
            row.update({key: get(m, key) for key in NEW + OTHER})
            fold_rows.append(row)
            per[k] = row
            om = next(f["metrics"] for f in old[ds]["folds"] if int(f["fold"]) == k)
            od = old_de[(ds, k)]
            for ours, theirs in CHECK:
                checks.append({"dataset": ds, "fold": k, "metric": ours, "rerun": row.get(ours) if ours in row else get(m, ours),
                               "existing": om.get(theirs), "source": "sclambda_results.json:" + theirs})
            for ours, theirs in CHECK_DE:
                checks.append({"dataset": ds, "fold": k, "metric": ours, "rerun": row.get(ours),
                               "existing": od.get(theirs), "source": "sclambda_de_metrics.json:" + theirs})
        if per:
            summary[ds] = {"n_folds": len(per), "folds": sorted(per)}
            for key in NEW + OTHER:
                vals = np.array([per[k][key] for k in sorted(per)], dtype=float)
                summary[ds][key] = {"mean": float(np.mean(vals)), "sd_np_std": float(np.std(vals)),
                                    "per_fold": vals.tolist()}
    for c in checks:
        try:
            c["abs_diff"] = abs(float(c["rerun"]) - float(c["existing"]))
            c["rel_diff"] = c["abs_diff"] / max(abs(float(c["existing"])), 1e-12)
        except (TypeError, ValueError):
            c["abs_diff"] = c["rel_diff"] = None
    (R / "out" / "summary.json").write_text(json.dumps({"summary": summary, "reproduction_checks": checks}, indent=2))
    with (R / "out" / "fold_metrics.csv").open("w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(fold_rows[0]))
        w.writeheader()
        w.writerows(fold_rows)
    with (R / "out" / "reproduction_checks.csv").open("w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(checks[0]))
        w.writeheader()
        w.writerows(checks)
    for ds, s in summary.items():
        print(f"\n== {ds} ({s['n_folds']} folds)")
        for key in NEW + OTHER:
            v = s[key]
            print(f"  {key:22s} {v['mean']:.4f} ± {v['sd_np_std']:.4f}   folds: " + " ".join(f"{x:.4f}" for x in v["per_fold"]))
    print("\nReproduction (max rel diff per dataset/metric):")
    agg = {}
    for c in checks:
        if c["rel_diff"] is not None:
            key = (c["dataset"], c["metric"], c["source"])
            agg[key] = max(agg.get(key, 0.0), c["rel_diff"])
    for key, v in agg.items():
        print(f"  {key[0]:25s} {key[1]:20s} vs {key[2]:50s} max_rel_diff={v:.2e}")


if __name__ == "__main__":
    main()
