#!/usr/bin/env python3
# RECOVERED from codex transcript /home2/saigum/.codex/sessions/2026/09/07/rollout-2026-09-07T15-48-57-01a07b60-d0ee-7cc0-b70f-ae74be5f096d.jsonl ; original path /scratch/saigum/scLAMBDA/scripts/collect_sclambda_de_metrics.py (gnode071/gnode075 /scratch/saigum); replayed patches: add@2026-09-13T17:10:20
"""Collect per-fold scLAMBDA DE metrics into one JSON file."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean


DE_METRICS = (
    "test/de_mse",
    "test/pseudo_bulked_pcc_de",
    "test/pseudo_bulked_delta_pcc_de",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--evaluation-root",
        type=Path,
        default=Path(
            "/scratch/saigum/scLAMBDA/runs/fivefold_fixed_splits/"
            "sclambda_fixed_splits_20260907/evaluation"
        ),
    )
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output = args.output or args.evaluation_root / "de_metrics_collected.json"
    records = []
    for path in sorted((args.evaluation_root / "runs").glob("*/fold_*/sclambda_test_metrics.json")):
        with path.open() as handle:
            metrics = json.load(handle)
        record = {
            "dataset": metrics.get("dataset", path.parent.parent.name),
            "fold": int(metrics.get("fold", path.parent.name.removeprefix("fold_"))),
            "metrics_path": str(path),
            "de_metrics_recomputed": bool(metrics.get("test/de_metrics_recomputed", False)),
            "test/n_de_scored_conditions": metrics.get("test/n_de_scored_conditions"),
            "test/de_gene_count": metrics.get("test/de_gene_count"),
        }
        record.update({metric: metrics.get(metric) for metric in DE_METRICS})
        record["de_metrics_status"] = (
            "recomputed" if record["de_metrics_recomputed"] else "existing_unverified_values"
        )
        records.append(record)

    records.sort(key=lambda row: (row["dataset"], row["fold"]))
    grouped = defaultdict(list)
    for record in records:
        grouped[record["dataset"]].append(record)
    summaries = []
    for dataset, rows in sorted(grouped.items()):
        summary = {
            "dataset": dataset,
            "num_folds": len(rows),
            "num_recomputed_folds": sum(row["de_metrics_recomputed"] for row in rows),
        }
        for metric in DE_METRICS:
            values = [row[metric] for row in rows if isinstance(row[metric], (int, float))]
            if values:
                summary[f"{metric}_mean"] = mean(values)
        summaries.append(summary)

    payload = {
        "metrics": list(DE_METRICS),
        "evaluation_root": str(args.evaluation_root),
        "num_records": len(records),
        "num_recomputed_records": sum(row["de_metrics_recomputed"] for row in records),
        "records": records,
        "dataset_summaries": summaries,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    with temporary.open("w") as handle:
        json.dump(payload, handle, indent=2, allow_nan=True)
        handle.write("\n")
    temporary.replace(output)
    print(json.dumps({
        "output": str(output),
        "num_records": len(records),
        "num_recomputed_records": payload["num_recomputed_records"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
