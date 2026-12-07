#!/usr/bin/env python3
"""Compare an entmax benchmark run with non-retrieval final-result models."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REFERENCE = REPO_ROOT / "final_resultset" / "summary_metrics.csv"
NON_RETRIEVAL_MODELS = {"baseline", "gears", "sclambda", "txpert", "txpert_native"}
METRICS = {
    "test/pseudo_bulked_pcc_mean": True,
    "test/pseudo_bulked_pcc_de_mean": True,
    "test/pseudo_bulked_delta_pcc_mean": True,
    "test/pseudo_bulked_delta_pcc_de_mean": True,
    "test/mse_mean": False,
    "test/de_mse_mean": False,
    "test/wass2_dist_mean": False,
    "test/emd_dist_mean": False,
    "test/sinkhorn_dist_mean": False,
    "test/sliced_wasserstein_dist_mean": False,
    "test/mmd_mean": False,
    "test/signflip_percentage_mean": False,
    "test/singflip_percentage_de_mean": False,
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def numeric(value: Any) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def metric_value(row: dict[str, str], metric: str) -> float | None:
    value = numeric(row.get(metric))
    # Several legacy result rows encode unavailable DE-only metrics as zero.
    # Treat those sentinels as missing rather than impossible perfect scores.
    if value == 0.0 and (
        "/de_" in metric or "_de_" in metric or metric.endswith("_de_mean")
    ):
        return None
    return value


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entmax-summary", type=Path, required=True)
    parser.add_argument("--reference-summary", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--model", default="retrieval_composed_delta_entmax")
    args = parser.parse_args()

    entmax_path = args.entmax_summary.resolve()
    reference_path = args.reference_summary.resolve()
    output_dir = (args.output_dir or entmax_path.parent).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    proposed_rows = {
        row["dataset"]: row
        for row in read_csv(entmax_path)
        if row.get("model") == args.model
    }
    reference_rows = [
        row for row in read_csv(reference_path) if row.get("model") in NON_RETRIEVAL_MODELS
    ]

    comparisons: list[dict[str, Any]] = []
    for dataset, proposed in sorted(proposed_rows.items()):
        dataset_references = [row for row in reference_rows if row.get("dataset") == dataset]
        for metric, higher_is_better in METRICS.items():
            proposed_value = metric_value(proposed, metric)
            candidates = [
                (row["model"], value)
                for row in dataset_references
                if (value := metric_value(row, metric)) is not None
            ]
            if proposed_value is None or not candidates:
                continue
            best_model, best_value = (
                max(candidates, key=lambda item: item[1])
                if higher_is_better
                else min(candidates, key=lambda item: item[1])
            )
            directional_margin = (
                proposed_value - best_value if higher_is_better else best_value - proposed_value
            )
            tolerance = 1e-12
            status = (
                "win"
                if directional_margin > tolerance
                else "tie"
                if abs(directional_margin) <= tolerance
                else "loss"
            )
            comparisons.append(
                {
                    "dataset": dataset,
                    "metric": metric,
                    "higher_is_better": higher_is_better,
                    "entmax_value": proposed_value,
                    "best_nonretrieval_model": best_model,
                    "best_nonretrieval_value": best_value,
                    "directional_margin": directional_margin,
                    "status": status,
                    "num_nonretrieval_models_with_metric": len(candidates),
                }
            )

    status_counts = {
        status: sum(row["status"] == status for row in comparisons)
        for status in ("win", "tie", "loss")
    }
    datasets = sorted(proposed_rows)
    dataset_status = {
        dataset: {
            status: sum(
                row["dataset"] == dataset and row["status"] == status
                for row in comparisons
            )
            for status in ("win", "tie", "loss")
        }
        for dataset in datasets
    }
    payload = {
        "model": args.model,
        "entmax_summary": str(entmax_path),
        "reference_summary": str(reference_path),
        "nonretrieval_models": sorted(NON_RETRIEVAL_MODELS),
        "status_counts": status_counts,
        "dataset_status": dataset_status,
        "beats_best_nonretrieval_on_every_comparable_metric": bool(comparisons)
        and status_counts["loss"] == 0,
        "comparisons": comparisons,
    }

    write_csv(output_dir / "entmax_vs_nonretrieval.csv", comparisons)
    with (output_dir / "entmax_vs_nonretrieval.json").open("w") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")

    lines = [
        "# Entmax versus non-retrieval models",
        "",
        f"Compared `{args.model}` against the best available non-retrieval result for each metric.",
        "",
        f"Overall: {status_counts['win']} wins, {status_counts['tie']} ties, {status_counts['loss']} losses.",
        "",
        "| Dataset | Wins | Ties | Losses |",
        "|---|---:|---:|---:|",
    ]
    for dataset in datasets:
        counts = dataset_status[dataset]
        lines.append(
            f"| {dataset} | {counts['win']} | {counts['tie']} | {counts['loss']} |"
        )
    lines.extend(["", "## Metrics not yet won", ""])
    losses = [row for row in comparisons if row["status"] == "loss"]
    if losses:
        for row in losses:
            lines.append(
                f"- {row['dataset']} / `{row['metric']}`: entmax={row['entmax_value']:.6g}; "
                f"best={row['best_nonretrieval_value']:.6g} ({row['best_nonretrieval_model']})."
            )
    else:
        lines.append("No losses on metrics shared with the reference table.")
    (output_dir / "entmax_vs_nonretrieval.md").write_text("\n".join(lines) + "\n")

    print(
        f"Compared {len(comparisons)} dataset/metric pairs: "
        f"wins={status_counts['win']} ties={status_counts['tie']} losses={status_counts['loss']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
