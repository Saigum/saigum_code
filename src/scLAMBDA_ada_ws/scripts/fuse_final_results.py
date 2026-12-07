#!/usr/bin/env python3
"""Collect scLAMBDA log metrics and fuse them with the retrieval result bundles."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import shutil
from collections import OrderedDict
from pathlib import Path
from statistics import mean, pstdev


DEFAULT_SCLAMBDA_ROOT = Path(
    "/scratch/saigum/scLAMBDA/runs/fivefold_fixed_splits/"
    "sclambda_fixed_splits_20260801"
)
DEFAULT_TXPERT_ROOT = Path(
    "/scratch/saigum/DistributedscNOT/"
    "retrieval_family_results_three_datasets_with_txpert_and_metric_pretrain"
)
DEFAULT_GEARS_ROOT = Path("/scratch/saigum/retrieval_gears_otgenepert/replogle_grouped_results")
DEFAULT_OUTPUT_ROOT = Path("/scratch/saigum/final_results")

LOSS_RE = re.compile(r"Epoch\s+(\d+)(?:\/\d+)?\s+complete!\s+\s*Loss:\s*([-+0-9.eE]+)")
VAL_RE = re.compile(r"Validation correlation delta\s+([-+0-9.eE]+)")
ZERO_RE = re.compile(r"zero-filling\s+(\d+)\s+missing gene embeddings(?:.*?e\.g\.\s+(.*))?")


def read_json(path: Path):
    with path.open() as handle:
        return json.load(handle)


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(value, handle, indent=2, sort_keys=False)
        handle.write("\n")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def parse_number(value: str | None):
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return int(number) if number.is_integer() else number


def metric_stats(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    return mean(values), pstdev(values) if len(values) > 1 else 0.0


def parse_sclambda(root: Path) -> tuple[list[dict], list[dict], dict]:
    manifest = read_json(root / "generated_task_manifest.json")
    tasks = manifest if isinstance(manifest, list) else manifest.get("tasks", [])
    status_rows = read_csv(root / "node_local_orchestrator" / "task_status.csv")
    statuses = {(row.get("dataset"), str(row.get("fold"))): row for row in status_rows}
    fold_rows: list[dict] = []
    failures: list[dict] = []

    for task in tasks:
        dataset = task["dataset"]
        fold = str(task["fold"])
        key = (dataset, fold)
        status_row = statuses.get(key, {})
        status = status_row.get("status", "unknown")
        log_path = root / "node_local_orchestrator" / "task_logs" / f"{dataset}_fold_{fold}.log"
        text = log_path.read_text(errors="replace") if log_path.exists() else ""
        losses = LOSS_RE.findall(text)
        validation = VAL_RE.findall(text)
        zero_match = ZERO_RE.search(text)
        output_dir = root / "runs" / dataset / f"fold_{fold}"
        metadata_path = output_dir / "run_metadata.json"
        metadata = read_json(metadata_path) if metadata_path.exists() else {}
        checkpoint = output_dir / "model" / "ckpt.pth"
        completed = bool(checkpoint.exists() and losses and validation and "Finish training." in text)

        if not completed:
            failures.append(
                {
                    "dataset": dataset,
                    "fold": int(fold),
                    "status": status,
                    "log_path": str(log_path),
                    "error_tail": text[-2000:],
                }
            )
            continue

        final_epoch, final_loss = losses[-1]
        zero_count = int(zero_match.group(1)) if zero_match else 0
        split_counts = metadata.get("split_cell_counts", {})
        fold_rows.append(
            OrderedDict(
                [
                    ("dataset", dataset),
                    ("model", "sclambda"),
                    ("fold", int(fold)),
                    ("source_bundle", "sclambda_fixed_splits_20260801"),
                    ("source_path", str(output_dir)),
                    ("task_status", status),
                    ("sclambda/final_epoch", int(final_epoch)),
                    ("sclambda/train_loss_final", float(final_loss)),
                    ("sclambda/val_pearson_delta", float(validation[-1])),
                    ("sclambda/missing_embedding_count", zero_count),
                    ("sclambda/missing_embedding_examples", zero_match.group(2) if zero_match else ""),
                    ("seed", metadata.get("seed", "")),
                    ("epochs", metadata.get("epochs", "")),
                    ("batch_size", metadata.get("batch_size", "")),
                    ("latent_dim", metadata.get("latent_dim", "")),
                    ("hidden_dim", metadata.get("hidden_dim", "")),
                    ("lambda_mi", metadata.get("lambda_mi", "")),
                    ("n_cells", metadata.get("n_cells", "")),
                    ("n_genes", metadata.get("n_genes", "")),
                    ("train_cells", split_counts.get("train", "")),
                    ("val_cells", split_counts.get("val", "")),
                    ("test_cells", split_counts.get("test", "")),
                    ("checkpoint_path", str(checkpoint)),
                    ("log_path", str(log_path)),
                ]
            )
        )

    summary_rows: list[dict] = []
    datasets = sorted({row["dataset"] for row in fold_rows})
    for dataset in datasets:
        rows = [row for row in fold_rows if row["dataset"] == dataset]
        loss_mean, loss_std = metric_stats([row["sclambda/train_loss_final"] for row in rows])
        val_mean, val_std = metric_stats([row["sclambda/val_pearson_delta"] for row in rows])
        missing_mean, missing_std = metric_stats(
            [row["sclambda/missing_embedding_count"] for row in rows]
        )
        summary_rows.append(
            OrderedDict(
                [
                    ("dataset", dataset),
                    ("model", "sclambda"),
                    ("num_completed_folds", len(rows)),
                    ("sclambda/train_loss_final_mean", loss_mean),
                    ("sclambda/train_loss_final_std", loss_std),
                    ("sclambda/val_pearson_delta_mean", val_mean),
                    ("sclambda/val_pearson_delta_std", val_std),
                    ("sclambda/missing_embedding_count_mean", missing_mean),
                    ("sclambda/missing_embedding_count_std", missing_std),
                    ("source_bundle", "sclambda_fixed_splits_20260801"),
                ]
            )
        )
    return fold_rows, summary_rows, {"completed_folds": len(fold_rows), "failures": failures}


def parse_sclambda_history(root: Path) -> list[dict]:
    """Return every loss/validation pair printed by completed training logs."""
    rows: list[dict] = []
    for log_path in sorted((root / "node_local_orchestrator" / "task_logs").glob("*_fold_*.log")):
        match = re.match(r"(.+)_fold_(\d+)\.log$", log_path.name)
        if not match:
            continue
        dataset, fold = match.group(1), int(match.group(2))
        text = log_path.read_text(errors="replace")
        losses = {int(epoch): float(value) for epoch, value in LOSS_RE.findall(text)}
        validations = [float(value) for value in VAL_RE.findall(text)]
        for index, (epoch, loss) in enumerate(sorted(losses.items())):
            rows.append(
                OrderedDict(
                    [
                        ("dataset", dataset),
                        ("model", "sclambda"),
                        ("fold", fold),
                        ("epoch", epoch),
                        ("train_loss", loss),
                        ("val_pearson_delta", validations[index] if index < len(validations) else ""),
                        ("source_log", str(log_path)),
                    ]
                )
            )
    return rows


def add_source_rows(path: Path, source_bundle: str, name: str) -> tuple[list[dict], list[dict]]:
    fold_rows = read_csv(path / "fold_metrics.csv")
    summary_rows = read_csv(path / "summary_metrics.csv")
    for row in fold_rows + summary_rows:
        row.setdefault("source_bundle", source_bundle)
        row.setdefault("source_result_root", str(path))
        row.setdefault("source_table", name)
    return fold_rows, summary_rows


def copy_tree(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, symlinks=True)


def copy_sclambda_artifacts(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for relative in (
        Path("generated_task_manifest.json"),
        Path("node_local_orchestrator/state.json"),
        Path("node_local_orchestrator/task_status.csv"),
    ):
        source = src / relative
        if source.exists():
            target = dst / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    for source in sorted((src / "node_local_orchestrator" / "task_logs").glob("*.log")):
        target = dst / "task_logs" / source.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    for source in sorted((src / "runs").glob("*/fold_*/run_metadata.json")):
        relative = source.relative_to(src)
        target = dst / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sclambda-root", type=Path, default=DEFAULT_SCLAMBDA_ROOT)
    parser.add_argument("--txpert-root", type=Path, default=DEFAULT_TXPERT_ROOT)
    parser.add_argument("--gears-root", type=Path, default=DEFAULT_GEARS_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    args = parser.parse_args()

    sclambda_folds, sclambda_summary, sclambda_status = parse_sclambda(args.sclambda_root)
    sclambda_history = parse_sclambda_history(args.sclambda_root)
    txpert_folds, txpert_summary = add_source_rows(
        args.txpert_root,
        "retrieval_family_results_three_datasets_with_txpert_and_metric_pretrain",
        "txpert_retrieval_family",
    )
    gears_folds, gears_summary = add_source_rows(
        args.gears_root, "retrieval_gears_otgenepert", "gears_otgenepert"
    )

    output = args.output_root
    output.mkdir(parents=True, exist_ok=True)
    copy_tree(args.txpert_root, output / "retrieval_family_results_three_datasets_with_txpert_and_metric_pretrain")
    copy_tree(args.gears_root, output / "retrieval_gears_otgenepert" / "replogle_grouped_results")
    copy_sclambda_artifacts(args.sclambda_root, output / "sclambda_fixed_splits_20260801")

    all_folds = txpert_folds + gears_folds + sclambda_folds
    all_summary = txpert_summary + gears_summary + sclambda_summary
    write_csv(output / "fold_metrics.csv", all_folds)
    write_json(output / "fold_metrics.json", all_folds)
    write_csv(output / "summary_metrics.csv", all_summary)
    write_json(output / "summary_metrics.json", all_summary)
    write_csv(output / "sclambda_metrics.csv", sclambda_folds)
    write_json(output / "sclambda_metrics.json", sclambda_folds)
    write_csv(output / "sclambda_training_history.csv", sclambda_history)
    write_json(output / "sclambda_training_history.json", sclambda_history)

    metric_schema = {
        "description": "Fused result tables. Source rows retain their original metric names; scLAMBDA rows use the sclambda/ namespace.",
        "sclambda_reported_metrics": {
            "sclambda/train_loss_final": "Training loss at the final logged epoch (epoch 50 in completed folds).",
            "sclambda/val_pearson_delta": "Final validation Pearson correlation delta printed by the scLAMBDA training loop; this is not a held-out test metric.",
            "sclambda/missing_embedding_count": "Number of gene embeddings zero-filled before training; diagnostic, not a model score.",
        },
        "sclambda_metadata_fields": [
            "seed", "epochs", "batch_size", "latent_dim", "hidden_dim", "lambda_mi",
            "n_cells", "n_genes", "train_cells", "val_cells", "test_cells",
        ],
        "sclambda_not_reported": [
            "test/mse", "test/de_mse", "test/pseudo_bulked_pcc", "test/pseudo_bulked_delta_pcc",
            "test/wass2_dist", "test/emd_dist", "test/sinkhorn_dist", "test/mmd",
            "test/pearson_delta", "test/fast_retrieval",
        ],
        "source_metric_families": {
            "retrieval_family_results_three_datasets_with_txpert_and_metric_pretrain": "OTGenePert-style test metrics, GEARS metrics, OTGenePert losses, and TxPert metrics for Adamson/Norman/Dixit.",
            "retrieval_gears_otgenepert": "OTGenePert-style test metrics, retrieval/GEARS metadata, and TxPert-native metrics for the two Replogle datasets.",
        },
        "aggregation": "Source summary rows are retained as provided. scLAMBDA summary rows aggregate completed folds with population standard deviation.",
    }
    write_json(output / "metric_schema.json", metric_schema)

    manifest = {
        "output_root": str(output),
        "sources": {
            "sclambda": str(args.sclambda_root),
            "txpert_retrieval_family": str(args.txpert_root),
            "gears_otgenepert": str(args.gears_root),
        },
        "row_counts": {
            "fold_metrics": len(all_folds),
            "summary_metrics": len(all_summary),
            "sclambda_completed_folds": len(sclambda_folds),
            "sclambda_failed_folds": len(sclambda_status["failures"]),
        },
        "sclambda_status": sclambda_status,
        "note": "scLAMBDA checkpoints are not copied; their original paths remain in the tables and metadata. Source result artifacts are copied into this folder.",
    }
    write_json(output / "fusion_manifest.json", manifest)

    readme = """# Fused results

This folder combines the two existing retrieval result bundles with metrics extracted from the completed scLAMBDA fixed-split training logs.

- `fold_metrics.{csv,json}`: all source fold rows plus completed scLAMBDA folds.
- `summary_metrics.{csv,json}`: all source summary rows plus scLAMBDA aggregates.
- `sclambda_metrics.{csv,json}`: scLAMBDA-only fold metrics.
- `sclambda_training_history.{csv,json}`: every loss/validation pair printed at epochs 10, 20, 30, 40, and 50.
- `metric_schema.json`: metric meanings and fields that scLAMBDA did not report.
- `fusion_manifest.json`: source paths, row counts, and failed scLAMBDA tasks.
- `sclambda_fixed_splits_20260801/`: scLAMBDA logs and metadata (checkpoints remain at their original paths).

scLAMBDA reported final training loss and validation Pearson correlation delta. It did not run the downstream held-out evaluation that produces the OTGenePert/GEARS/TxPert `test/*` metrics, so those columns are blank for scLAMBDA rows.
"""
    (output / "README.md").write_text(readme)
    print(json.dumps(manifest["row_counts"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
