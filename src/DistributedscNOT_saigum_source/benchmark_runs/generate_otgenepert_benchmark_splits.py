from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmark_runs.otgenepert_benchmark_common import (
    DATASET_SPECS,
    build_cv_splits,
    eligible_conditions,
    load_yaml,
    read_json,
    write_json,
)


def write_manifest(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as handle:
        fieldnames = list(rows[0].keys()) if rows else []
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if fieldnames:
            writer.writeheader()
            writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate fixed fivefold condition splits for OTGenePert baseline vs retrieval benchmark tasks.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=sorted(DATASET_SPECS.keys()),
        choices=sorted(DATASET_SPECS.keys()),
        help="Datasets to generate fivefold splits for.",
    )
    parser.add_argument(
        "--output-root",
        default=str(REPO_ROOT / "benchmark_runs" / "retrieval_otgenepert_task_benchmark"),
    )
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument(
        "--force-regenerate",
        action="store_true",
        help="Regenerate split JSONs even if all expected fold files already exist.",
    )
    args = parser.parse_args()

    if args.n_splits != 5:
        raise ValueError("This benchmark uses exactly 5 folds.")

    output_root = Path(args.output_root).resolve()
    manifest_rows: list[dict[str, object]] = []

    for dataset_name in list(dict.fromkeys(args.datasets)):
        spec = DATASET_SPECS[dataset_name]
        dataset_split_dir = output_root / "splits" / dataset_name
        existing_split_paths = [dataset_split_dir / f"fold_{fold_idx}.json" for fold_idx in range(args.n_splits)]
        if not args.force_regenerate and all(path.exists() for path in existing_split_paths):
            for fold_idx, split_path in enumerate(existing_split_paths):
                split_payload = read_json(split_path)
                manifest_rows.append(
                    {
                        "dataset": dataset_name,
                        "fold": fold_idx,
                        "split_json_path": str(split_path),
                        "num_train_conds": len(split_payload["train_conds"]),
                        "num_val_conds": len(split_payload["val_conds"]),
                        "num_test_conds": len(split_payload["test_conds"]),
                        "reused_existing": True,
                    }
                )
            continue

        baseline_template = REPO_ROOT / spec.baseline_config
        baseline_config = load_yaml(baseline_template)
        seed = int(baseline_config.get("seed", 0))
        val_split = float(baseline_config["data"]["splits"]["val"])
        h5ad_path = Path(baseline_config["data"]["h5ad_path"])

        conditions = eligible_conditions(h5ad_path, filter_single_gene_only=spec.filter_single_gene_only)
        folds = build_cv_splits(
            conditions=conditions,
            n_splits=args.n_splits,
            seed=seed,
            val_split=val_split,
        )

        for fold_idx, split_payload in enumerate(folds):
            split_path = output_root / "splits" / dataset_name / f"fold_{fold_idx}.json"
            write_json(split_path, split_payload)
            manifest_rows.append(
                {
                    "dataset": dataset_name,
                    "fold": fold_idx,
                    "split_json_path": str(split_path),
                    "num_train_conds": len(split_payload["train_conds"]),
                    "num_val_conds": len(split_payload["val_conds"]),
                    "num_test_conds": len(split_payload["test_conds"]),
                    "reused_existing": False,
                }
            )

    write_manifest(output_root / "split_manifest.csv", manifest_rows)
    write_json(output_root / "split_manifest.json", manifest_rows)


if __name__ == "__main__":
    main()
