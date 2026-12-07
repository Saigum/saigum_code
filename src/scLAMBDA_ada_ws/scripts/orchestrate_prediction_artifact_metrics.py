#!/usr/bin/env python3
"""Evaluate all compatible prediction artifacts serially and merge their metrics."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction-root", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("/scratch/saigum/DistributedscNOT/datasets"))
    parser.add_argument("--split-roots", type=Path, nargs="*", default=[])
    parser.add_argument("--python-bin", default=sys.executable)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def find_split(dataset: str, fold: int, roots: list[Path]) -> Path:
    candidates = [
        Path("/scratch/saigum/TxPert/cache/fixed_splits") / dataset / f"fold_{fold}" / "splits" / "train_test_split.pkl",
        Path("/scratch/saigum/scLAMBDA/runs/fivefold_fixed_splits/sclambda_fixed_splits_20260801/splits") / dataset / f"fold_{fold}.json",
    ]
    for root in roots:
        candidates.extend([
            root / dataset / f"fold_{fold}.json",
            root / dataset / f"fold_{fold}.pkl",
        ])
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"No split found for {dataset} fold {fold}; searched {candidates}")


def main() -> int:
    args = parse_args()
    evaluator = Path(__file__).with_name("evaluate_prediction_artifact.py")
    artifacts = sorted(args.prediction_root.glob("*/**/fold_*/test_results.pkl"))
    status = []
    for artifact in artifacts:
        # Expected layout is <dataset>/<model-kind>/fold_<n>/test_results.pkl.
        fold_dir = artifact.parent
        fold = int(fold_dir.name.split("_")[-1])
        dataset = artifact.relative_to(args.prediction_root).parts[0]
        output_path = args.output_root / "runs" / dataset / args.model / f"fold_{fold}" / "metrics.json"
        if args.resume and output_path.exists():
            status.append({"dataset": dataset, "fold": fold, "status": "already_completed", "metrics_path": str(output_path)})
            continue
        data_path = args.data_root / dataset / dataset / "perturb_processed_embeddings.h5ad"
        split_path = find_split(dataset, fold, args.split_roots)
        command = [
            args.python_bin,
            str(evaluator),
            "--dataset", dataset,
            "--fold", str(fold),
            "--model", args.model,
            "--data-path", str(data_path),
            "--split-path", str(split_path),
            "--results-pkl", str(artifact),
            "--output-path", str(output_path),
        ]
        completed = subprocess.run(command, check=False)
        status.append({
            "dataset": dataset,
            "fold": fold,
            "status": "completed" if completed.returncode == 0 else "failed",
            "returncode": completed.returncode,
            "metrics_path": str(output_path),
            "prediction_path": str(artifact),
        })
        if completed.returncode != 0:
            print(f"Failed: {dataset} fold {fold}", flush=True)
    args.output_root.mkdir(parents=True, exist_ok=True)
    with (args.output_root / "evaluation_status.json").open("w") as handle:
        json.dump(status, handle, indent=2)
        handle.write("\n")
    failed = [row for row in status if row["status"] == "failed"]
    print(json.dumps({"artifacts": len(status), "failed": len(failed)}, indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
