#!/usr/bin/env python3
"""Serially evaluate TxPert prediction artifacts with bounded memory."""

from __future__ import annotations

import argparse
import json
import os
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
    parser.add_argument("--row-chunk-size", type=int, default=256)
    parser.add_argument("--max-control-cells", type=int, default=0, help="0 uses all controls for DEG ranking.")
    parser.add_argument("--distribution-sample-size", type=int, default=0, help="0 evaluates distribution metrics on the full set.")
    return parser.parse_args()


def find_split(dataset: str, fold: int, roots: list[Path]) -> Path:
    candidates = [
        Path("/scratch/saigum/TxPert/cache/fixed_splits") / dataset / f"fold_{fold}" / "splits" / "train_test_split.pkl",
        Path("/scratch/saigum/scLAMBDA/runs/fivefold_fixed_splits/sclambda_fixed_splits_20260801/splits") / dataset / f"fold_{fold}.json",
    ]
    for root in roots:
        candidates.extend((root / dataset / f"fold_{fold}.json", root / dataset / f"fold_{fold}.pkl"))
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"No split found for {dataset} fold {fold}; searched {candidates}")


def main() -> int:
    args = parse_args()
    evaluator = Path(__file__).with_name("evaluate_prediction_artifact_lowmem.py")
    artifacts = sorted(args.prediction_root.glob("*/**/fold_*/test_results.pkl"))
    if not artifacts:
        raise FileNotFoundError(f"No test_results.pkl artifacts below {args.prediction_root}")
    status_path = args.output_root / "evaluation_status.json"
    status = json.loads(status_path.read_text()) if args.resume and status_path.exists() else []
    status_by_key = {(row.get("dataset"), int(row.get("fold"))): row for row in status}
    args.output_root.mkdir(parents=True, exist_ok=True)

    for artifact in artifacts:
        fold = int(artifact.parent.name.split("_")[-1])
        dataset = artifact.relative_to(args.prediction_root).parts[0]
        key = (dataset, fold)
        output_path = args.output_root / "runs" / dataset / args.model / f"fold_{fold}" / "metrics.json"
        if args.resume and output_path.exists():
            status_by_key[key] = {"dataset": dataset, "fold": fold, "status": "already_completed", "metrics_path": str(output_path)}
            continue
        log_path = args.output_root / "task_logs" / f"{dataset}_fold_{fold}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        split_path = find_split(dataset, fold, args.split_roots)
        command = [
            args.python_bin, str(evaluator),
            "--dataset", dataset, "--fold", str(fold), "--model", args.model,
            "--data-path", str(args.data_root / dataset / dataset / "perturb_processed_embeddings.h5ad"),
            "--split-path", str(split_path), "--results-pkl", str(artifact),
            "--output-path", str(output_path), "--row-chunk-size", str(args.row_chunk_size),
            "--max-control-cells", str(args.max_control_cells),
            "--distribution-sample-size", str(args.distribution_sample_size),
        ]
        env = os.environ.copy()
        env.update({"OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4", "NUMEXPR_NUM_THREADS": "4", "WANDB_MODE": "disabled"})
        with log_path.open("w") as log_handle:
            completed = subprocess.run(command, cwd=str(Path(__file__).resolve().parents[1]), env=env, stdout=log_handle, stderr=subprocess.STDOUT, check=False)
        row = {"dataset": dataset, "fold": fold, "status": "completed" if completed.returncode == 0 else "failed", "returncode": completed.returncode, "metrics_path": str(output_path), "prediction_path": str(artifact), "log_path": str(log_path)}
        if completed.returncode != 0:
            row["error_tail"] = log_path.read_text(errors="replace")[-3000:]
        status_by_key[key] = row
        with status_path.open("w") as handle:
            json.dump(sorted(status_by_key.values(), key=lambda item: (str(item.get("dataset")), int(item.get("fold", 0)))), handle, indent=2)
            handle.write("\n")
        print(f"[{row['status']}] {dataset} fold {fold}", flush=True)

    final_status = sorted(status_by_key.values(), key=lambda item: (str(item.get("dataset")), int(item.get("fold", 0))))
    failed = [row for row in final_status if row.get("status") == "failed"]
    print(json.dumps({"artifacts": len(final_status), "failed": len(failed)}, indent=2), flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
