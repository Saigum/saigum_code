#!/usr/bin/env python3
"""Score saved retrieval-model prediction artifacts and merge valid rows.

The training job produced TxPert ``test_results.pkl`` artifacts before its
prediction-loop packaging step failed. This wrapper evaluates those artifacts
with the existing low-memory metric collector and merges only successful
``metrics.json`` files into ``final_resultset``. It is safe to rerun with
``--resume``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


DEFAULT_PREDICTION_ROOT = Path(
    "/scratch/saigum/TxPert/runs/retrieval_train_inference_metrics_20260804"
    "/inference_predictions"
)
DEFAULT_OUTPUT_ROOT = Path("/scratch/saigum/metrics/retrieval_prediction_metrics_20260806")
DEFAULT_FINAL_RESULTSET = Path("/scratch/saigum/final_resultset")
DEFAULT_DATA_ROOT = Path("/scratch/saigum/DistributedscNOT/datasets")
DEFAULT_SPLIT_ROOT = Path(
    "/scratch/saigum/scLAMBDA/runs/fivefold_fixed_splits/"
    "sclambda_fixed_splits_20260801/splits"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction-root", type=Path, default=DEFAULT_PREDICTION_ROOT)
    parser.add_argument("--model", default="txpert_retrieval")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--final-resultset", type=Path, default=DEFAULT_FINAL_RESULTSET)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--split-root", type=Path, default=DEFAULT_SPLIT_ROOT)
    parser.add_argument("--python-bin", default=sys.executable)
    parser.add_argument("--row-chunk-size", type=int, default=256)
    parser.add_argument("--max-control-cells", type=int, default=1024)
    parser.add_argument("--distribution-sample-size", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-merge", action="store_true")
    return parser.parse_args()


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(payload, handle, indent=2, allow_nan=True)
        handle.write("\n")


def update_manifest(args: argparse.Namespace, status: list[dict]) -> None:
    manifest_path = args.final_resultset / "fusion_manifest.json"
    if not manifest_path.exists():
        return
    with manifest_path.open() as handle:
        manifest = json.load(handle)
    sources = manifest.setdefault("sources", {})
    sources["txpert_retrieval_posthoc_metrics"] = str(args.output_root.resolve())
    manifest.setdefault("row_counts", {})["txpert_retrieval_posthoc_metrics"] = sum(
        row.get("status") in {"completed", "already_completed"} for row in status
    )
    manifest["retrieval_posthoc_collection"] = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "prediction_root": str(args.prediction_root.resolve()),
        "model": args.model,
        "artifacts": len(status),
        "completed": sum(row.get("status") in {"completed", "already_completed"} for row in status),
        "failed": sum(row.get("status") == "failed" for row in status),
        "metric_mode": "low_memory; p-values skipped",
    }
    write_json(manifest_path, manifest)


def main() -> int:
    args = parse_args()
    if args.row_chunk_size < 1 or args.max_control_cells < 0 or args.distribution_sample_size < 0:
        raise ValueError("row-chunk-size must be positive; cell/sample limits cannot be negative")
    if not args.prediction_root.exists():
        raise FileNotFoundError(args.prediction_root)
    args.output_root.mkdir(parents=True, exist_ok=True)

    evaluator = Path("/scratch/saigum/scLAMBDA/scripts/orchestrate_prediction_artifact_metrics_lowmem.py")
    command = [
        args.python_bin,
        str(evaluator),
        "--prediction-root", str(args.prediction_root.resolve()),
        "--model", args.model,
        "--output-root", str(args.output_root.resolve()),
        "--data-root", str(args.data_root.resolve()),
        "--split-roots", str(args.split_root.resolve()),
        "--python-bin", args.python_bin,
        "--row-chunk-size", str(args.row_chunk_size),
        "--max-control-cells", str(args.max_control_cells),
        "--distribution-sample-size", str(args.distribution_sample_size),
    ]
    if args.resume:
        command.append("--resume")

    print(f"[{datetime.now(timezone.utc).isoformat()}] evaluating saved artifacts", flush=True)
    result = subprocess.run(command, cwd=evaluator.parent.parent, check=False)

    status_path = args.output_root / "evaluation_status.json"
    status = []
    if status_path.exists():
        with status_path.open() as handle:
            status = json.load(handle)

    merge_returncode = 0
    if not args.skip_merge and status:
        merger = Path("/scratch/saigum/scLAMBDA/scripts/merge_prediction_artifact_metrics.py")
        merge = subprocess.run(
            [
                args.python_bin,
                str(merger),
                "--metrics-root", str(args.output_root.resolve()),
                "--final-resultset", str(args.final_resultset.resolve()),
            ],
            cwd=merger.parent.parent,
            check=False,
        )
        merge_returncode = merge.returncode
        update_manifest(args, status)

    completed = sum(row.get("status") in {"completed", "already_completed"} for row in status)
    failed = sum(row.get("status") == "failed" for row in status)
    print(json.dumps({"artifacts": len(status), "completed": completed, "failed": failed, "merge_returncode": merge_returncode}, indent=2))
    return 0 if result.returncode == 0 and merge_returncode == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
