#!/usr/bin/env python3
"""Run one retrieval benchmark task: train, infer, then compute metrics."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


DATASETS = (
    "adamson",
    "dixit",
    "norman",
    "replogle_k562_essential",
    "replogle_rpe1_essential",
)
MODELS = ("txpert_retrieval", "sclambda_retrieval")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--fold", required=True, type=int)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--python-bin", default="/home2/saigum/envs/gts/bin/python")
    parser.add_argument("--distributed-root", type=Path, default=Path("/scratch/saigum/DistributedscNOT"))
    parser.add_argument("--txpert-root", type=Path, default=Path("/scratch/saigum/TxPert"))
    parser.add_argument("--sclambda-root", type=Path, default=Path("/scratch/saigum/scLAMBDA"))
    parser.add_argument("--txpert-run-root", type=Path, required=True)
    parser.add_argument("--sclambda-run-root", type=Path, required=True)
    parser.add_argument("--txpert-cache-root", type=Path, required=True)
    parser.add_argument("--gene-embeddings", type=Path, default=Path("/scratch/saigum/DistributedscNOT/hig2vec_human_1000dim.pth"))
    parser.add_argument("--evaluation-root", type=Path, required=True)
    parser.add_argument("--metrics-root", type=Path, required=True)
    parser.add_argument("--retrieval-top-k", type=int, default=5)
    parser.add_argument("--retrieval-temperature", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--row-chunk-size", type=int, default=256)
    parser.add_argument("--deg-control-cells", type=int, default=1024)
    parser.add_argument("--force-rerun", action="store_true", help="Ignore completed stage markers and rerun every stage.")
    return parser.parse_args()


def stamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")


def run_stage(name: str, command: list[str], cwd: Path, env: dict[str, str], status: dict) -> None:
    print(f"[{stamp()}] [{name}] {' '.join(command)}", flush=True)
    status[name] = {"status": "running", "started_at": stamp(), "command": command}
    write_json(Path(status["_path"]), {key: value for key, value in status.items() if key != "_path"})
    result = subprocess.run(command, cwd=cwd, env=env, check=False)
    status[name].update({"status": "completed" if result.returncode == 0 else "failed", "returncode": result.returncode, "finished_at": stamp()})
    write_json(Path(status["_path"]), {key: value for key, value in status.items() if key != "_path"})
    if result.returncode != 0:
        raise SystemExit(result.returncode)


def stage_completed(status: dict, name: str, required_paths: tuple[Path, ...] = ()) -> bool:
    record = status.get(name)
    return (
        isinstance(record, dict)
        and record.get("status") == "completed"
        and all(path.exists() for path in required_paths)
    )


def main() -> int:
    args = parse_args()
    if not 0 <= args.fold <= 4:
        raise ValueError("fold must be between 0 and 4")
    if args.retrieval_top_k < 1 or args.retrieval_temperature <= 0:
        raise ValueError("retrieval-top-k must be positive and temperature must be positive")

    distributed_root = args.distributed_root.resolve()
    txpert_root = args.txpert_root.resolve()
    sclambda_root = args.sclambda_root.resolve()
    txpert_run_root = args.txpert_run_root.resolve()
    sclambda_run_root = args.sclambda_run_root.resolve()
    txpert_cache_root = args.txpert_cache_root.resolve()
    evaluation_root = args.evaluation_root.resolve()
    metrics_root = args.metrics_root.resolve()

    task_root = metrics_root / args.model / args.dataset / f"fold_{args.fold}"
    status_path = task_root / "stage_status.json"
    existing_status = {}
    if status_path.exists() and not args.force_rerun:
        try:
            existing_status = json.loads(status_path.read_text())
        except (OSError, json.JSONDecodeError):
            existing_status = {}
    status = {
        **existing_status,
        "_path": str(status_path),
        "dataset": args.dataset,
        "model": args.model,
        "fold": args.fold,
        "started_at": stamp(),
    }
    write_json(status_path, {key: value for key, value in status.items() if key != "_path"})

    env = os.environ.copy()
    env.setdefault("WANDB_MODE", "disabled")
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("OMP_NUM_THREADS", "4")
    env.setdefault("MKL_NUM_THREADS", "4")
    env.setdefault("OPENBLAS_NUM_THREADS", "4")
    env.setdefault("NUMBA_CACHE_DIR", str(task_root / "numba_cache"))
    env.setdefault("MPLCONFIGDIR", str(task_root / "matplotlib"))
    task_root.mkdir(parents=True, exist_ok=True)

    if args.model == "txpert_retrieval":
        config_path = txpert_run_root / "generated_configs" / args.dataset / "gat" / f"fold_{args.fold}.yaml"
        train_dir = txpert_run_root / "runs" / args.dataset / "gat" / f"fold_{args.fold}"
        checkpoint = train_dir / "checkpoints" / "last.ckpt"
        prediction_dir = txpert_run_root / "inference_predictions" / args.dataset / "gat" / f"fold_{args.fold}"
        results_pkl = prediction_dir / "test_results.pkl"
        data_path = txpert_cache_root / "distributed_fixed_splits" / args.dataset / "de_adata_test.h5ad"
        split_path = txpert_cache_root / "fixed_splits" / args.dataset / f"fold_{args.fold}" / "splits" / "train_test_split.pkl"
        metric_path = task_root / "metrics.json"
        if not config_path.is_file():
            raise FileNotFoundError(config_path)

        base = [args.python_bin, str(txpert_root / "main.py"), "--config-path", str(config_path.parent), "--config-name", config_path.stem]
        if not stage_completed(status, "train", (checkpoint,)):
            run_stage("train", base, txpert_root, env, status)
        else:
            print(f"[{stamp()}] [train] already completed; reusing {checkpoint}", flush=True)
        infer = base + ["mode=predict", "datamodule.mode=predict", f"+checkpoint_path={checkpoint}", f"+save_dir={prediction_dir}", "+limit_predict_batches=1.0"]
        if not stage_completed(status, "inference", (results_pkl,)):
            run_stage("inference", infer, txpert_root, env, status)
        else:
            print(f"[{stamp()}] [inference] already completed; reusing {results_pkl}", flush=True)
        metric = [
            args.python_bin,
            str(sclambda_root / "scripts" / "evaluate_prediction_artifact_lowmem.py"),
            "--dataset", args.dataset,
            "--fold", str(args.fold),
            "--model", args.model,
            "--data-path", str(data_path),
            "--split-path", str(split_path),
            "--results-pkl", str(results_pkl),
            "--output-path", str(metric_path),
            "--row-chunk-size", str(args.row_chunk_size),
            "--max-control-cells", str(args.deg_control_cells),
            "--distribution-sample-size", "0",
        ]
        if not stage_completed(status, "metrics", (metric_path,)):
            run_stage("metrics", metric, sclambda_root, env, status)
        else:
            print(f"[{stamp()}] [metrics] already completed; reusing {metric_path}", flush=True)
    else:
        train_dir = sclambda_run_root / "runs" / args.dataset / f"fold_{args.fold}"
        metric_root = evaluation_root / "sclambda"
        metric_path = metric_root / "runs" / args.dataset / f"fold_{args.fold}" / "sclambda_test_metrics.json"
        train = [
            args.python_bin,
            str(sclambda_root / "scripts" / "run_sclambda_fixed_split.py"),
            "--dataset", args.dataset,
            "--fold", str(args.fold),
            "--data-path", str(distributed_root / "datasets" / args.dataset / args.dataset / "perturb_processed_embeddings.h5ad"),
            "--split-path", str(sclambda_run_root / "splits" / args.dataset / f"fold_{args.fold}.json"),
            "--gene-embeddings", str(args.gene_embeddings.resolve()),
            "--output-dir", str(train_dir),
            "--epochs", str(args.epochs),
            "--batch-size", str(args.batch_size),
            "--retrieval",
            "--retrieval-top-k", str(args.retrieval_top_k),
            "--retrieval-temperature", str(args.retrieval_temperature),
        ]
        checkpoint = train_dir / "model" / "ckpt.pth"
        if not stage_completed(status, "train", (checkpoint,)):
            run_stage("train", train, sclambda_root, env, status)
        else:
            print(f"[{stamp()}] [train] already completed; reusing {checkpoint}", flush=True)
        metric = [
            args.python_bin,
            str(sclambda_root / "scripts" / "evaluate_sclambda_fixed_split_test_lowmem.py"),
            "--sclambda-root", str(sclambda_run_root),
            "--dataset", args.dataset,
            "--fold", str(args.fold),
            "--output-root", str(metric_root),
            "--prediction-batch-size", str(args.batch_size),
            "--prediction-control-cells", "0",
            "--deg-control-cells", str(args.deg_control_cells),
            "--distribution-sample-size", "0",
        ]
        if not stage_completed(status, "inference_and_metrics", (metric_path,)):
            run_stage("inference_and_metrics", metric, sclambda_root, env, status)
        else:
            print(f"[{stamp()}] [inference_and_metrics] already completed; reusing {metric_path}", flush=True)

    status["finished_at"] = stamp()
    write_json(status_path, {key: value for key, value in status.items() if key != "_path"})
    print(f"[{stamp()}] completed {args.model} {args.dataset} fold {args.fold}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
