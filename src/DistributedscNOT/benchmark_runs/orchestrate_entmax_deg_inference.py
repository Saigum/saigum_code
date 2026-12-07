#!/usr/bin/env python3
"""Prepare and launch task-parallel DE evaluation for all Entmax variants."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SPLIT_ROOT = REPO_ROOT / "benchmark_runs" / "retrieval_otgenepert_task_benchmark" / "splits"
DATASETS = (
    "adamson",
    "dixit",
    "norman",
    "replogle_k562_essential",
    "replogle_rpe1_essential",
)
VARIANT_ROOTS = {
    "retrieval_composed_delta_entmax": REPO_ROOT / "benchmark_runs" / "entmax_retrieval_five_datasets" / "entmax_composed_delta_v1",
    "retrieval_composed_delta_entmax_retrieval_pretrain": REPO_ROOT / "benchmark_runs" / "entmax_retrieval_five_datasets" / "entmax_retrieval_only_pretrain_v1",
    "retrieval_only_entmax_retrieval_pretrain_deweighted": REPO_ROOT / "benchmark_runs" / "entmax_retrieval_deweighted_all_folds",
    "retrieval_composed_delta_entmax_retrieval_pretrain_deweighted": REPO_ROOT / "benchmark_runs" / "entmax_retrieval_deweighted_all_folds",
    # The OD-RSR training launcher uses --run-name od_rsr by convention. A
    # different run name can be supplied with --variant-root.
    "retrieval_composed_od_rsr": REPO_ROOT / "benchmark_runs" / "fivefold_retrieval_prior_ablations" / "od_rsr",
}


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")


def _parse_variant_roots(values: list[str]) -> dict[str, Path]:
    roots = dict(VARIANT_ROOTS)
    for value in values:
        if "=" not in value:
            raise ValueError(f"Expected VARIANT=ROOT, got {value!r}")
        variant, root = value.split("=", 1)
        if variant not in roots:
            raise ValueError(f"Unknown Entmax variant {variant!r}")
        roots[variant] = Path(root).expanduser().resolve()
    return roots


def build_manifest(
    *,
    datasets: list[str],
    variants: list[str],
    folds: list[int],
    variant_roots: dict[str, Path],
    split_root: Path,
    output_root: Path,
) -> dict[str, Any]:
    tasks: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for dataset in datasets:
        for variant in variants:
            run_root = variant_roots[variant]
            for fold in folds:
                config_path = run_root / "generated_configs" / dataset / variant / f"fold_{fold}.yaml"
                checkpoint_path = run_root / "runs" / dataset / variant / f"fold_{fold}" / "ot_gene_pert_model.pth"
                split_path = split_root / dataset / f"fold_{fold}.json"
                missing = [str(path) for path in (config_path, checkpoint_path, split_path) if not path.is_file()]
                if missing:
                    skipped.append({
                        "dataset": dataset,
                        "variant": variant,
                        "fold": fold,
                        "missing": missing,
                    })
                    continue
                tasks.append({
                    "dataset": dataset,
                    "variant": variant,
                    "fold": fold,
                    "config_path": str(config_path.resolve()),
                    "split_path": str(split_path.resolve()),
                    "checkpoint_path": str(checkpoint_path.resolve()),
                })
    return {
        "schema_version": 1,
        "description": "Checkpoint manifest for Entmax DE agreement inference.",
        "datasets": datasets,
        "variants": variants,
        "folds": folds,
        "tasks": tasks,
        "skipped_missing_artifacts": skipped,
    }


def _query_gpu_state() -> list[dict[str, Any]]:
    """Read physical GPU occupancy without initializing CUDA in this process."""
    command = [
        "nvidia-smi",
        "--query-gpu=index,uuid,memory.used,memory.total",
        "--format=csv,noheader,nounits",
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"nvidia-smi GPU query failed: {result.stderr.strip()}")
    states: list[dict[str, Any]] = []
    for line in result.stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 4:
            continue
        index, uuid, used, total = fields
        states.append(
            {
                "index": index,
                "uuid": uuid,
                "memory_used_mib": int(float(used)),
                "memory_total_mib": int(float(total)),
            }
        )
    if not states:
        raise RuntimeError("nvidia-smi returned no GPUs")
    process_query = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
    )
    if process_query.returncode == 0:
        occupied_uuids = {
            line.split(",", 1)[0].strip()
            for line in process_query.stdout.splitlines()
            if line.strip()
        }
        for state in states:
            state["compute_process"] = state["uuid"] in occupied_uuids
    else:
        # Memory use remains a conservative fallback when process reporting is
        # unavailable (for example on a restricted Slurm node).
        for state in states:
            state["compute_process"] = None
    return states


def _candidate_gpu_ids(explicit: list[str] | None) -> set[str]:
    if explicit:
        return set(explicit)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if visible:
        return {item.strip() for item in visible.split(",") if item.strip()}
    return set()


def select_free_gpus(
    count: int,
    *,
    explicit_ids: list[str] | None,
    max_memory_used_mib: int,
) -> list[str]:
    states = _query_gpu_state()
    candidates = _candidate_gpu_ids(explicit_ids)
    if candidates:
        states = [state for state in states if state["index"] in candidates or state["uuid"] in candidates]
    free = [
        state
        for state in states
        if state["memory_used_mib"] <= max_memory_used_mib and state["compute_process"] is False
    ]
    if len(free) < count:
        status = ", ".join(
            f"gpu {state['index']}: {state['memory_used_mib']}/{state['memory_total_mib']} MiB"
            f"{', compute process' if state['compute_process'] else ''}"
            for state in states
        )
        raise RuntimeError(f"Only {len(free)} of {count} candidate GPUs are free ({status})")
    return [state["index"] for state in free[:count]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=REPO_ROOT / "benchmark_runs" / "entmax_deg_inference")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--variants", nargs="+", choices=tuple(VARIANT_ROOTS), default=list(VARIANT_ROOTS))
    parser.add_argument("--folds", nargs="+", type=int, default=list(range(5)))
    parser.add_argument("--split-root", type=Path, default=SPLIT_ROOT)
    parser.add_argument("--variant-root", action="append", default=[], metavar="VARIANT=ROOT")
    parser.add_argument("--torchrun", default="torchrun")
    parser.add_argument("--nproc-per-node", type=int, default=3)
    parser.add_argument("--gpu-ids", nargs="+", default=None, help="Optional physical GPU indices or UUIDs to consider.")
    parser.add_argument("--max-memory-used-mib", type=int, default=1024, help="Reject GPUs above this memory use before launch.")
    parser.add_argument("--gpu-wait-seconds", type=int, default=600, help="Wait for free GPUs instead of launching on occupied ones.")
    parser.add_argument("--gpu-poll-seconds", type=int, default=30)
    parser.add_argument("--prediction-batch-size", type=int, default=512)
    parser.add_argument("--deg-top-k", type=int, default=20)
    parser.add_argument("--control-mode", choices=["matched_test", "test_mean", "train_mean"], default="matched_test")
    parser.add_argument("--precomputed-label-key", default="top_non_dropout_de_20")
    parser.add_argument("--precomputed-rank-key", default="rank_genes_groups_cov_all")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if any(fold < 0 or fold > 4 for fold in args.folds):
        raise ValueError("folds must be between 0 and 4")
    if args.nproc_per_node not in (2, 3):
        raise ValueError("nproc-per-node must be either 2 or 3")
    if args.max_memory_used_mib < 0 or args.gpu_wait_seconds < 0 or args.gpu_poll_seconds < 1:
        raise ValueError("GPU memory threshold, wait time, and poll interval must be non-negative/positive")
    output_root = args.output_root.expanduser().resolve()
    variants = list(dict.fromkeys(args.variants))
    variant_roots = _parse_variant_roots(args.variant_root)
    manifest = build_manifest(
        datasets=list(dict.fromkeys(args.datasets)),
        variants=variants,
        folds=list(dict.fromkeys(args.folds)),
        variant_roots=variant_roots,
        split_root=args.split_root.expanduser().resolve(),
        output_root=output_root,
    )
    manifest_path = output_root / "manifest.json"
    _write_json(manifest_path, manifest)
    print(f"Prepared {len(manifest['tasks'])} checkpoint tasks at {manifest_path}")
    if manifest["skipped_missing_artifacts"]:
        print(f"Skipped {len(manifest['skipped_missing_artifacts'])} tasks with missing artifacts")
    if args.prepare_only:
        return 0
    if not manifest["tasks"]:
        raise RuntimeError("No complete checkpoint tasks were found")

    command = [
        args.torchrun,
        "--standalone",
        f"--nproc_per_node={args.nproc_per_node}",
        str(REPO_ROOT / "benchmark_runs" / "infer_entmax_deg_metrics.py"),
        "--manifest", str(manifest_path),
        "--output-root", str(output_root),
        "--prediction-batch-size", str(args.prediction_batch_size),
        "--deg-top-k", str(args.deg_top_k),
        "--control-mode", args.control_mode,
        "--precomputed-label-key", args.precomputed_label_key,
        "--precomputed-rank-key", args.precomputed_rank_key,
        "--seed", str(args.seed),
    ]
    if args.force:
        command.append("--force")
    print("Launching (GPU selection is performed immediately before execution):", " ".join(command))
    if args.dry_run:
        return 0

    selected_gpus: list[str] | None = None
    deadline = time.monotonic() + args.gpu_wait_seconds
    while selected_gpus is None:
        try:
            selected_gpus = select_free_gpus(
                args.nproc_per_node,
                explicit_ids=args.gpu_ids,
                max_memory_used_mib=args.max_memory_used_mib,
            )
        except RuntimeError as exc:
            if time.monotonic() >= deadline:
                raise
            print(f"{exc}; waiting {args.gpu_poll_seconds}s", flush=True)
            time.sleep(min(args.gpu_poll_seconds, max(1, int(deadline - time.monotonic()))))
    # Recheck immediately before torchrun to reduce the check-to-launch race.
    selected_gpus = select_free_gpus(
        args.nproc_per_node,
        explicit_ids=selected_gpus,
        max_memory_used_mib=args.max_memory_used_mib,
    )
    print("Selected free GPUs:", ",".join(selected_gpus))
    print("Launching:", " ".join(command))
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = ",".join(selected_gpus)
    return subprocess.run(command, cwd=REPO_ROOT, env=environment, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
