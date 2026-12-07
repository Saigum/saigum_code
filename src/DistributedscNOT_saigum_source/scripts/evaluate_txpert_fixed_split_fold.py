#!/usr/bin/env python3
"""Predict and score one trained TxPert fixed-split fold on its test conditions.

The checkpoint is the one ModelCheckpoint selected on ``val_pearson_delta``
(falling back to ``last.ckpt`` only when no selection was recorded).  Metrics
reuse ``benchmark_runs/evaluate_saved_txpert_checkpoints.py`` so the emitted
``test/*`` fields match the other fixed-split result sets.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-path", type=Path, required=True, help="Generated fold Hydra config.")
    parser.add_argument("--run-output-dir", type=Path, required=True)
    parser.add_argument("--split-json", type=Path, required=True)
    parser.add_argument("--h5ad", type=Path, required=True, help="Source H5AD used to build the training cache.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--python-bin", default=sys.executable)
    parser.add_argument("--txpert-inner-root", type=Path, default=REPO_ROOT / "TxPert")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Override the selected checkpoint.")
    parser.add_argument("--fold", type=int, default=0, help="Seed for the MMD subsampling.")
    parser.add_argument("--skip-predict", action="store_true")
    return parser.parse_args()


def selected_checkpoint(run_output_dir: Path) -> Path:
    """Return the validation-selected checkpoint recorded by Lightning."""
    import torch

    checkpoint_dir = run_output_dir / "checkpoints"
    last = checkpoint_dir / "last.ckpt"
    if last.exists():
        state = torch.load(last, map_location="cpu", weights_only=False)
        for key, value in state.get("callbacks", {}).items():
            if "ModelCheckpoint" in str(key) and value.get("best_model_path"):
                best = Path(value["best_model_path"])
                if not best.exists():
                    best = checkpoint_dir / best.name
                if best.exists():
                    return best
    candidates = sorted(checkpoint_dir.glob("epoch=*.ckpt"), key=lambda path: path.stat().st_mtime)
    if candidates:
        return candidates[-1]
    if last.exists():
        print(f"WARN: no validation-selected checkpoint recorded; using {last}", flush=True)
        return last
    raise FileNotFoundError(f"No TxPert checkpoint found under {checkpoint_dir}")


def run_predict(args: argparse.Namespace, checkpoint: Path, prediction_dir: Path) -> None:
    prediction_dir.mkdir(parents=True, exist_ok=True)
    command = [
        args.python_bin,
        str(args.txpert_inner_root / "main.py"),
        "--config-path",
        str(args.config_path.resolve().parent),
        "--config-name",
        args.config_path.stem,
        "mode=predict",
        # Quote paths: Lightning names checkpoints "epoch=N-step=M.ckpt" and
        # Hydra rejects an unquoted "=" inside an override value.
        f"checkpoint_name='{checkpoint.resolve()}'",
        f"save_dir='{prediction_dir}'",
        "download_zenodo=false",
        f"hydra.run.dir='{prediction_dir / 'hydra_run'}'",
        "hydra.output_subdir=null",
    ]
    env = os.environ.copy()
    env.setdefault("WANDB_MODE", "disabled")
    env.setdefault("NUMBA_CACHE_DIR", str(prediction_dir / "numba_cache"))
    env.setdefault("MPLCONFIGDIR", str(prediction_dir / "matplotlib"))
    print("Running: " + " ".join(command), flush=True)
    subprocess.run(command, cwd=args.txpert_inner_root, env=env, check=True)


def main() -> int:
    args = parse_args()
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    import anndata as ad
    from benchmark_runs.evaluate_saved_txpert_checkpoints import (
        build_condition_to_de_idx,
        build_prediction_dict,
        build_test_adata,
        collect_pvalues_exact,
        distribution_metrics_exact,
        load_json,
        mean_aggregated_pseudobulk_mse_exact,
        pseudobulk_delta_pearson_exact,
        pseudobulk_pearson_exact,
        sign_flip_exact,
        valid_de_gene_indices,
        write_json,
    )

    checkpoint = args.checkpoint or selected_checkpoint(args.run_output_dir)
    prediction_dir = args.output_dir / "predictions"
    results_pkl = prediction_dir / "test_results.pkl"
    if not args.skip_predict:
        run_predict(args, checkpoint, prediction_dir)
    if not results_pkl.exists():
        raise FileNotFoundError(f"Missing TxPert prediction artifact: {results_pkl}")

    test_conditions = set(map(str, load_json(args.split_json)["test_conds"])) - {"ctrl"}
    test_adata = build_test_adata(ad.read_h5ad(args.h5ad), args.split_json)
    cond2de = build_condition_to_de_idx(test_adata)
    pert_predictions, idx2pert = build_prediction_dict(results_pkl)
    predicted = set(idx2pert.values())
    if not predicted <= test_conditions:
        raise ValueError(f"Predictions include non-test conditions: {sorted(predicted - test_conditions)[:10]}")
    unpredicted = sorted(test_conditions - predicted)
    if unpredicted:
        print(f"WARN: {len(unpredicted)} test conditions have no TxPert prediction: {unpredicted}", flush=True)
    missing_de = [
        condition
        for condition in predicted
        if not valid_de_gene_indices(cond2de.get(condition, []), test_adata.n_vars).size
    ]
    if missing_de:
        raise ValueError(f"No resolved DE genes for held-out conditions: {missing_de[:10]}")

    pvalues = collect_pvalues_exact(pert_predictions, test_adata, idx2pert)
    mse_metrics = mean_aggregated_pseudobulk_mse_exact(pert_predictions, test_adata, cond2de, idx2pert)
    signflip_metrics = sign_flip_exact(pert_predictions, test_adata, cond2de, idx2pert)
    pearson_metrics = pseudobulk_pearson_exact(pert_predictions, test_adata, idx2pert, cond2de)
    delta_metrics = pseudobulk_delta_pearson_exact(pert_predictions, test_adata, idx2pert, cond2de)
    dist_metrics = distribution_metrics_exact(pert_predictions, test_adata, idx2pert, seed=args.fold)

    metrics = {
        "model": "txpert",
        "fold": args.fold,
        "checkpoint_path": str(checkpoint),
        "split_json_path": str(args.split_json),
        "h5ad_path": str(args.h5ad),
        "test/n_test_conditions": len(test_conditions),
        "test/n_predicted_conditions": len(predicted),
        "test/unpredicted_conditions": unpredicted,
        "test/mse": mse_metrics["pertwide_mse"],
        "test/de_mse": mse_metrics["pertwide_demse"],
        "test/avg_pvalue": float(np.mean([np.mean(v) for v in pvalues.values()])) if pvalues else float("nan"),
        "test/pseudo_bulked_pcc": pearson_metrics["pcc_mean_gears"],
        "test/pseudo_bulked_pcc_de": pearson_metrics["pcc_mean_gears_de"],
        "test/pseudo_bulked_delta_pcc": delta_metrics["pcc_delta_mean"],
        "test/pseudo_bulked_delta_pcc_de": delta_metrics["pcc_delta_mean_de"],
        "test/signflip_percentage": signflip_metrics["pertwide_flip_all"],
        "test/singflip_percentage_de": signflip_metrics["pertwide_flip_de"],
        "test/wass2_dist": dist_metrics["wass2_mean"],
        "test/emd_dist": dist_metrics["emd_mean"],
        "test/sinkhorn_dist": dist_metrics["sinkhorn_mean"],
        "test/sliced_wasserstein_dist": dist_metrics["sliced_wasserstein_mean"],
        "test/mmd": dist_metrics["mmd_mean"],
    }
    write_json(args.output_dir / "txpert_test_metrics.json", metrics)
    print(json.dumps(metrics, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
