from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

import anndata as ad
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run OTGenePert baseline and challenger ablations on a shared split for HVG and full-set configs.",
    )
    parser.add_argument(
        "--dataset-config",
        default="configs/datasets/adamson/Adamson_OTGenePert.yaml",
        help="Top-level dataset OTGenePert config used to infer hvg_subset/full_set sibling configs.",
    )
    parser.add_argument(
        "--output-root",
        default="benchmark_runs/ot_challenger_ablations",
        help="Directory for generated configs, shared split, and per-run outputs.",
    )
    return parser.parse_args()


def load_yaml(path: Path) -> dict[str, Any]:
    with open(path, "r") as handle:
        return yaml.safe_load(handle)


def save_yaml(path: Path, payload: dict[str, Any]) -> None:
    with open(path, "w") as handle:
        yaml.safe_dump(payload, handle, sort_keys=False)


def set_nested(config: dict[str, Any], dotted_key: str, value: Any) -> None:
    current = config
    parts = dotted_key.split(".")
    for part in parts[:-1]:
        current = current[part]
    current[parts[-1]] = value


def generate_fixed_split(config: dict[str, Any], split_path: Path) -> None:
    adata = ad.read_h5ad(config["data"]["h5ad_path"], backed="r")
    conds = list(pd.Index(adata.obs["condition"]).unique())
    seed = int(config.get("seed", 0))
    test_split = float(config["data"]["splits"].get("test", 0.2))
    val_split = float(config["data"]["splits"].get("val", 0.1))

    train_conds, test_conds = train_test_split(conds, test_size=test_split, random_state=seed)
    train_conds, val_conds = train_test_split(train_conds, test_size=val_split, random_state=seed)

    payload = {
        "train_conds": list(set(train_conds) | {"ctrl"}),
        "test_conds": list(set(test_conds) | {"ctrl"}),
        "val_conds": list(set(val_conds) | {"ctrl"}),
    }
    with open(split_path, "w") as handle:
        json.dump(payload, handle, indent=2)


def build_variant_configs(
    base_config: dict[str, Any],
    *,
    split_path: Path,
    output_root: Path,
    scope_name: str,
) -> list[tuple[str, Path]]:
    variants = {
        "ot_full": {},
        "ot_no_aux": {
            "training.ot_gene_pert_de_genes_coeff": 0.0,
            "training.ot_gene_pert_recon_coeff": 0.0,
            "training.ot_gene_pert_mean_mse_coeff": 0.0,
        },
        "metric_residual": {
            "model.ot_gene_pert_model_type": "metric_residual",
            "model.ot_gene_pert_hidden_dim": 128,
            "model.ot_gene_pert_latent_dim": 96,
            "model.ot_gene_pert_noise_dim": 12,
            "model.ot_gene_pert_low_rank": 96,
            "training.ot_gene_pert_de_genes_coeff": 1.25,
            "training.ot_gene_pert_recon_coeff": 0.005,
            "training.ot_gene_pert_mean_mse_coeff": 0.2,
            "training.ot_gene_pert_pointwise_coeff": 0.04,
            "training.ot_gene_pert_delta_cosine_coeff": 0.2,
            "training.ot_gene_pert_delta_cosine_de_coeff": 0.3,
        },
        "metric_residual_no_delta": {
            "model.ot_gene_pert_model_type": "metric_residual",
            "model.ot_gene_pert_hidden_dim": 128,
            "model.ot_gene_pert_latent_dim": 96,
            "model.ot_gene_pert_noise_dim": 12,
            "model.ot_gene_pert_low_rank": 96,
            "training.ot_gene_pert_de_genes_coeff": 1.25,
            "training.ot_gene_pert_recon_coeff": 0.005,
            "training.ot_gene_pert_mean_mse_coeff": 0.2,
            "training.ot_gene_pert_pointwise_coeff": 0.04,
            "training.ot_gene_pert_delta_cosine_coeff": 0.0,
            "training.ot_gene_pert_delta_cosine_de_coeff": 0.0,
        },
        "metric_residual_no_pointwise": {
            "model.ot_gene_pert_model_type": "metric_residual",
            "model.ot_gene_pert_hidden_dim": 128,
            "model.ot_gene_pert_latent_dim": 96,
            "model.ot_gene_pert_noise_dim": 12,
            "model.ot_gene_pert_low_rank": 96,
            "training.ot_gene_pert_de_genes_coeff": 1.25,
            "training.ot_gene_pert_recon_coeff": 0.005,
            "training.ot_gene_pert_mean_mse_coeff": 0.2,
            "training.ot_gene_pert_pointwise_coeff": 0.0,
            "training.ot_gene_pert_delta_cosine_coeff": 0.2,
            "training.ot_gene_pert_delta_cosine_de_coeff": 0.3,
        },
        "metric_residual_no_de": {
            "model.ot_gene_pert_model_type": "metric_residual",
            "model.ot_gene_pert_hidden_dim": 128,
            "model.ot_gene_pert_latent_dim": 96,
            "model.ot_gene_pert_noise_dim": 12,
            "model.ot_gene_pert_low_rank": 96,
            "training.ot_gene_pert_de_genes_coeff": 0.0,
            "training.ot_gene_pert_recon_coeff": 0.005,
            "training.ot_gene_pert_mean_mse_coeff": 0.2,
            "training.ot_gene_pert_pointwise_coeff": 0.04,
            "training.ot_gene_pert_delta_cosine_coeff": 0.2,
            "training.ot_gene_pert_delta_cosine_de_coeff": 0.0,
        },
    }

    generated_dir = output_root / scope_name / "generated_configs"
    generated_dir.mkdir(parents=True, exist_ok=True)
    config_paths: list[tuple[str, Path]] = []
    for variant_name, overrides in variants.items():
        config = deepcopy(base_config)
        config["data"]["split_json_path"] = str(split_path)
        config["training"]["ot_gene_pert_use_sinkhorn_loss"] = True
        config["training"]["output_dir"] = str(output_root / scope_name / "runs" / variant_name)
        base_run_name = config["training"].get("wandb_run_name") or f"{scope_name}_{variant_name}"
        config["training"]["wandb_run_name"] = f"{base_run_name}_{scope_name}_{variant_name}"
        for dotted_key, value in overrides.items():
            set_nested(config, dotted_key, value)
        config_path = generated_dir / f"{Path(config['training']['output_dir']).name}.yaml"
        save_yaml(config_path, config)
        config_paths.append((variant_name, config_path))
    return config_paths


def run_variant(config_path: Path, repo_root: Path) -> None:
    env = os.environ.copy()
    env.setdefault("WANDB_MODE", "disabled")
    env.setdefault("WANDB_DISABLED", "true")
    subprocess.run(
        [sys.executable, "main.py", "--config_path", str(config_path)],
        cwd=repo_root,
        check=True,
        env=env,
    )


def collect_summary(config_paths: list[tuple[str, Path]]) -> pd.DataFrame:
    rows = []
    for variant_name, config_path in config_paths:
        config = load_yaml(config_path)
        metrics_path = Path(config["training"]["output_dir"]) / "ot_gene_pert_metrics.json"
        if not metrics_path.exists():
            rows.append({"variant": variant_name, "status": "missing_metrics"})
            continue
        with open(metrics_path, "r") as handle:
            metrics = json.load(handle)
        row = {"variant": variant_name, "status": "ok"}
        row.update(metrics)
        rows.append(row)
    return pd.DataFrame(rows)


def resolve_scope_configs(dataset_config: Path) -> dict[str, Path]:
    dataset_dir = dataset_config.parent
    filename = dataset_config.name
    return {
        "hvg": dataset_dir / "hvg_subset" / filename,
        "fullset": dataset_dir / "full_set" / filename,
    }


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    dataset_config = (repo_root / args.dataset_config).resolve()
    output_root = (repo_root / args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    scope_configs = resolve_scope_configs(dataset_config)
    base_for_split = load_yaml(scope_configs["hvg"] if scope_configs["hvg"].exists() else dataset_config)
    split_path = output_root / "shared_split.json"
    generate_fixed_split(base_for_split, split_path)

    summary_targets = {
        "hvg": repo_root / "hvg_ablation_summary.csv",
        "fullset": repo_root / "fullset_ablation_summary.csv",
    }

    for scope_name, config_path in scope_configs.items():
        if not config_path.exists():
            raise FileNotFoundError(f"Missing scope config: {config_path}")
        base_config = load_yaml(config_path)
        config_paths = build_variant_configs(
            base_config,
            split_path=split_path,
            output_root=output_root,
            scope_name=scope_name,
        )
        for variant_name, variant_config_path in config_paths:
            print(f"[{scope_name}] running {variant_name}: {variant_config_path}", flush=True)
            run_variant(variant_config_path, repo_root)
        summary = collect_summary(config_paths)
        summary.to_csv(summary_targets[scope_name], index=False)
        print(f"\n[{scope_name}] summary")
        print(summary.to_string(index=False))
        print(f"\nSaved summary to {summary_targets[scope_name]}")


if __name__ == "__main__":
    main()
