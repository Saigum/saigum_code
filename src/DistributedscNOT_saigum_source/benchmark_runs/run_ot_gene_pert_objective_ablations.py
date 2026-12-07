from __future__ import annotations

import argparse
import json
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
        description="Run objective ablations for the OTGenePert / ModelFlexibleEmbs baseline on a fixed split.",
    )
    parser.add_argument(
        "--config-path",
        required=True,
        help="Base OTGenePert YAML config.",
    )
    parser.add_argument(
        "--output-root",
        default=None,
        help="Directory to write generated configs, shared split, and summary outputs. Defaults to benchmark_runs/<config-stem>_ablations.",
    )
    return parser.parse_args()


def load_yaml(path: Path) -> dict[str, Any]:
    with open(path, "r") as handle:
        return yaml.safe_load(handle)


def save_yaml(path: Path, payload: dict[str, Any]) -> None:
    with open(path, "w") as handle:
        yaml.safe_dump(payload, handle, sort_keys=False)


def generate_fixed_split(config: dict[str, Any], split_path: Path) -> dict[str, list[str]]:
    adata = ad.read_h5ad(config["data"]["h5ad_path"], backed="r")
    conds = list(pd.Index(adata.obs["condition"]).unique())
    seed = int(config.get("seed", 0))
    test_split = float(config["data"]["splits"].get("test", 0.1))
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
    return payload


def set_nested(config: dict[str, Any], dotted_key: str, value: Any) -> None:
    current = config
    parts = dotted_key.split(".")
    for part in parts[:-1]:
        current = current[part]
    current[parts[-1]] = value


def build_ablation_configs(base_config: dict[str, Any], output_root: Path, split_path: Path) -> list[tuple[str, Path]]:
    variants = {
        "full": {},
        "no_de": {
            "training.ot_gene_pert_de_genes_coeff": 0.0,
        },
        "no_recon": {
            "training.ot_gene_pert_recon_coeff": 0.0,
        },
        "no_mean": {
            "training.ot_gene_pert_mean_mse_coeff": 0.0,
        },
        "no_aux": {
            "training.ot_gene_pert_de_genes_coeff": 0.0,
            "training.ot_gene_pert_recon_coeff": 0.0,
            "training.ot_gene_pert_mean_mse_coeff": 0.0,
        },
    }

    generated_dir = output_root / "generated_configs"
    generated_dir.mkdir(parents=True, exist_ok=True)
    config_paths: list[tuple[str, Path]] = []

    for variant_name, overrides in variants.items():
        config = deepcopy(base_config)
        config["data"]["split_json_path"] = str(split_path)
        config["training"]["ot_gene_pert_use_sinkhorn_loss"] = True

        base_output_dir = Path(config["training"]["output_dir"])
        config["training"]["output_dir"] = str(output_root / "runs" / variant_name)
        base_run_name = config["training"].get("wandb_run_name") or Path(config["training"]["output_dir"]).name
        config["training"]["wandb_run_name"] = f"{base_run_name}_{variant_name}"

        for dotted_key, value in overrides.items():
            set_nested(config, dotted_key, value)

        config_path = generated_dir / f"{Path(base_output_dir).name}_{variant_name}.yaml"
        save_yaml(config_path, config)
        config_paths.append((variant_name, config_path))

    return config_paths


def run_variant(config_path: Path, repo_root: Path) -> None:
    subprocess.run(
        [sys.executable, "main.py", "--config_path", str(config_path)],
        cwd=repo_root,
        check=True,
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


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    base_config_path = Path(args.config_path).resolve()
    base_config = load_yaml(base_config_path)

    output_root = (
        Path(args.output_root).resolve()
        if args.output_root is not None
        else (repo_root / "benchmark_runs" / f"{base_config_path.stem}_ablations")
    )
    output_root.mkdir(parents=True, exist_ok=True)

    split_path = output_root / "shared_split.json"
    generate_fixed_split(base_config, split_path)

    config_paths = build_ablation_configs(base_config, output_root, split_path)
    for variant_name, config_path in config_paths:
        print(f"Running {variant_name}: {config_path}")
        run_variant(config_path, repo_root)

    summary = collect_summary(config_paths)
    summary_csv = output_root / "ablation_summary.csv"
    summary_json = output_root / "ablation_summary.json"
    summary.to_csv(summary_csv, index=False)
    summary.to_json(summary_json, orient="records", indent=2)
    print(summary.to_string(index=False))
    print(f"\nSaved summary to {summary_csv}")


if __name__ == "__main__":
    main()
