from __future__ import annotations

import argparse
import copy
import subprocess
from pathlib import Path
from typing import Any

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PYTHON = Path("/home2/saigum/envs/gts/bin/python")
DEFAULT_TEMPLATE = REPO_ROOT / "configs/datasets/norman/full_set/Norman_OTGenePert.yaml"
DEFAULT_SPLIT = (
    REPO_ROOT
    / "benchmark_runs/otgenepert_vs_retrieval_norman_single_gene/norman/split.json"
)


def load_yaml(path: Path) -> dict[str, Any]:
    with open(path, "r") as handle:
        return yaml.safe_load(handle)


def dump_yaml(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as handle:
        yaml.safe_dump(payload, handle, sort_keys=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--python-exe", default=str(DEFAULT_PYTHON))
    parser.add_argument("--gpu-id", default="0")
    parser.add_argument("--template-config", default=str(DEFAULT_TEMPLATE))
    parser.add_argument("--split-json", default=str(DEFAULT_SPLIT))
    parser.add_argument(
        "--output-root",
        default=str(REPO_ROOT / "benchmark_runs" / "norman_baseline_single_gene"),
    )
    parser.add_argument("--run-name", default="NormanOTGenePertBaselineSingleGene")
    parser.add_argument("--skip-run", action="store_true")
    args = parser.parse_args()

    python_exe = Path(args.python_exe)
    template_config = Path(args.template_config)
    split_json = Path(args.split_json)
    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    generated_config = output_root / "norman_baseline_single_gene.yaml"
    output_dir = output_root / "run_output"
    log_path = output_root / "baseline.log"

    config = copy.deepcopy(load_yaml(template_config))
    config.setdefault("data", {})
    config.setdefault("model", {})
    config.setdefault("training", {})
    config["data"]["split_json_path"] = str(split_json)
    config["model"]["ot_gene_pert_filter_single_gene_only"] = True
    config["training"]["output_dir"] = str(output_dir)
    config["training"]["wandb_run_name"] = args.run_name
    dump_yaml(generated_config, config)

    if args.skip_run:
        print(f"Wrote config to {generated_config}")
        return

    cmd = [
        "/usr/bin/env",
        f"CUDA_VISIBLE_DEVICES={args.gpu_id}",
        "WANDB_MODE=disabled",
        "WANDB_DISABLED=true",
        str(python_exe),
        "-u",
        "main.py",
        "--config_path",
        str(generated_config),
    ]

    print(f"[launch] gpu={args.gpu_id} config={generated_config}")
    with open(log_path, "w") as log_handle:
        process = subprocess.run(
            cmd,
            cwd=REPO_ROOT,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            text=True,
        )
    print(f"[done] returncode={process.returncode} log={log_path}")


if __name__ == "__main__":
    main()
