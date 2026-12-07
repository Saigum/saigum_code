#!/usr/bin/env python3
"""Generate OTGenePert baseline configs for an existing fixed split root."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TEMPLATE = REPO_ROOT / "configs/datasets/norman/full_set/Norman_OTGenePert.yaml"


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open() as handle:
        return yaml.safe_load(handle)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE)
    parser.add_argument("--h5ad-path", type=Path, default=None)
    parser.add_argument("--dataset", default="norman")
    parser.add_argument("--folds", nargs="+", type=int, default=list(range(5)))
    args = parser.parse_args()

    output_root = args.output_root.resolve()
    config_root = output_root / "generated_configs" / args.dataset / "otgenepert"
    runs_root = output_root / "runs" / args.dataset / "otgenepert"
    configs: list[str] = []
    manifest: list[dict[str, Any]] = []

    template = load_yaml(args.template.resolve())
    for fold in args.folds:
        split_path = (args.split_root / args.dataset / f"fold_{fold}.json").resolve()
        if not split_path.exists():
            raise FileNotFoundError(split_path)
        config = copy.deepcopy(template)
        config.setdefault("data", {})
        config.setdefault("model", {})
        config.setdefault("training", {})
        config["data"]["split_json_path"] = str(split_path)
        if args.h5ad_path is not None:
            config["data"]["h5ad_path"] = str(args.h5ad_path.resolve())
            # GEARS-only GO root; the OTGenePert path never reads it.
            config["data"]["go_root_path"] = None
        config["model"]["ot_gene_pert_filter_single_gene_only"] = True
        output_dir = (runs_root / f"fold_{fold}").resolve()
        config["training"]["output_dir"] = str(output_dir)
        config["training"]["wandb_run_name"] = f"norman_otgenepert_single_gene_fold_{fold}"
        config_path = config_root / f"fold_{fold}.yaml"
        config_path.parent.mkdir(parents=True, exist_ok=True)
        with config_path.open("w") as handle:
            yaml.safe_dump(config, handle, sort_keys=False)
        configs.append(str(config_path.resolve()))
        manifest.append(
            {
                "dataset": args.dataset,
                "model": "otgenepert",
                "fold": fold,
                "split_json_path": str(split_path),
                "config_path": str(config_path.resolve()),
                "output_dir": str(output_dir),
            }
        )

    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "otgenepert_configs.txt").write_text("\n".join(configs) + "\n")
    (output_root / "otgenepert_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {len(configs)} OTGenePert configs under {config_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
