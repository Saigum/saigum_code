#!/usr/bin/env python3
"""Create a manifest for the RetrievalSourceLoRA Adamson checkpoints.

The reproducibility directory stores checkpoints as flat files named
``adamson_fold_<n>_<variant>.pth``.  Their training configs and fixed splits
are stored separately, so this small adapter assembles the analyzer manifest.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT_DIR = Path("/scratch/saigum/reproducibility")
DEFAULT_SPLIT_DIR = Path("/scratch/saigum/scLAMBDA/runs/fivefold_fixed_splits/sclambda_fixed_splits_20260801/splits/adamson")
KAGGLE_ROOT = Path("/scratch/saigum/kaggle_dataset_reproducibility/other_models")


def _config_templates() -> dict[str, Path]:
    ablations = KAGGLE_ROOT / "fivefold_retrieval_prior_ablations"
    return {
        "retrieval": REPO_ROOT / "runs/fivefold_fixed_splits/adamson_norman_dixit_rerun_20260630/generated_configs/adamson/retrieval/fold_{fold}.yaml",
        "retrieval_full": ablations / "retrieval_prior_ablations_gnode075/generated_configs/adamson/retrieval_full/fold_{fold}.yaml",
        "retrieval_no_prior": ablations / "retrieval_prior_ablations_gnode075/generated_configs/adamson/retrieval_no_prior/fold_{fold}.yaml",
        "retrieval_only": ablations / "retrieval_prior_ablations_gnode075/generated_configs/adamson/retrieval_only/fold_{fold}.yaml",
        "retrieval_uniform_fusion": ablations / "retrieval_prior_ablations_gnode075/generated_configs/adamson/retrieval_uniform_fusion/fold_{fold}.yaml",
        "retrieval_composed_delta": KAGGLE_ROOT / "fivefold_reruns/retrieval_composed_delta_adamson_norman_dixit_5fold_v1/generated_configs/adamson/retrieval_composed_delta/fold_{fold}.yaml",
        "retrieval_only_metric_pretrain_finetune": ablations / "retrieval_only_metric_pretrain_three_datasets_v1/generated_configs/adamson/retrieval_only_metric_pretrain_finetune/fold_{fold}.yaml",
        "retrieval_only_metric_pretrain_freeze": ablations / "retrieval_only_metric_pretrain_three_datasets_v1/generated_configs/adamson/retrieval_only_metric_pretrain_freeze/fold_{fold}.yaml",
        "retrieval_only_metric_pretrain_finetune_long": ablations / "retrieval_only_metric_pretrain_long_three_datasets_v1/generated_configs/adamson/retrieval_only_metric_pretrain_finetune_long/fold_{fold}.yaml",
        "retrieval_only_metric_pretrain_freeze_long": ablations / "retrieval_only_metric_pretrain_long_three_datasets_v1/generated_configs/adamson/retrieval_only_metric_pretrain_freeze_long/fold_{fold}.yaml",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--split-dir", type=Path, default=DEFAULT_SPLIT_DIR)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--variants", nargs="+", default=list(_config_templates()))
    args = parser.parse_args()

    templates = _config_templates()
    tasks = []
    skipped = []
    for variant in args.variants:
        if variant not in templates:
            raise ValueError(f"Unknown Adamson variant: {variant}")
        for fold in args.folds:
            checkpoint = args.checkpoint_dir / f"adamson_fold_{fold}_{variant}.pth"
            config = Path(str(templates[variant]).format(fold=fold))
            split = args.split_dir / f"fold_{fold}.json"
            missing = [str(path) for path in (checkpoint, config, split) if not path.exists()]
            if missing:
                skipped.append({"variant": variant, "fold": fold, "missing": missing})
                continue
            tasks.append({
                "dataset": "adamson",
                "variant": variant,
                "fold": fold,
                "config_path": str(config),
                "split_path": str(split),
                "checkpoint_path": str(checkpoint),
            })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as handle:
        json.dump({"tasks": tasks, "skipped": skipped}, handle, indent=2)
    print(f"Wrote {len(tasks)} tasks to {args.output}")
    if skipped:
        print(f"Skipped {len(skipped)} tasks because an input was missing")


if __name__ == "__main__":
    main()
