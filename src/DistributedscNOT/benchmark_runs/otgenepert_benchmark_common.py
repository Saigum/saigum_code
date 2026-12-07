from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from sklearn.model_selection import KFold, train_test_split


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PYTHON = Path("/home2/saigum/envs/gts/bin/python")


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    baseline_config: str
    retrieval_config: str
    filter_single_gene_only: bool = False


DATASET_SPECS: dict[str, DatasetSpec] = {
    "adamson": DatasetSpec(
        name="adamson",
        baseline_config="configs/datasets/adamson/full_set/Adamson_OTGenePert.yaml",
        retrieval_config="configs/datasets/adamson/full_set/Adamson_OTGenePert_RetrievalPriorSourcewise.yaml",
    ),
    "dixit": DatasetSpec(
        name="dixit",
        baseline_config="configs/datasets/dixit/full_set/Dixit_OTGenePert.yaml",
        retrieval_config="configs/datasets/dixit/full_set/Dixit_OTGenePert_RetrievalPrior.yaml",
    ),
    "norman": DatasetSpec(
        name="norman",
        baseline_config="configs/datasets/norman/full_set/Norman_OTGenePert.yaml",
        retrieval_config="configs/datasets/norman/full_set/Norman_OTGenePert_RetrievalPrior.yaml",
        filter_single_gene_only=True,
    ),
    "replogle_k562_essential": DatasetSpec(
        name="replogle_k562_essential",
        baseline_config="configs/datasets/replogle_k562_essential/full_set/Replogle_K562_Essential_OTGenePert.yaml",
        retrieval_config="configs/datasets/replogle_k562_essential/full_set/Replogle_K562_Essential_OTGenePert_RetrievalPrior.yaml",
    ),
    "replogle_rpe1_essential": DatasetSpec(
        name="replogle_rpe1_essential",
        baseline_config="configs/datasets/replogle_rpe1_essential/full_set/Replogle_RPE1_Essential_OTGenePert.yaml",
        retrieval_config="configs/datasets/replogle_rpe1_essential/full_set/Replogle_RPE1_Essential_OTGenePert_RetrievalPrior.yaml",
    ),
}


def condition_is_single_gene(condition: str) -> bool:
    parts = [part for part in str(condition).split("+") if part.lower() != "ctrl"]
    return len(parts) <= 1


def load_yaml(path: Path) -> dict[str, Any]:
    with open(path, "r") as handle:
        return yaml.safe_load(handle)


def dump_yaml(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as handle:
        yaml.safe_dump(payload, handle, sort_keys=False)


def eligible_conditions(h5ad_path: Path, *, filter_single_gene_only: bool) -> list[str]:
    # Scanpy decorates a helper from its installed package with numba caching
    # enabled. On this cluster that package path is not writable, so standalone
    # benchmark/split scripts need the same non-caching workaround as main.py.
    import numba

    if not getattr(numba, "_distributedscnot_cache_disabled", False):
        original_njit = numba.njit

        def non_caching_njit(*args: Any, **kwargs: Any):
            kwargs["cache"] = False
            return original_njit(*args, **kwargs)

        numba.njit = non_caching_njit
        numba._distributedscnot_cache_disabled = True
    import scanpy as sc

    # Split generation only needs obs["condition"]. Backed mode avoids loading
    # the potentially multi-GB expression matrix for Replogle datasets.
    adata = sc.read_h5ad(h5ad_path, backed="r")
    try:
        conds = [str(cond) for cond in adata.obs["condition"].astype(str).unique().tolist()]
        if filter_single_gene_only:
            conds = [cond for cond in conds if cond == "ctrl" or condition_is_single_gene(cond)]
        return sorted(cond for cond in conds if cond != "ctrl")
    finally:
        if getattr(adata, "file", None) is not None:
            adata.file.close()


def build_cv_splits(
    *,
    conditions: list[str],
    n_splits: int,
    seed: int,
    val_split: float,
) -> list[dict[str, list[str]]]:
    folds: list[dict[str, list[str]]] = []
    kfold = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold_idx, (train_val_idx, test_idx) in enumerate(kfold.split(conditions)):
        train_val_conds = [conditions[idx] for idx in train_val_idx]
        test_conds = [conditions[idx] for idx in test_idx]
        train_conds, val_conds = train_test_split(
            train_val_conds,
            test_size=val_split,
            random_state=seed + fold_idx,
            shuffle=True,
        )
        folds.append(
            {
                "train_conds": sorted(set(train_conds) | {"ctrl"}),
                "val_conds": sorted(set(val_conds) | {"ctrl"}),
                "test_conds": sorted(set(test_conds) | {"ctrl"}),
            }
        )
    return folds


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as handle:
        json.dump(payload, handle, indent=2)


def read_json(path: Path) -> Any:
    with open(path, "r") as handle:
        return json.load(handle)


def prepare_config(
    *,
    template_path: Path,
    output_path: Path,
    split_json_path: Path,
    output_dir: Path,
    run_name: str,
    filter_single_gene_only: bool,
) -> dict[str, Any]:
    config = copy.deepcopy(load_yaml(template_path))
    config.setdefault("data", {})
    config.setdefault("model", {})
    config.setdefault("training", {})
    config["data"]["split_json_path"] = str(split_json_path)
    config["training"]["output_dir"] = str(output_dir)
    config["training"]["wandb_run_name"] = run_name
    config["model"]["ot_gene_pert_filter_single_gene_only"] = filter_single_gene_only

    ot_root = REPO_ROOT / str(config["model"].get("ot_gene_pert_root", "./ot-gene-pert"))
    dataset_name = str(config["model"].get("ot_gene_pert_dataset_name", ""))
    if config["model"].get("ot_gene_pert_use_go", False):
        go_file = ot_root / "dataset" / f"go_{dataset_name}.csv"
        if dataset_name == "replogle_rpe1_essential":
            go_file = ot_root / "dataset" / "go_replogle_rpe1_essential.csv"
        if not go_file.exists():
            config["model"]["ot_gene_pert_use_go"] = False

    dump_yaml(output_path, config)
    return config
