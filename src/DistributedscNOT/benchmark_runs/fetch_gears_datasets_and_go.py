from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path


os.environ.setdefault("NUMBA_CACHE_DIR", "/scratch/saigum/DistributedscNOT/.numba_cache")
os.environ.setdefault("MPLCONFIGDIR", "/scratch/saigum/DistributedscNOT/.mplconfig")

import pandas as pd

from gears import PertData
from gears.utils import get_go_auto


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GEARS_ROOT = REPO_ROOT / "gears_data"
DEFAULT_EXPORT_ROOT = REPO_ROOT / "ot-gene-pert" / "dataset"
DATASETS = [
    "adamson",
    "dixit",
    "norman",
    "replogle_k562_essential",
    "replogle_rpe1_essential",
]


def export_name(dataset_name: str) -> str:
    if dataset_name == "replogle_rpe1_essential":
        return "go_replogle_rpe1_essential.csv"
    return f"go_{dataset_name}.csv"


def ensure_go_file(data_root: Path, dataset_name: str) -> Path:
    pert_data = PertData(data_path=str(data_root))
    pert_data.load(data_name=dataset_name)
    dataset_dir = data_root / dataset_name
    go_path = dataset_dir / "go.csv"
    if not go_path.exists():
        gene_names = (
            pert_data.adata.var["gene_name"].astype(str).tolist()
            if "gene_name" in pert_data.adata.var.columns
            else pert_data.adata.var_names.astype(str).tolist()
        )
        get_go_auto(gene_names, str(data_root), dataset_name)
    if not go_path.exists():
        raise FileNotFoundError(f"GEARS did not create GO file for {dataset_name}: {go_path}")
    return go_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root",
        default=str(DEFAULT_GEARS_ROOT),
        help="Separate GEARS cache root where PertData downloads datasets and go.csv files.",
    )
    parser.add_argument(
        "--export-root",
        default=str(DEFAULT_EXPORT_ROOT),
        help="Directory where exported go_<dataset>.csv files should be written.",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=DATASETS,
        choices=DATASETS,
    )
    parser.add_argument(
        "--metadata-path",
        default=str(REPO_ROOT / "benchmark_runs" / "gears_go_fetch_metadata.json"),
    )
    args = parser.parse_args()

    data_root = Path(args.data_root)
    export_root = Path(args.export_root)
    metadata_path = Path(args.metadata_path)
    data_root.mkdir(parents=True, exist_ok=True)
    export_root.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    summary: list[dict[str, str | int]] = []
    for dataset_name in args.datasets:
        go_path = ensure_go_file(data_root, dataset_name)
        export_path = export_root / export_name(dataset_name)
        shutil.copy2(go_path, export_path)

        go_frame = pd.read_csv(go_path)
        summary.append(
            {
                "dataset": dataset_name,
                "gears_dataset_dir": str(data_root / dataset_name),
                "gears_go_path": str(go_path),
                "exported_go_path": str(export_path),
                "num_edges": int(len(go_frame)),
            }
        )
        print(
            f"[GEARS GO] dataset={dataset_name} edges={len(go_frame)} "
            f"exported={export_path}"
        )

    with open(metadata_path, "w") as handle:
        json.dump(summary, handle, indent=2)
    print(f"[GEARS GO] wrote metadata to {metadata_path}")


if __name__ == "__main__":
    main()
