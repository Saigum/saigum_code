from __future__ import annotations

import argparse
import json
from pathlib import Path

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA
import umap


REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = REPO_ROOT / "quick_analysis_outputs" / "delta_umaps"
MAX_CELLS_PER_PERT = 2000

DATASETS = {
    "adamson": REPO_ROOT / "datasets/adamson/adamson/perturb_processed_embeddings.h5ad",
    "dixit": REPO_ROOT / "datasets/dixit/dixit/perturb_processed_embeddings.h5ad",
    "norman": REPO_ROOT / "datasets/norman/norman/perturb_processed_embeddings.h5ad",
    "replogle_k562_essential": REPO_ROOT / "datasets/replogle_k562_essential/replogle_k562_essential/perturb_processed_embeddings.h5ad",
    "replogle_rpe1_essential": REPO_ROOT / "datasets/replogle_rpe1_essential/replogle_rpe1_essential/perturb_processed_embeddings.h5ad",
}


def to_numpy(x) -> np.ndarray:
    if sparse.issparse(x):
        return x.toarray()
    return np.asarray(x)


def primary_pert(condition: str) -> str:
    genes = [part for part in str(condition).split("+") if part.lower() != "ctrl"]
    return genes[0] if genes else "ctrl"


def is_single_gene(condition: str) -> bool:
    genes = [part for part in str(condition).split("+") if part.lower() != "ctrl"]
    return len(genes) <= 1


def choose_perts(adata: ad.AnnData, n: int = 5) -> list[str]:
    conds = adata.obs["condition"].astype(str)
    counts = conds.value_counts()
    candidates = [
        cond for cond in counts.index
        if cond != "ctrl" and is_single_gene(cond)
    ]
    return candidates[:n]


def build_all_pseudobulk_deltas(adata: ad.AnnData) -> tuple[np.ndarray, list[str]]:
    conds = adata.obs["condition"].astype(str)
    ctrl = to_numpy(adata[conds == "ctrl"].X)
    ctrl_mean = ctrl.mean(axis=0)

    delta_rows = [np.zeros_like(ctrl_mean)]
    labels = ["ctrl_global"]
    for cond in sorted(conds.unique()):
        if cond == "ctrl":
            continue
        mean_vec = to_numpy(adata[conds == cond].X).mean(axis=0)
        delta_rows.append(mean_vec - ctrl_mean)
        labels.append(cond)
    return np.vstack(delta_rows), labels


def fit_umap_like(points: np.ndarray) -> np.ndarray:
    # PCA to denoise before UMAP.
    n_components = max(2, min(50, points.shape[0] - 1, points.shape[1]))
    reduced = PCA(n_components=n_components, random_state=0).fit_transform(points)
    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=min(15, max(2, points.shape[0] - 1)),
        min_dist=0.25,
        metric="euclidean",
        random_state=0,
    )
    return reducer.fit_transform(reduced)


def plot_pseudobulk_space(dataset: str, adata: ad.AnnData, out_dir: Path) -> dict:
    points, labels = build_all_pseudobulk_deltas(adata)
    coords = fit_umap_like(points)

    fig, ax = plt.subplots(figsize=(8.5, 7))
    ctrl_mask = np.array(labels) == "ctrl_global"
    pert_mask = ~ctrl_mask

    ax.scatter(
        coords[pert_mask, 0],
        coords[pert_mask, 1],
        s=24,
        c="#4C78A8",
        alpha=0.65,
        label="Pseudobulk perturbation deltas",
    )
    ax.scatter(
        coords[ctrl_mask, 0],
        coords[ctrl_mask, 1],
        s=130,
        c="#111111",
        marker="X",
        label="Global control pseudobulk",
        zorder=4,
    )

    for idx, label in enumerate(labels):
        if label == "ctrl_global":
            continue
        if idx % max(1, len(labels) // 20) == 0:
            ax.text(coords[idx, 0], coords[idx, 1], primary_pert(label), fontsize=6, alpha=0.75)

    ax.set_title(f"{dataset}: UMAP of Pseudobulk Deltas")
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.legend(frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(out_dir / f"{dataset}_pseudobulk_delta_umap.png", dpi=220)
    plt.close(fig)

    return {
        "n_points": int(points.shape[0]),
        "n_perturbations": int(points.shape[0] - 1),
    }


def plot_selected_clouds(dataset: str, adata: ad.AnnData, out_dir: Path) -> dict:
    conds = adata.obs["condition"].astype(str)
    ctrl = to_numpy(adata[conds == "ctrl"].X)
    ctrl_mean = ctrl.mean(axis=0)
    selected = choose_perts(adata, n=5)

    point_blocks: list[np.ndarray] = [np.zeros((1, ctrl_mean.shape[0]), dtype=np.float32)]
    names = [("ctrl_global", "control", "control")]
    rng = np.random.default_rng(0)
    for pert in selected:
        cell_block = to_numpy(adata[conds == pert].X) - ctrl_mean
        if cell_block.shape[0] > MAX_CELLS_PER_PERT:
            keep = rng.choice(cell_block.shape[0], size=MAX_CELLS_PER_PERT, replace=False)
            cell_block = cell_block[keep]
        point_blocks.append(cell_block)
        names.extend([(pert, "cell_delta", "cloud")] * cell_block.shape[0])
        pseudo = cell_block.mean(axis=0, keepdims=True)
        point_blocks.append(pseudo)
        names.append((pert, "pseudobulk_delta", "pseudo"))

    all_points = np.vstack(point_blocks)
    coords = fit_umap_like(all_points)

    cloud_palette = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2"]
    pseudo_palette = ["#1F3B75", "#9E4A00", "#1F6D1F", "#9C1F2F", "#2E6F6A"]
    pert_to_cloud = {pert: cloud_palette[i] for i, pert in enumerate(selected)}
    pert_to_pseudo = {pert: pseudo_palette[i] for i, pert in enumerate(selected)}

    fig, ax = plt.subplots(figsize=(9.5, 7.5))
    ax.scatter(coords[0, 0], coords[0, 1], s=150, c="#111111", marker="X", label="Global control pseudobulk", zorder=5)

    start = 1
    legend_done = set()
    for pert in selected:
        cell_mask = np.array([name == pert and kind == "cell_delta" for name, kind, _ in names])
        pseudo_mask = np.array([name == pert and kind == "pseudobulk_delta" for name, kind, _ in names])
        ax.scatter(
            coords[cell_mask, 0],
            coords[cell_mask, 1],
            s=12,
            alpha=0.28,
            c=pert_to_cloud[pert],
            label=f"{pert} cell deltas" if pert not in legend_done else None,
        )
        ax.scatter(
            coords[pseudo_mask, 0],
            coords[pseudo_mask, 1],
            s=120,
            c=pert_to_pseudo[pert],
            edgecolor="white",
            linewidth=0.8,
            marker="D",
            label=f"{pert} pseudobulk delta" if pert not in legend_done else None,
            zorder=4,
        )
        legend_done.add(pert)

    ax.set_title(f"{dataset}: 5 Perturbations, Cell Deltas vs Pseudobulk Delta")
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.tight_layout()
    fig.savefig(out_dir / f"{dataset}_selected_delta_clouds_umap.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    return {
        "selected_perturbations": selected,
        "max_cells_per_perturbation": MAX_CELLS_PER_PERT,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="*", default=list(DATASETS.keys()))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    summary = {}

    for dataset in args.datasets:
        path = DATASETS[dataset]
        out_dir = OUTPUT_ROOT / dataset
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"[delta_umap] loading {dataset} from {path}")
        try:
            adata = ad.read_h5ad(path)
            summary[dataset] = {}
            summary[dataset]["pseudobulk_plot"] = plot_pseudobulk_space(dataset, adata, out_dir)
            summary[dataset]["selected_cloud_plot"] = plot_selected_clouds(dataset, adata, out_dir)
            print(f"[delta_umap] finished {dataset}")
        except Exception as exc:
            summary[dataset] = {"error": str(exc)}
            print(f"[delta_umap] failed {dataset}: {exc}")

    with open(OUTPUT_ROOT / "summary.json", "w") as fp:
        json.dump(summary, fp, indent=2)


if __name__ == "__main__":
    main()
