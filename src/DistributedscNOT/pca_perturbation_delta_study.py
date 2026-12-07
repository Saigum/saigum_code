from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


DEFAULT_CACHE_DIR = Path("classic_ml_delta_prediction_outputs/delta_cache")
DEFAULT_OUTPUT_DIR = Path("perturbation_delta_pca_study")


def load_cache(path: Path) -> tuple[str, list[str], list[str], np.ndarray, list[list[int]]]:
    dataset = path.name.replace("_single_gene_deltas.npz", "")
    data = np.load(path, allow_pickle=True)
    genes = [str(x) for x in data["genes"]]
    cell_types = [str(x) for x in data["cell_types"]]
    deltas = data["deltas"].astype(np.float32)
    de_indices = [json.loads(str(x)) for x in data["de_indices_json"]]
    return dataset, genes, cell_types, deltas, de_indices


def n_components_for_90(cumulative: np.ndarray) -> int | None:
    hits = np.where(cumulative >= 0.90)[0]
    if len(hits) == 0:
        return None
    return int(hits[0] + 1)


def run_pca(matrix: np.ndarray) -> tuple[PCA, np.ndarray]:
    n_components = min(matrix.shape[0], matrix.shape[1])
    pca = PCA(n_components=n_components, svd_solver="full")
    scores = pca.fit_transform(matrix)
    return pca, scores


def save_variance_plot(
    path: Path,
    explained: np.ndarray,
    cumulative: np.ndarray,
    title: str,
    max_plot_pcs: int,
) -> None:
    n = min(max_plot_pcs, len(explained))
    x = np.arange(1, n + 1)
    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.bar(x, explained[:n], color="#4C78A8", alpha=0.8, label="Individual")
    ax1.set_xlabel("Principal component")
    ax1.set_ylabel("Explained variance ratio")
    ax1.set_xticks(x)
    ax1.grid(axis="y", alpha=0.25)

    ax2 = ax1.twinx()
    ax2.plot(x, cumulative[:n], color="#F58518", marker="o", label="Cumulative")
    ax2.axhline(0.90, color="#333333", linestyle="--", linewidth=1)
    ax2.set_ylabel("Cumulative explained variance")
    ax2.set_ylim(0, 1.02)

    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(handles1 + handles2, labels1 + labels2, frameon=False, loc="best")
    ax1.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_pc_scatter(
    path: Path,
    scores: np.ndarray,
    genes: list[str],
    title: str,
    explained: np.ndarray,
) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(scores[:, 0], scores[:, 1], s=18, alpha=0.75, color="#4C78A8")
    ax.set_xlabel(f"PC1 ({explained[0] * 100:.1f}%)")
    ax.set_ylabel(f"PC2 ({explained[1] * 100:.1f}%)")
    ax.set_title(title)
    ax.grid(alpha=0.2)

    # Label only the most extreme points to keep plots readable.
    if len(genes) <= 120:
        label_indices = range(len(genes))
    else:
        radius = np.sqrt(scores[:, 0] ** 2 + scores[:, 1] ** 2)
        label_indices = np.argsort(radius)[-25:]
    for idx in label_indices:
        ax.text(scores[idx, 0], scores[idx, 1], genes[idx], fontsize=6, alpha=0.8)

    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def write_scores(path: Path, genes: list[str], scores: np.ndarray, n_pcs: int = 20) -> None:
    n = min(n_pcs, scores.shape[1])
    with path.open("w", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["gene"] + [f"PC{i}" for i in range(1, n + 1)])
        for gene, row in zip(genes, scores):
            writer.writerow([gene] + [f"{float(value):.8g}" for value in row[:n]])


def analyze_representation(
    dataset: str,
    cell_type: str,
    representation: str,
    genes: list[str],
    matrix: np.ndarray,
    output_dir: Path,
    max_plot_pcs: int,
) -> dict[str, object]:
    rep_dir = output_dir / dataset / cell_type / representation
    rep_dir.mkdir(parents=True, exist_ok=True)

    pca, scores = run_pca(matrix)
    explained = pca.explained_variance_ratio_
    cumulative = np.cumsum(explained)
    n90 = n_components_for_90(cumulative)

    np.save(rep_dir / "explained_variance_ratio.npy", explained)
    np.save(rep_dir / "pca_scores.npy", scores)
    write_scores(rep_dir / "pca_scores_first20.csv", genes, scores, n_pcs=max_plot_pcs)
    save_variance_plot(
        rep_dir / "explained_variance_first20.png",
        explained,
        cumulative,
        f"{dataset} {cell_type} {representation}: PCA variance",
        max_plot_pcs=max_plot_pcs,
    )
    save_pc_scatter(
        rep_dir / "pc1_pc2_scatter.png",
        scores,
        genes,
        f"{dataset} {cell_type} {representation}: perturbations in PC space",
        explained,
    )

    return {
        "dataset": dataset,
        "cell_type": cell_type,
        "representation": representation,
        "n_perturbations": matrix.shape[0],
        "n_features": matrix.shape[1],
        "n_components_total": len(explained),
        "n_components_90pct": n90 if n90 is not None else "",
        "variance_pc1": float(explained[0]) if len(explained) else "",
        "variance_pc2": float(explained[1]) if len(explained) > 1 else "",
        "variance_first20": float(cumulative[min(max_plot_pcs, len(cumulative)) - 1]),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PCA study for perturbation pseudobulk delta matrices."
    )
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max-plot-pcs", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for cache_path in sorted(args.cache_dir.glob("*_single_gene_deltas.npz")):
        dataset, genes, cell_types, deltas, de_indices = load_cache(cache_path)
        for cell_type in sorted(set(cell_types)):
            idx = [i for i, ct in enumerate(cell_types) if ct == cell_type]
            cell_genes = [genes[i] for i in idx]
            cell_deltas = deltas[idx]
            cell_de_union = sorted({j for i in idx for j in de_indices[i]})

            print(f"{dataset}/{cell_type}: all genes PCA {cell_deltas.shape}", flush=True)
            rows.append(
                analyze_representation(
                    dataset,
                    cell_type,
                    "all_genes",
                    cell_genes,
                    cell_deltas,
                    args.output_dir,
                    args.max_plot_pcs,
                )
            )

            if cell_de_union:
                de_matrix = cell_deltas[:, cell_de_union]
                print(
                    f"{dataset}/{cell_type}: DE-union PCA {de_matrix.shape}",
                    flush=True,
                )
                rows.append(
                    analyze_representation(
                        dataset,
                        cell_type,
                        "de_gene_union",
                        cell_genes,
                        de_matrix,
                        args.output_dir,
                        args.max_plot_pcs,
                    )
                )
            else:
                rows.append(
                    {
                        "dataset": dataset,
                        "cell_type": cell_type,
                        "representation": "de_gene_union",
                        "n_perturbations": len(idx),
                        "n_features": 0,
                        "n_components_total": 0,
                        "n_components_90pct": "",
                        "variance_pc1": "",
                        "variance_pc2": "",
                        "variance_first20": "",
                    }
                )

    with (args.output_dir / "pca_summary.csv").open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved PCA study outputs to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
