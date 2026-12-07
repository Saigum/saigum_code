from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.model_selection import ShuffleSplit

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


DEFAULT_CACHE_DIR = Path("classic_ml_delta_prediction_outputs/delta_cache")
DEFAULT_OUTPUT_DIR = Path("pca_holdout_pc_sweep_outputs")
DEFAULT_PC_COUNTS = [1, 2, 4, 8, 16, 20, 24, 28, 32]


def load_cache(path: Path) -> tuple[str, list[str], list[str], np.ndarray]:
    dataset = path.name.replace("_single_gene_deltas.npz", "")
    data = np.load(path, allow_pickle=True)
    return (
        dataset,
        [str(x) for x in data["genes"]],
        [str(x) for x in data["cell_types"]],
        data["deltas"].astype(np.float32),
    )


def pcc(pred: np.ndarray, true: np.ndarray) -> float:
    pred = np.asarray(pred, dtype=np.float64)
    true = np.asarray(true, dtype=np.float64)
    pred = pred - pred.mean()
    true = true - true.mean()
    denom = np.linalg.norm(pred) * np.linalg.norm(true)
    if denom == 0:
        return float("nan")
    return float(np.dot(pred, true) / denom)


def mse(pred: np.ndarray, true: np.ndarray) -> float:
    return float(np.mean((pred - true) ** 2))


def r2_vector(pred: np.ndarray, true: np.ndarray, baseline: np.ndarray) -> float:
    numerator = float(np.sum((pred - true) ** 2))
    denominator = float(np.sum((baseline - true) ** 2))
    if denominator == 0:
        return float("nan")
    return 1.0 - numerator / denominator


def finite_mean(values: list[float]) -> float:
    arr = np.array(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(arr.mean()) if len(arr) else float("nan")


def finite_median(values: list[float]) -> float:
    arr = np.array(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(np.median(arr)) if len(arr) else float("nan")


def reconstruct_from_first_pcs(
    pca: PCA,
    test_deltas: np.ndarray,
    n_pcs: int,
) -> tuple[np.ndarray, np.ndarray]:
    centered = test_deltas - pca.mean_
    components = pca.components_[:n_pcs]
    scores = centered @ components.T
    reconstructed = scores @ components + pca.mean_
    return reconstructed.astype(np.float32), scores.astype(np.float32)


def save_metric_plot(
    path: Path,
    rows: list[dict[str, object]],
    metric: str,
    ylabel: str,
    title: str,
) -> None:
    xs = [int(row["n_pcs"]) for row in rows]
    ys = [float(row[metric]) for row in rows]
    fig, ax = plt.subplots(figsize=(7, 4.8))
    ax.plot(xs, ys, marker="o", color="#4C78A8")
    ax.set_xlabel("Number of PCs")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_xticks(xs)
    ax.grid(alpha=0.25)
    if "mse" in metric:
        ax.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_combined_plot(path: Path, rows: list[dict[str, object]], title: str) -> None:
    xs = [int(row["n_pcs"]) for row in rows]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5))
    plots = [
        ("mean_pcc", "Mean PCC"),
        ("mean_r2_vs_train_mean", "Mean R2 vs train mean"),
        ("mean_mse", "Mean MSE"),
        ("train_variance_explained", "Train variance explained"),
    ]
    for ax, (metric, label) in zip(axes.ravel(), plots):
        ys = [float(row[metric]) for row in rows]
        ax.plot(xs, ys, marker="o", color="#4C78A8")
        ax.set_title(label)
        ax.set_xlabel("Number of PCs")
        ax.set_ylabel(label)
        ax.set_xticks(xs)
        ax.grid(alpha=0.25)
        if "MSE" in label:
            ax.set_ylim(bottom=0)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def run_dataset_cell_type(
    dataset: str,
    cell_type: str,
    genes: list[str],
    deltas: np.ndarray,
    pc_counts: list[int],
    train_fraction: float,
    seed: int,
    output_dir: Path,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    train_size = int(round(len(genes) * train_fraction))
    train_size = max(2, min(train_size, len(genes) - 1))
    splitter = ShuffleSplit(n_splits=1, train_size=train_size, random_state=seed)
    train_idx, test_idx = next(splitter.split(np.arange(len(genes))))
    train_deltas = deltas[train_idx]
    test_deltas = deltas[test_idx]
    baseline = train_deltas.mean(axis=0)
    max_valid_pcs = min(max(pc_counts), len(train_idx), deltas.shape[1])

    pca = PCA(n_components=max_valid_pcs, svd_solver="full")
    pca.fit(train_deltas)
    cumulative_variance = np.cumsum(pca.explained_variance_ratio_)

    outdir = output_dir / dataset / cell_type
    outdir.mkdir(parents=True, exist_ok=True)
    np.save(outdir / "train_indices.npy", train_idx)
    np.save(outdir / "heldout_indices.npy", test_idx)
    np.save(outdir / "explained_variance_ratio.npy", pca.explained_variance_ratio_)

    per_gene_rows = []
    summary_rows = []
    for requested_pcs in pc_counts:
        if requested_pcs > max_valid_pcs:
            continue
        reconstructed, scores = reconstruct_from_first_pcs(pca, test_deltas, requested_pcs)
        np.save(outdir / f"heldout_scores_pc{requested_pcs}.npy", scores)

        pcc_values = []
        mse_values = []
        r2_values = []
        for local_idx, original_idx in enumerate(test_idx):
            pred = reconstructed[local_idx]
            true = test_deltas[local_idx]
            row = {
                "dataset": dataset,
                "cell_type": cell_type,
                "gene": genes[original_idx],
                "n_train": len(train_idx),
                "n_test": len(test_idx),
                "n_pcs": requested_pcs,
                "pcc": pcc(pred, true),
                "mse": mse(pred, true),
                "r2_vs_train_mean": r2_vector(pred, true, baseline),
            }
            per_gene_rows.append(row)
            pcc_values.append(float(row["pcc"]))
            mse_values.append(float(row["mse"]))
            r2_values.append(float(row["r2_vs_train_mean"]))

        summary_rows.append(
            {
                "dataset": dataset,
                "cell_type": cell_type,
                "n_perturbations": len(genes),
                "n_train": len(train_idx),
                "n_test": len(test_idx),
                "n_pcs": requested_pcs,
                "train_fraction": train_fraction,
                "mean_pcc": finite_mean(pcc_values),
                "median_pcc": finite_median(pcc_values),
                "mean_mse": finite_mean(mse_values),
                "median_mse": finite_median(mse_values),
                "mean_r2_vs_train_mean": finite_mean(r2_values),
                "median_r2_vs_train_mean": finite_median(r2_values),
                "train_variance_explained": float(cumulative_variance[requested_pcs - 1]),
            }
        )

    with (outdir / "pc_sweep_per_gene_metrics.csv").open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(per_gene_rows[0].keys()))
        writer.writeheader()
        writer.writerows(per_gene_rows)

    with (outdir / "pc_sweep_summary.csv").open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    save_combined_plot(
        outdir / "pc_sweep_metrics_combined.png",
        summary_rows,
        f"{dataset} {cell_type}: held-out reconstruction vs PCs",
    )
    save_metric_plot(
        outdir / "pc_sweep_mean_pcc.png",
        summary_rows,
        "mean_pcc",
        "Mean PCC",
        f"{dataset} {cell_type}: Mean PCC vs PCs",
    )
    save_metric_plot(
        outdir / "pc_sweep_mean_mse.png",
        summary_rows,
        "mean_mse",
        "Mean MSE",
        f"{dataset} {cell_type}: Mean MSE vs PCs",
    )
    save_metric_plot(
        outdir / "pc_sweep_mean_r2.png",
        summary_rows,
        "mean_r2_vs_train_mean",
        "Mean R2 vs train mean",
        f"{dataset} {cell_type}: Mean R2 vs PCs",
    )
    save_metric_plot(
        outdir / "pc_sweep_train_variance.png",
        summary_rows,
        "train_variance_explained",
        "Train variance explained",
        f"{dataset} {cell_type}: Train variance explained vs PCs",
    )
    return per_gene_rows, summary_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sweep PCA component counts for held-out perturbation reconstruction."
    )
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--pc-counts", type=int, nargs="+", default=DEFAULT_PC_COUNTS)
    parser.add_argument("--train-fraction", type=float, default=0.70)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pc_counts = sorted(set(args.pc_counts))
    if any(pc < 1 for pc in pc_counts):
        raise ValueError("--pc-counts must be positive")

    all_gene_rows = []
    all_summary_rows = []
    for cache_path in sorted(args.cache_dir.glob("*_single_gene_deltas.npz")):
        dataset, genes, cell_types, deltas = load_cache(cache_path)
        for cell_type in sorted(set(cell_types)):
            idx = [i for i, ct in enumerate(cell_types) if ct == cell_type]
            cell_genes = [genes[i] for i in idx]
            cell_deltas = deltas[idx]
            if len(cell_genes) < 3:
                continue
            gene_rows, summary_rows = run_dataset_cell_type(
                dataset=dataset,
                cell_type=cell_type,
                genes=cell_genes,
                deltas=cell_deltas,
                pc_counts=pc_counts,
                train_fraction=args.train_fraction,
                seed=args.seed,
                output_dir=args.output_dir,
            )
            all_gene_rows.extend(gene_rows)
            all_summary_rows.extend(summary_rows)
            valid_pcs = ",".join(str(row["n_pcs"]) for row in summary_rows)
            print(f"{dataset}/{cell_type}: completed PCs {valid_pcs}", flush=True)

    with (args.output_dir / "pc_sweep_all_per_gene_metrics.csv").open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(all_gene_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_gene_rows)

    with (args.output_dir / "pc_sweep_summary.csv").open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(all_summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_summary_rows)

    print(f"Saved outputs to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
