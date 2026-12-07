from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import anndata as ad
import numpy as np
from sklearn.model_selection import KFold

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")


DEFAULT_DATASETS_DIR = Path("datasets")
DEFAULT_OUTPUT_DIR = Path("classic_ml_delta_prediction_outputs")


def parse_perturbation(condition: str) -> tuple[str, ...]:
    genes = []
    for piece in str(condition).split("+"):
        piece = piece.strip()
        if not piece:
            continue
        if piece.lower() in {"ctrl", "control", "non-targeting", "nt"}:
            continue
        genes.append(piece.upper())
    return tuple(genes)


def is_control_value(value: object) -> bool:
    return str(value).strip().lower() in {"1", "true", "control", "ctrl"}


def get_column(adata: ad.AnnData, candidates: list[str]) -> str:
    for candidate in candidates:
        if candidate in adata.obs:
            return candidate
    raise KeyError(f"Could not find any of these columns in obs: {candidates}")


def dense_mean(matrix) -> np.ndarray:
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()
    return np.asarray(matrix, dtype=np.float32).mean(axis=0)


def pcc(pred: np.ndarray, true: np.ndarray) -> float:
    pred = np.asarray(pred, dtype=np.float64)
    true = np.asarray(true, dtype=np.float64)
    mask = np.isfinite(pred) & np.isfinite(true)
    if mask.sum() < 2:
        return float("nan")
    pred = pred[mask] - pred[mask].mean()
    true = true[mask] - true[mask].mean()
    denom = np.linalg.norm(pred) * np.linalg.norm(true)
    if denom == 0:
        return float("nan")
    return float(np.dot(pred, true) / denom)


def mse(pred: np.ndarray, true: np.ndarray) -> float:
    return float(np.mean((np.asarray(pred) - np.asarray(true)) ** 2))


def load_embedding_dict(embedding_file: Path) -> dict[str, np.ndarray]:
    import torch

    obj = torch.load(embedding_file, map_location="cpu")
    embeddings = obj["embeddings"]
    if isinstance(embeddings, torch.Tensor):
        embeddings = embeddings.detach().cpu().float().numpy()
    else:
        embeddings = np.asarray(embeddings, dtype=np.float32)
    return {
        str(name).upper(): embeddings[idx].astype(np.float32)
        for idx, name in enumerate(obj["objects"])
    }


def load_gene_embeddings(
    genes: list[str],
    embedding_dict: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    present = np.array([gene in embedding_dict for gene in genes], dtype=bool)
    if not present.any():
        return np.empty((0, 0), dtype=np.float32), present
    embedding_dim = len(next(iter(embedding_dict.values())))
    embeddings = np.zeros((len(genes), embedding_dim), dtype=np.float32)
    for idx, gene in enumerate(genes):
        if gene in embedding_dict:
            embeddings[idx] = embedding_dict[gene]
    return embeddings, present


def de_ids_to_indices(adata: ad.AnnData, de_ids: list[str]) -> list[int]:
    candidates = {
        "var_names": {str(value).upper(): idx for idx, value in enumerate(adata.var_names)}
    }
    if "gene_name" in adata.var:
        candidates["gene_name"] = {
            str(value).upper(): idx for idx, value in enumerate(adata.var["gene_name"])
        }
    if "ensembl_id" in adata.var:
        candidates["ensembl_id"] = {
            str(value).upper(): idx for idx, value in enumerate(adata.var["ensembl_id"])
        }

    best_indices: list[int] = []
    best_hits = -1
    upper_ids = [str(value).upper() for value in de_ids]
    for mapping in candidates.values():
        indices = [mapping[value] for value in upper_ids if value in mapping]
        if len(indices) > best_hits:
            best_hits = len(indices)
            best_indices = indices
    return sorted(set(best_indices))


def discover_dataset_files(datasets_dir: Path) -> list[Path]:
    return sorted(datasets_dir.glob("*/*/perturb_processed_embeddings.h5ad"))


def build_delta_cache(
    h5ad_path: Path,
    output_dir: Path,
    de_key: str,
) -> Path:
    dataset = h5ad_path.parent.name
    cache_dir = output_dir / "delta_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{dataset}_single_gene_deltas.npz"
    if cache_path.exists():
        return cache_path

    adata = ad.read_h5ad(h5ad_path, backed="r")
    try:
        condition_col = get_column(adata, ["condition"])
        condition_name_col = get_column(adata, ["condition_name", "condition"])
        cell_type_col = get_column(adata, ["cell_type"])
        control_col = get_column(adata, ["control"])
        de_dict = adata.uns.get(de_key, {})

        all_genes: list[str] = []
        all_cell_types: list[str] = []
        all_deltas: list[np.ndarray] = []
        all_de_indices: list[list[int]] = []

        obs = adata.obs
        control_mask = np.array([is_control_value(v) for v in obs[control_col]], dtype=bool)

        for cell_type in sorted(obs[cell_type_col].astype(str).unique()):
            cell_mask = obs[cell_type_col].astype(str).to_numpy() == cell_type
            cell_indices = np.where(cell_mask)[0]
            control_indices = cell_indices[control_mask[cell_indices]]
            if len(control_indices) == 0:
                continue

            control_mean = dense_mean(adata.X[control_indices, :])
            gene_to_deltas: dict[str, list[np.ndarray]] = {}
            gene_to_de_indices: dict[str, set[int]] = {}

            cell_obs = obs.iloc[cell_indices]
            for condition in sorted(cell_obs[condition_col].astype(str).unique()):
                perturbation = parse_perturbation(condition)
                if len(perturbation) != 1:
                    continue

                condition_mask = cell_obs[condition_col].astype(str).to_numpy() == condition
                condition_indices = cell_indices[condition_mask]
                if len(condition_indices) == 0:
                    continue

                delta = dense_mean(adata.X[condition_indices, :]) - control_mean
                gene = perturbation[0]
                gene_to_deltas.setdefault(gene, []).append(delta)

                condition_names = sorted(
                    obs.iloc[condition_indices][condition_name_col].astype(str).unique()
                )
                de_indices: set[int] = set()
                for condition_name in condition_names:
                    if condition_name in de_dict:
                        de_indices.update(
                            de_ids_to_indices(adata, list(map(str, de_dict[condition_name])))
                        )
                gene_to_de_indices.setdefault(gene, set()).update(de_indices)

            for gene in sorted(gene_to_deltas):
                all_genes.append(gene)
                all_cell_types.append(cell_type)
                all_deltas.append(np.mean(np.vstack(gene_to_deltas[gene]), axis=0))
                all_de_indices.append(sorted(gene_to_de_indices.get(gene, set())))

        deltas = np.vstack(all_deltas).astype(np.float32) if all_deltas else np.empty((0, adata.n_vars), dtype=np.float32)
        np.savez_compressed(
            cache_path,
            genes=np.array(all_genes, dtype=object),
            cell_types=np.array(all_cell_types, dtype=object),
            deltas=deltas,
            de_indices_json=np.array([json.dumps(v) for v in all_de_indices], dtype=object),
        )
        return cache_path
    finally:
        adata.file.close()


def load_delta_cache(cache_path: Path) -> tuple[list[str], list[str], np.ndarray, list[list[int]]]:
    data = np.load(cache_path, allow_pickle=True)
    return (
        [str(x) for x in data["genes"]],
        [str(x) for x in data["cell_types"]],
        data["deltas"].astype(np.float32),
        [json.loads(str(x)) for x in data["de_indices_json"]],
    )


def weighted_average(deltas: np.ndarray, similarities: np.ndarray) -> np.ndarray:
    weights = similarities.astype(np.float64)
    weights = weights - weights.min()
    if weights.sum() <= 0:
        weights = np.ones_like(weights)
    weights = weights / weights.sum()
    return (weights[:, None] * deltas).sum(axis=0).astype(np.float32)


def topk_neighbors(
    query_embedding: np.ndarray,
    bank_embeddings: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    similarities = bank_embeddings @ query_embedding
    kk = min(k, len(similarities))
    order = np.argsort(similarities)[-kk:][::-1]
    return order, similarities[order].astype(np.float32)


def make_features(
    query_embeddings: np.ndarray,
    bank_embeddings: np.ndarray,
    bank_deltas: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray], list[np.ndarray]]:
    features = []
    mean_predictions = []
    weighted_predictions = []
    neighbor_indices_all = []
    neighbor_similarities_all = []

    for query_embedding in query_embeddings:
        neighbor_indices, neighbor_similarities = topk_neighbors(
            query_embedding, bank_embeddings, k
        )
        neighbor_deltas = bank_deltas[neighbor_indices]
        mean_delta = neighbor_deltas.mean(axis=0).astype(np.float32)
        weighted_delta = weighted_average(neighbor_deltas, neighbor_similarities)
        similarity_features = np.zeros(k, dtype=np.float32)
        similarity_features[: len(neighbor_similarities)] = neighbor_similarities
        feature = np.concatenate(
            [query_embedding.astype(np.float32), mean_delta, weighted_delta, similarity_features]
        )
        features.append(feature)
        mean_predictions.append(mean_delta)
        weighted_predictions.append(weighted_delta)
        neighbor_indices_all.append(neighbor_indices)
        neighbor_similarities_all.append(neighbor_similarities)

    return (
        np.vstack(features).astype(np.float32),
        np.vstack(mean_predictions).astype(np.float32),
        np.vstack(weighted_predictions).astype(np.float32),
        neighbor_indices_all,
        neighbor_similarities_all,
    )


class DualRidgeRegressor:
    """Ridge regression in dual form, efficient when samples << features."""

    def __init__(self, alpha: float):
        self.alpha = alpha
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.y_mean_: np.ndarray | None = None
        self.x_train_: np.ndarray | None = None
        self.dual_coef_: np.ndarray | None = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> "DualRidgeRegressor":
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        self.mean_ = x.mean(axis=0)
        self.scale_ = x.std(axis=0)
        self.scale_[self.scale_ == 0] = 1.0
        x_scaled = (x - self.mean_) / self.scale_
        self.y_mean_ = y.mean(axis=0)
        y_centered = y - self.y_mean_
        kernel = x_scaled @ x_scaled.T
        kernel.flat[:: kernel.shape[0] + 1] += self.alpha
        self.dual_coef_ = np.linalg.solve(kernel, y_centered)
        self.x_train_ = x_scaled
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None or self.y_mean_ is None:
            raise RuntimeError("Model is not fit.")
        if self.x_train_ is None:
            raise RuntimeError("Model is not fit.")
        if self.dual_coef_ is None:
            raise RuntimeError("Model is not fit.")
        x = np.asarray(x, dtype=np.float64)
        x_scaled = (x - self.mean_) / self.scale_
        return (x_scaled @ self.x_train_.T @ self.dual_coef_ + self.y_mean_).astype(
            np.float32
        )


def evaluate_prediction(
    dataset: str,
    cell_type: str,
    fold: int,
    model_name: str,
    gene: str,
    pred: np.ndarray,
    true: np.ndarray,
    de_indices: list[int],
    neighbor_genes: list[str],
    neighbor_similarities: np.ndarray,
) -> dict[str, object]:
    de_pred = pred[de_indices] if de_indices else np.array([], dtype=np.float32)
    de_true = true[de_indices] if de_indices else np.array([], dtype=np.float32)
    return {
        "dataset": dataset,
        "cell_type": cell_type,
        "fold": fold,
        "model": model_name,
        "gene": gene,
        "pcc": pcc(pred, true),
        "mse": mse(pred, true),
        "pcc_de": pcc(de_pred, de_true) if len(de_indices) >= 2 else float("nan"),
        "mse_de": mse(de_pred, de_true) if len(de_indices) else float("nan"),
        "n_de_genes": len(de_indices),
        "neighbors": ";".join(neighbor_genes),
        "neighbor_similarities": ";".join(f"{float(v):.6g}" for v in neighbor_similarities),
    }


def summarize(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    groups: dict[tuple[str, str, str], list[dict[str, object]]] = {}
    for row in rows:
        groups.setdefault((row["dataset"], row["cell_type"], row["model"]), []).append(row)
    summary = []
    for (dataset, cell_type, model), group in sorted(groups.items()):
        summary_row = {
            "dataset": dataset,
            "cell_type": cell_type,
            "model": model,
            "n_predictions": len(group),
        }
        for metric in ["pcc", "mse", "pcc_de", "mse_de"]:
            values = np.array([float(row[metric]) for row in group], dtype=np.float64)
            values = values[np.isfinite(values)]
            summary_row[f"mean_{metric}"] = float(values.mean()) if len(values) else float("nan")
            summary_row[f"median_{metric}"] = float(np.median(values)) if len(values) else float("nan")
        summary.append(summary_row)
    return summary


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run_cv_for_cell_type(
    dataset: str,
    cell_type: str,
    genes: list[str],
    deltas: np.ndarray,
    de_indices: list[list[int]],
    embeddings: np.ndarray,
    k: int,
    folds: int,
    seed: int,
    ridge_alpha: float,
) -> list[dict[str, object]]:
    n = len(genes)
    if n < 3:
        return []
    n_splits = min(folds, n)
    rows = []
    splitter = KFold(n_splits=n_splits, shuffle=True, random_state=seed)

    for fold, (train_idx, test_idx) in enumerate(splitter.split(np.arange(n)), start=1):
        train_embeddings = embeddings[train_idx]
        train_deltas = deltas[train_idx]

        train_features = []
        for local_i, original_i in enumerate(train_idx):
            bank_mask = np.ones(len(train_idx), dtype=bool)
            bank_mask[local_i] = False
            if not bank_mask.any():
                continue
            x, _, _, _, _ = make_features(
                embeddings[original_i : original_i + 1],
                train_embeddings[bank_mask],
                train_deltas[bank_mask],
                k=k,
            )
            train_features.append(x[0])
        usable_train_idx = train_idx[: len(train_features)]
        # The loop above preserves order except impossible one-sample folds, which are skipped.
        y_train = deltas[usable_train_idx]
        x_train = np.vstack(train_features).astype(np.float32)

        test_features, mean_preds, weighted_preds, neighbor_indices, neighbor_sims = make_features(
            embeddings[test_idx], train_embeddings, train_deltas, k=k
        )

        ridge = DualRidgeRegressor(alpha=ridge_alpha)
        ridge.fit(x_train, y_train)
        ridge_preds = ridge.predict(test_features).astype(np.float32)

        for local_test_i, original_i in enumerate(test_idx):
            neighbor_original_idx = train_idx[neighbor_indices[local_test_i]]
            neighbor_genes = [genes[idx] for idx in neighbor_original_idx]
            true = deltas[original_i]

            rows.append(
                evaluate_prediction(
                    dataset,
                    cell_type,
                    fold,
                    "knn_mean",
                    genes[original_i],
                    mean_preds[local_test_i],
                    true,
                    de_indices[original_i],
                    neighbor_genes,
                    neighbor_sims[local_test_i],
                )
            )
            rows.append(
                evaluate_prediction(
                    dataset,
                    cell_type,
                    fold,
                    "knn_weighted",
                    genes[original_i],
                    weighted_preds[local_test_i],
                    true,
                    de_indices[original_i],
                    neighbor_genes,
                    neighbor_sims[local_test_i],
                )
            )
            rows.append(
                evaluate_prediction(
                    dataset,
                    cell_type,
                    fold,
                    "ridge_embedding_neighbor_features",
                    genes[original_i],
                    ridge_preds[local_test_i],
                    true,
                    de_indices[original_i],
                    neighbor_genes,
                    neighbor_sims[local_test_i],
                )
            )

    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Five-fold classic ML benchmark for predicting unseen gene perturbation "
            "deltas from embedding-nearest training deltas."
        )
    )
    parser.add_argument("--datasets-dir", type=Path, default=DEFAULT_DATASETS_DIR)
    parser.add_argument("--embedding-file", type=Path, default=Path("hig2vec_human_1000dim.pth"))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ridge-alpha", type=float, default=10.0)
    parser.add_argument("--de-key", default="top_non_dropout_de_20")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.k < 1:
        raise ValueError("--k must be at least 1")
    if args.folds < 2:
        raise ValueError("--folds must be at least 2")

    embedding_dict = load_embedding_dict(args.embedding_file)
    all_rows: list[dict[str, object]] = []

    for h5ad_path in discover_dataset_files(args.datasets_dir):
        dataset = h5ad_path.parent.name
        print(f"{dataset}: building/loading delta cache", flush=True)
        cache_path = build_delta_cache(h5ad_path, args.output_dir, de_key=args.de_key)
        genes, cell_types, deltas, de_indices = load_delta_cache(cache_path)
        embeddings, present = load_gene_embeddings(genes, embedding_dict)
        if not present.any():
            print(f"  skipped: no embedding coverage", flush=True)
            continue

        for cell_type in sorted(set(cell_types)):
            mask = np.array(
                [ct == cell_type and present[idx] for idx, ct in enumerate(cell_types)],
                dtype=bool,
            )
            idx = np.where(mask)[0]
            if len(idx) < 3:
                print(f"  {cell_type}: skipped, only {len(idx)} embedded genes", flush=True)
                continue

            print(f"  {cell_type}: {len(idx)} genes, 5-fold CV", flush=True)
            rows = run_cv_for_cell_type(
                dataset=dataset,
                cell_type=cell_type,
                genes=[genes[i] for i in idx],
                deltas=deltas[idx],
                de_indices=[de_indices[i] for i in idx],
                embeddings=embeddings[idx],
                k=args.k,
                folds=args.folds,
                seed=args.seed,
                ridge_alpha=args.ridge_alpha,
            )
            all_rows.extend(rows)

    if not all_rows:
        raise RuntimeError("No CV rows were produced.")

    write_csv(args.output_dir / "per_gene_cv_metrics.csv", all_rows)
    summary_rows = summarize(all_rows)
    write_csv(args.output_dir / "cv_summary.csv", summary_rows)
    print(f"Saved outputs to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
