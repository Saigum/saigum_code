#!/usr/bin/env python3
"""
full_w2_expression_perturbation_experiment.py

End-to-end Wasserstein-2 experiment on AnnData expression matrices.

What it does
------------
For each non-control condition in adata.obs["condition"]:

1. Extract that condition's full cell-expression matrix X_cond
2. Create synthetic perturbations of X_cond
3. Evaluate W2(X_cond, X_cond_perturbed) using POT's ot.emd2
4. Save per-condition results and averages across conditions

Important design choices
------------------------
- NO subsampling anywhere
- W2 is ALWAYS computed in expression space
- Some perturbations are generated using PCA directions, but are mapped back to
  expression space before evaluation
- Perturbation magnitude is quantified relative to the original expression:
      ||delta_i||_2 / ||x_i||_2
  and targeted via:
      ||delta_i||_2 = magnitude_rel * ||x_i||_2
  whenever applicable

Outputs
-------
<output_prefix>_detailed.csv
<output_prefix>_summary.csv
<output_prefix>_meta.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from scipy.stats import median_abs_deviation
from sklearn.decomposition import PCA
from sklearn.metrics import pairwise_distances
import ot as pot


EPS = 1e-8


# -----------------------------
# Basic utilities
# -----------------------------
def parse_floats(s: str):
    return [float(x.strip()) for x in s.split(",") if x.strip()]


def parse_ints(s: str):
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def to_dense(X):
    if sparse.issparse(X):
        return X.toarray()
    return np.asarray(X)


def is_outlier_vector(v: np.ndarray, nmads: float = 5.0):
    med = np.median(v)
    mad = median_abs_deviation(v, scale=1.0)
    if mad < EPS:
        return np.zeros_like(v, dtype=bool)
    return np.abs(v - med) > nmads * mad


def apply_class_like_qc(adata):
    """
    Mimics the QC pattern in your dataset class.
    """
    adata = adata.copy()

    if "n_genes_by_counts" not in adata.obs or "total_counts" not in adata.obs:
        sc.pp.calculate_qc_metrics(adata, percent_top=None, log1p=False, inplace=True)

    outlier_mask = (
        is_outlier_vector(np.asarray(adata.obs["n_genes_by_counts"]), nmads=5)
        | is_outlier_vector(np.asarray(adata.obs["total_counts"]), nmads=5)
    )
    return adata[~outlier_mask].copy()


def maybe_clip(X, clip_min=None):
    if clip_min is None:
        return X
    return np.maximum(X, clip_min)


# -----------------------------
# Wasserstein-2 with POT
# -----------------------------
def wass2(
    p,
    q,
    weights1=None,
    weights2=None,
    return_matrix=False,
    metric="sqeuclidean",
    numItermax=10_000_000,
):
    """
    Compute W2 using POT's emd2, matching your reference style.

    p, q are point clouds of shape (n_cells, n_genes).
    Distance is computed in EXPRESSION SPACE.
    """
    p = p.toarray() if sparse.issparse(p) else np.asarray(p)
    q = q.toarray() if sparse.issparse(q) else np.asarray(q)

    if weights1 is None:
        p_weights = np.ones(len(p), dtype=np.float64) / len(p)
    else:
        weights1 = np.asarray(weights1, dtype=np.float64)
        p_weights = weights1 / weights1.sum()

    if weights2 is None:
        q_weights = np.ones(len(q), dtype=np.float64) / len(q)
    else:
        weights2 = np.asarray(weights2, dtype=np.float64)
        q_weights = weights2 / weights2.sum()

    pairwise_dist = np.ascontiguousarray(
        pairwise_distances(p, Y=q, metric=metric, n_jobs=-1),
        dtype=np.float64,
    )

    result = pot.emd2(
        p_weights,
        q_weights,
        pairwise_dist,
        numItermax=numItermax,
        return_matrix=return_matrix,
    )

    if return_matrix:
        square_emd, log_dict = result
        return float(np.sqrt(square_emd)), pairwise_dist, log_dict
    else:
        return float(np.sqrt(result)), pairwise_dist


# -----------------------------
# Relative perturbation metrics
# -----------------------------
def relative_perturbation_metrics(X, delta):
    base_l2 = np.linalg.norm(X, axis=1) + EPS
    delta_l2 = np.linalg.norm(delta, axis=1)

    rel_l2 = delta_l2 / base_l2
    rel_abs = np.mean(np.abs(delta), axis=1) / (np.mean(np.abs(X), axis=1) + EPS)

    return {
        "mean_relative_l2_change": float(rel_l2.mean()),
        "median_relative_l2_change": float(np.median(rel_l2)),
        "std_relative_l2_change": float(rel_l2.std(ddof=0)),
        "mean_relative_abs_change": float(rel_abs.mean()),
        "median_relative_abs_change": float(np.median(rel_abs)),
    }


def cost_matrix_stats(M):
    row_mins = M.min(axis=1)
    col_mins = M.min(axis=0)
    return {
        "cost_mean": float(M.mean()),
        "cost_min": float(M.min()),
        "cost_max": float(M.max()),
        "row_min_mean": float(row_mins.mean()),
        "row_min_median": float(np.median(row_mins)),
        "col_min_mean": float(col_mins.mean()),
        "col_min_median": float(np.median(col_mins)),
    }


# -----------------------------
# Dataset-level geometry
# -----------------------------
def get_noncontrol_conditions(adata, control_label="ctrl"):
    cond = adata.obs["condition"].astype(str).values
    unique = pd.unique(cond)
    return [c for c in unique if c.lower() != control_label.lower()]


def compute_global_stats_and_pca(adata_nonctrl, n_pcs):
    X = to_dense(adata_nonctrl.X).astype(np.float64)

    mean_vec = X.mean(axis=0)
    mean_norm = np.linalg.norm(mean_vec)
    if mean_norm < EPS:
        raise ValueError("Global mean vector norm is ~0; cannot define mean direction.")
    mean_dir = mean_vec / mean_norm

    gene_scale = X.std(axis=0, ddof=1)
    pos = gene_scale[gene_scale > EPS]
    fallback = np.median(pos) if len(pos) else 1.0
    gene_scale = np.where(gene_scale > EPS, gene_scale, fallback)

    # PCA basis for perturbation generation only
    max_pcs = min(n_pcs, X.shape[0] - 1, X.shape[1])
    if max_pcs < 1:
        raise ValueError("Not enough data to fit PCA basis for perturbation generation.")
    pca = PCA(n_components=max_pcs, svd_solver="randomized", random_state=0)
    pca.fit(X)

    return {
        "mean_dir": mean_dir.astype(np.float64),
        "gene_scale": gene_scale.astype(np.float64),
        "pca_components": pca.components_.astype(np.float64),          # shape (k, genes)
        "pca_variances": pca.explained_variance_.astype(np.float64),   # shape (k,)
        "pca_var_ratio": pca.explained_variance_ratio_.astype(np.float64),
    }


# -----------------------------
# Perturbation generators
# All outputs are in expression space.
# -----------------------------
def gaussian_relative_perturbation(X, gene_scale, magnitude_rel, noise_mean_rel, noise_std_rel, rng):
    """
    Gaussian-shaped perturbation in expression coordinates, rescaled per cell to:
        ||delta_i||_2 = magnitude_rel * ||x_i||_2
    """
    raw = rng.normal(loc=noise_mean_rel, scale=noise_std_rel, size=X.shape)
    delta0 = raw * gene_scale[None, :]

    delta0_norm = np.linalg.norm(delta0, axis=1, keepdims=True)
    delta0_norm = np.maximum(delta0_norm, EPS)

    base_norm = np.linalg.norm(X, axis=1, keepdims=True)
    target_norm = magnitude_rel * np.maximum(base_norm, EPS)

    delta = delta0 * (target_norm / delta0_norm)
    return X + delta, delta


def mean_direction_relative_perturbation(X, mean_dir, magnitude_rel):
    """
    Shift every cell along the global dataset mean direction, in expression space.
    """
    base_norm = np.linalg.norm(X, axis=1, keepdims=True)
    target_norm = magnitude_rel * np.maximum(base_norm, EPS)

    delta = target_norm * mean_dir[None, :]
    return X + delta, delta


def pc_axis_relative_perturbation(X, pc_dir, magnitude_rel, sign=1.0):
    """
    Shift every cell along a single PCA direction.
    pc_dir is already an expression-space unit direction.
    """
    base_norm = np.linalg.norm(X, axis=1, keepdims=True)
    target_norm = magnitude_rel * np.maximum(base_norm, EPS)

    delta = sign * target_norm * pc_dir[None, :]
    return X + delta, delta


def pc_random_subspace_relative_perturbation(
    X,
    pc_components,
    magnitude_rel,
    n_random_pcs,
    rng,
    coeff_mean_rel=0.0,
    coeff_std_rel=1.0,
    variance_weighted=False,
    pca_variances=None,
):
    """
    Create a random perturbation inside the top-PC subspace, then rescale per cell.

    - If variance_weighted=False: isotropic random combo in PC subspace
    - If variance_weighted=True: coefficients are scaled by sqrt(explained_variance)
    """
    K = min(n_random_pcs, pc_components.shape[0])
    basis = pc_components[:K]  # shape (K, genes)

    coeffs = rng.normal(loc=coeff_mean_rel, scale=coeff_std_rel, size=(X.shape[0], K))

    if variance_weighted:
        if pca_variances is None:
            raise ValueError("pca_variances required for variance_weighted=True.")
        coeffs = coeffs * np.sqrt(np.maximum(pca_variances[:K], EPS))[None, :]

    delta0 = coeffs @ basis  # expression space

    delta0_norm = np.linalg.norm(delta0, axis=1, keepdims=True)
    delta0_norm = np.maximum(delta0_norm, EPS)

    base_norm = np.linalg.norm(X, axis=1, keepdims=True)
    target_norm = magnitude_rel * np.maximum(base_norm, EPS)

    delta = delta0 * (target_norm / delta0_norm)
    return X + delta, delta


def global_scaling_perturbation(X, scale_delta_rel):
    """
    Multiplicative scaling baseline:
        X' = (1 + scale_delta_rel) * X

    Then:
        delta = scale_delta_rel * X
        ||delta_i|| / ||x_i|| = |scale_delta_rel|
    exactly, for nonzero x_i.
    """
    delta = scale_delta_rel * X
    return X + delta, delta


# -----------------------------
# Main experiment
# -----------------------------
def run_experiment(
    adata,
    control_label,
    n_pcs,
    gaussian_means,
    gaussian_stds,
    magnitudes,
    pc_indices,
    pc_random_subspace_dims,
    global_scalings,
    n_repeats_random_pc,
    clip_min,
    ot_metric,
    ot_num_itermax,
    seed,
):
    rng = np.random.default_rng(seed)

    if "condition" not in adata.obs:
        raise ValueError("adata.obs must contain a 'condition' column.")

    nonctrl_conditions = get_noncontrol_conditions(adata, control_label=control_label)
    if len(nonctrl_conditions) == 0:
        raise ValueError("No non-control conditions found.")

    adata_nonctrl = adata[adata.obs["condition"].astype(str).isin(nonctrl_conditions)].copy()
    stats = compute_global_stats_and_pca(adata_nonctrl, n_pcs=n_pcs)

    mean_dir = stats["mean_dir"]
    gene_scale = stats["gene_scale"]
    pc_components = stats["pca_components"]
    pca_variances = stats["pca_variances"]

    results = []

    for condition in nonctrl_conditions:
        X = to_dense(adata[adata.obs["condition"] == condition].X).astype(np.float64)
        if X.shape[0] == 0:
            continue

        # 1) Gaussian noise in expression space
        for mu_rel in gaussian_means:
            for sigma_rel in gaussian_stds:
                for mag in magnitudes:
                    Xp, delta = gaussian_relative_perturbation(
                        X=X,
                        gene_scale=gene_scale,
                        magnitude_rel=mag,
                        noise_mean_rel=mu_rel,
                        noise_std_rel=sigma_rel,
                        rng=rng,
                    )
                    Xp = maybe_clip(Xp, clip_min=clip_min)
                    w2, M = wass2(
                        X,
                        Xp,
                        metric=ot_metric,
                        numItermax=ot_num_itermax,
                        return_matrix=False,
                    )
                    results.append({
                        "condition": condition,
                        "perturbation_family": "gaussian_noise",
                        "magnitude_rel": mag,
                        "noise_mean_rel": mu_rel,
                        "noise_std_rel": sigma_rel,
                        "pc_index": np.nan,
                        "pc_sign": np.nan,
                        "pc_subspace_dim": np.nan,
                        "variance_weighted": np.nan,
                        "scaling_delta_rel": np.nan,
                        "repeat": 0,
                        "n_cells": int(X.shape[0]),
                        "n_genes": int(X.shape[1]),
                        "w2": w2,
                        **relative_perturbation_metrics(X, delta),
                        **cost_matrix_stats(M),
                    })

        # 2) Mean-direction shift in expression space
        for mag in magnitudes:
            Xp, delta = mean_direction_relative_perturbation(X=X, mean_dir=mean_dir, magnitude_rel=mag)
            Xp = maybe_clip(Xp, clip_min=clip_min)
            w2, M = wass2(X, Xp, metric=ot_metric, numItermax=ot_num_itermax, return_matrix=False)
            results.append({
                "condition": condition,
                "perturbation_family": "mean_direction",
                "magnitude_rel": mag,
                "noise_mean_rel": np.nan,
                "noise_std_rel": np.nan,
                "pc_index": np.nan,
                "pc_sign": np.nan,
                "pc_subspace_dim": np.nan,
                "variance_weighted": np.nan,
                "scaling_delta_rel": np.nan,
                "repeat": 0,
                "n_cells": int(X.shape[0]),
                "n_genes": int(X.shape[1]),
                "w2": w2,
                **relative_perturbation_metrics(X, delta),
                **cost_matrix_stats(M),
            })

        # 3) Single-PC axis shifts, but evaluate in expression space
        for pc_idx in pc_indices:
            if pc_idx < 1 or pc_idx > pc_components.shape[0]:
                continue
            pc_dir = pc_components[pc_idx - 1]
            pc_dir = pc_dir / max(np.linalg.norm(pc_dir), EPS)

            for sign in (-1.0, 1.0):
                for mag in magnitudes:
                    Xp, delta = pc_axis_relative_perturbation(
                        X=X,
                        pc_dir=pc_dir,
                        magnitude_rel=mag,
                        sign=sign,
                    )
                    Xp = maybe_clip(Xp, clip_min=clip_min)
                    w2, M = wass2(X, Xp, metric=ot_metric, numItermax=ot_num_itermax, return_matrix=False)
                    results.append({
                        "condition": condition,
                        "perturbation_family": "pc_axis_shift",
                        "magnitude_rel": mag,
                        "noise_mean_rel": np.nan,
                        "noise_std_rel": np.nan,
                        "pc_index": pc_idx,
                        "pc_sign": sign,
                        "pc_subspace_dim": np.nan,
                        "variance_weighted": np.nan,
                        "scaling_delta_rel": np.nan,
                        "repeat": 0,
                        "n_cells": int(X.shape[0]),
                        "n_genes": int(X.shape[1]),
                        "w2": w2,
                        **relative_perturbation_metrics(X, delta),
                        **cost_matrix_stats(M),
                    })

        # 4) Random PC-subspace perturbations, isotropic inside top-K PC span
        for k in pc_random_subspace_dims:
            if k < 1:
                continue
            for mag in magnitudes:
                for rep in range(n_repeats_random_pc):
                    Xp, delta = pc_random_subspace_relative_perturbation(
                        X=X,
                        pc_components=pc_components,
                        magnitude_rel=mag,
                        n_random_pcs=k,
                        rng=rng,
                        coeff_mean_rel=0.0,
                        coeff_std_rel=1.0,
                        variance_weighted=False,
                        pca_variances=None,
                    )
                    Xp = maybe_clip(Xp, clip_min=clip_min)
                    w2, M = wass2(X, Xp, metric=ot_metric, numItermax=ot_num_itermax, return_matrix=False)
                    results.append({
                        "condition": condition,
                        "perturbation_family": "pc_random_subspace",
                        "magnitude_rel": mag,
                        "noise_mean_rel": 0.0,
                        "noise_std_rel": 1.0,
                        "pc_index": np.nan,
                        "pc_sign": np.nan,
                        "pc_subspace_dim": k,
                        "variance_weighted": False,
                        "scaling_delta_rel": np.nan,
                        "repeat": rep,
                        "n_cells": int(X.shape[0]),
                        "n_genes": int(X.shape[1]),
                        "w2": w2,
                        **relative_perturbation_metrics(X, delta),
                        **cost_matrix_stats(M),
                    })

        # 5) Variance-weighted random PC-subspace perturbations
        for k in pc_random_subspace_dims:
            if k < 1:
                continue
            for mag in magnitudes:
                for rep in range(n_repeats_random_pc):
                    Xp, delta = pc_random_subspace_relative_perturbation(
                        X=X,
                        pc_components=pc_components,
                        magnitude_rel=mag,
                        n_random_pcs=k,
                        rng=rng,
                        coeff_mean_rel=0.0,
                        coeff_std_rel=1.0,
                        variance_weighted=True,
                        pca_variances=pca_variances,
                    )
                    Xp = maybe_clip(Xp, clip_min=clip_min)
                    w2, M = wass2(X, Xp, metric=ot_metric, numItermax=ot_num_itermax, return_matrix=False)
                    results.append({
                        "condition": condition,
                        "perturbation_family": "pc_variance_weighted_subspace",
                        "magnitude_rel": mag,
                        "noise_mean_rel": 0.0,
                        "noise_std_rel": 1.0,
                        "pc_index": np.nan,
                        "pc_sign": np.nan,
                        "pc_subspace_dim": k,
                        "variance_weighted": True,
                        "scaling_delta_rel": np.nan,
                        "repeat": rep,
                        "n_cells": int(X.shape[0]),
                        "n_genes": int(X.shape[1]),
                        "w2": w2,
                        **relative_perturbation_metrics(X, delta),
                        **cost_matrix_stats(M),
                    })

        # 6) Global multiplicative scaling
        for srel in global_scalings:
            Xp, delta = global_scaling_perturbation(X=X, scale_delta_rel=srel)
            Xp = maybe_clip(Xp, clip_min=clip_min)
            w2, M = wass2(X, Xp, metric=ot_metric, numItermax=ot_num_itermax, return_matrix=False)
            results.append({
                "condition": condition,
                "perturbation_family": "global_scaling",
                "magnitude_rel": abs(srel),
                "noise_mean_rel": np.nan,
                "noise_std_rel": np.nan,
                "pc_index": np.nan,
                "pc_sign": np.nan,
                "pc_subspace_dim": np.nan,
                "variance_weighted": np.nan,
                "scaling_delta_rel": srel,
                "repeat": 0,
                "n_cells": int(X.shape[0]),
                "n_genes": int(X.shape[1]),
                "w2": w2,
                **relative_perturbation_metrics(X, delta),
                **cost_matrix_stats(M),
            })

    detailed = pd.DataFrame(results)

    summary = (
        detailed.groupby(
            [
                "perturbation_family",
                "magnitude_rel",
                "noise_mean_rel",
                "noise_std_rel",
                "pc_index",
                "pc_sign",
                "pc_subspace_dim",
                "variance_weighted",
                "scaling_delta_rel",
            ],
            dropna=False,
            as_index=False,
        )
        .agg(
            avg_w2=("w2", "mean"),
            std_w2=("w2", "std"),
            median_w2=("w2", "median"),
            avg_relative_l2_change=("mean_relative_l2_change", "mean"),
            median_relative_l2_change=("median_relative_l2_change", "mean"),
            avg_relative_abs_change=("mean_relative_abs_change", "mean"),
            avg_row_min_mean=("row_min_mean", "mean"),
            avg_col_min_mean=("col_min_mean", "mean"),
            n_condition_runs=("condition", "count"),
            n_unique_conditions=("condition", "nunique"),
        )
        .sort_values(
            [
                "perturbation_family",
                "magnitude_rel",
                "pc_index",
                "pc_subspace_dim",
                "scaling_delta_rel",
            ]
        )
        .reset_index(drop=True)
    )

    overall = (
        detailed.groupby("perturbation_family", as_index=False)
        .agg(
            overall_avg_w2=("w2", "mean"),
            overall_std_w2=("w2", "std"),
            overall_median_w2=("w2", "median"),
            avg_relative_l2_change=("mean_relative_l2_change", "mean"),
            n_condition_runs=("condition", "count"),
            n_unique_conditions=("condition", "nunique"),
        )
        .sort_values("overall_avg_w2")
        .reset_index(drop=True)
    )

    return detailed, summary, overall, {
        "control_label": control_label,
        "n_conditions": len(nonctrl_conditions),
        "n_pcs_used_for_generation": int(pc_components.shape[0]),
        "gaussian_means": gaussian_means,
        "gaussian_stds": gaussian_stds,
        "magnitudes": magnitudes,
        "pc_indices": pc_indices,
        "pc_random_subspace_dims": pc_random_subspace_dims,
        "global_scalings": global_scalings,
        "n_repeats_random_pc": n_repeats_random_pc,
        "clip_min": clip_min,
        "ot_metric": ot_metric,
        "ot_num_itermax": ot_num_itermax,
        "seed": seed,
        "evaluation_space": "expression",
        "subsampling_used": False,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adata_path", type=str, required=True)
    parser.add_argument("--output_prefix", type=str, default="full_w2_expr_perturb")

    parser.add_argument("--control_label", type=str, default="ctrl")
    parser.add_argument("--apply_class_qc", action="store_true")

    # W2 / OT
    parser.add_argument("--ot_metric", type=str, default="sqeuclidean")
    parser.add_argument("--ot_num_itermax", type=int, default=10_000_000)

    # Perturbation controls
    parser.add_argument("--magnitudes", type=str, default="0.01,0.05,0.1,0.2")
    parser.add_argument("--gaussian_means", type=str, default="0.0,0.25,0.5")
    parser.add_argument("--gaussian_stds", type=str, default="0.25,0.5,1.0")

    parser.add_argument("--n_pcs", type=int, default=32)
    parser.add_argument("--pc_indices", type=str, default="1,2,3,5,10")
    parser.add_argument("--pc_random_subspace_dims", type=str, default="2,4,8,16")
    parser.add_argument("--n_repeats_random_pc", type=int, default=3)

    # Additional interpretable baseline
    parser.add_argument("--global_scalings", type=str, default="-0.2,-0.1,0.1,0.2")

    # Optional clipping if your expression cannot go negative
    parser.add_argument("--clip_min", type=float, default=None)

    parser.add_argument("--seed", type=int, default=0)

    args = parser.parse_args()

    adata = sc.read_h5ad(args.adata_path)
    if args.apply_class_qc:
        adata = apply_class_like_qc(adata)

    detailed, summary, overall, meta = run_experiment(
        adata=adata,
        control_label=args.control_label,
        n_pcs=args.n_pcs,
        gaussian_means=parse_floats(args.gaussian_means),
        gaussian_stds=parse_floats(args.gaussian_stds),
        magnitudes=parse_floats(args.magnitudes),
        pc_indices=parse_ints(args.pc_indices),
        pc_random_subspace_dims=parse_ints(args.pc_random_subspace_dims),
        global_scalings=parse_floats(args.global_scalings),
        n_repeats_random_pc=args.n_repeats_random_pc,
        clip_min=args.clip_min,
        ot_metric=args.ot_metric,
        ot_num_itermax=args.ot_num_itermax,
        seed=args.seed,
    )

    out = Path(args.output_prefix)
    detailed_path = f"{out}_detailed.csv"
    summary_path = f"{out}_summary.csv"
    overall_path = f"{out}_overall.csv"
    meta_path = f"{out}_meta.json"

    detailed.to_csv(detailed_path, index=False)
    summary.to_csv(summary_path, index=False)
    overall.to_csv(overall_path, index=False)
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    print("\nSaved:")
    print(f"  {detailed_path}")
    print(f"  {summary_path}")
    print(f"  {overall_path}")
    print(f"  {meta_path}")

    print("\nOverall averages by perturbation family:")
    print(overall.to_string(index=False))

    print("\nTop rows of summary:")
    print(summary.head(20).to_string(index=False))


if __name__ == "__main__":
    main()