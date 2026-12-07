#!/usr/bin/env python3
"""Measure whether held-out deltas are representable by training deltas.

This is a target-using ceiling diagnostic, not a trainable model.  For every
fixed split it fits response mixtures using the training perturbation bank and
evaluates them separately on validation and test queries.  It also repeats the
fits across held-out gene partitions so high-dimensional exact fits cannot be
mistaken for coherent response programs.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

os.environ.setdefault("MPLCONFIGDIR", "/tmp/distributedscnot_delta_bank_mplconfig")

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmark_runs.diagnose_relation_retrieval import (  # noqa: E402
    DatasetData,
    load_or_build_pseudobulk,
    safe_pearson,
)
from benchmark_runs.infer_entmax_deg_metrics import _resolve  # noqa: E402


DATASETS = ("adamson", "norman", "replogle_k562_essential", "replogle_rpe1_essential")
E0_ROOT = REPO_ROOT / "benchmark_runs" / "entmax_retrieval_five_datasets" / "entmax_retrieval_only_pretrain_v1"
SPLIT_ROOT = REPO_ROOT / "benchmark_runs" / "retrieval_otgenepert_task_benchmark" / "splits"
DEFAULT_OUTPUT = REPO_ROOT / "benchmark_runs" / "delta_bank_representability" / "v1"


def _primary(condition: str) -> str:
    genes = [part for part in str(condition).split("+") if part.lower() != "ctrl"]
    return genes[0] if len(genes) == 1 else str(condition)


def _project_simplex(values: torch.Tensor) -> torch.Tensor:
    """Project rows onto the probability simplex."""
    sorted_values, _ = torch.sort(values, dim=1, descending=True)
    cumulative = sorted_values.cumsum(dim=1)
    positions = torch.arange(1, values.shape[1] + 1, device=values.device, dtype=values.dtype)
    feasible = sorted_values - (cumulative - 1.0) / positions > 0
    rho = feasible.sum(dim=1).clamp_min(1).to(torch.long) - 1
    theta = ((cumulative - 1.0) / positions).gather(1, rho[:, None])
    return (values - theta).clamp_min(0.0)


def _project_l1_at_most_one(values: torch.Tensor) -> torch.Tensor:
    clipped = values.clamp_min(0.0)
    mass = clipped.sum(dim=1, keepdim=True)
    projected = _project_simplex(values)
    return torch.where(mass <= 1.0, clipped, projected)


def _fit_mse_mixture(
    bank: torch.Tensor,
    targets: torch.Tensor,
    *,
    constraint: str,
    iterations: int = 300,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit batched MSE mixtures with simplex/L1/cone constraints."""
    gram = bank @ bank.T
    cross = targets @ bank.T
    largest = torch.linalg.eigvalsh(gram)[-1].clamp_min(1e-8)
    step = 1.0 / largest
    q, n = targets.shape[0], bank.shape[0]
    donor = (targets.square().sum(dim=1, keepdim=True) + bank.square().sum(dim=1)[None, :] - 2.0 * cross).argmin(dim=1)
    weights = torch.zeros((q, n), dtype=bank.dtype, device=bank.device)
    weights.scatter_(1, donor[:, None], 1.0)
    current_objective = ((weights @ gram) * weights).sum(dim=1) - 2.0 * (weights * cross).sum(dim=1)
    current_step = step
    for _ in range(max(int(iterations), 1)):
        candidate = weights - current_step * (weights @ gram - cross)
        if constraint == "simplex":
            updated = _project_simplex(candidate)
        elif constraint == "l1":
            updated = _project_l1_at_most_one(candidate)
        elif constraint == "cone":
            updated = candidate.clamp_min(0.0)
        else:
            raise ValueError(f"unknown constraint: {constraint}")
        updated_objective = ((updated @ gram) * updated).sum(dim=1) - 2.0 * (updated * cross).sum(dim=1)
        improved = updated_objective <= current_objective + 1e-7
        if not torch.all(improved):
            current_step = current_step * 0.5
            continue
        if torch.max(torch.abs(updated - weights)) < 1e-6:
            weights = updated
            break
        weights = updated
        current_objective = updated_objective
        current_step = (current_step * 1.01).clamp(max=step)
    return weights, weights @ bank


def _fit_response_set_mixture(
    bank: torch.Tensor,
    targets: torch.Tensor,
    *,
    iterations: int = 40,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit the existing Huber + correlation + magnitude response objective."""
    q, n = targets.shape[0], bank.shape[0]
    # Start from the stable reconstruction oracle.  A uniform initialization
    # plus correlation gradients can otherwise drive the L1-at-most-one solve
    # to the implicit null atom.
    weights, _ = _fit_mse_mixture(bank, targets, constraint="l1", iterations=200)
    scale = bank.square().mean().clamp_min(1e-6)
    # Correlation and norm terms have much larger coefficient gradients than
    # the reconstruction term near a zero prediction.  The historical OD-RSR
    # step is too aggressive for a full-bank solve and can collapse onto the
    # null boundary; use a conservative normalized step here.
    step = (0.001 / scale).clamp(max=0.1)
    target_centered = targets - targets.mean(dim=1, keepdim=True)
    target_norm = targets.norm(dim=1).clamp_min(1e-8)
    def objective(values: torch.Tensor) -> torch.Tensor:
        prediction = values @ bank
        loss = torch.nn.functional.smooth_l1_loss(prediction, targets, reduction="none").mean(dim=1)
        centered = prediction - prediction.mean(dim=1, keepdim=True)
        corr = (centered * target_centered).sum(dim=1) / (centered.norm(dim=1).clamp_min(1e-8) * target_norm)
        return loss + (1.0 - corr) + 0.1 * torch.abs(prediction.norm(dim=1) - target_norm)

    current_loss = objective(weights).detach()
    for _ in range(max(int(iterations), 1)):
        variable = weights.detach().requires_grad_(True)
        prediction = variable @ bank
        loss = objective(variable)
        gradient = torch.autograd.grad(loss.sum(), variable)[0]
        gradient = torch.nan_to_num(gradient, nan=0.0, posinf=10.0, neginf=-10.0).clamp(-10.0, 10.0)
        trial_step = step
        candidate = _project_l1_at_most_one(variable - trial_step * gradient)
        candidate_loss = objective(candidate).detach()
        for _ in range(6):
            if torch.all(candidate_loss <= current_loss + 1e-7):
                break
            trial_step = trial_step * 0.5
            candidate = _project_l1_at_most_one(variable - trial_step * gradient)
            candidate_loss = objective(candidate).detach()
        if torch.any(candidate_loss > current_loss + 1e-7):
            break
        weights = candidate
        current_loss = candidate_loss
        step = (trial_step * 1.02).clamp(max=0.1)
    return weights.detach(), weights.detach() @ bank


def _signed_projection(bank: torch.Tensor, targets: torch.Tensor, *, ridge: float | None) -> tuple[torch.Tensor, torch.Tensor]:
    gram = bank @ bank.T
    cross = targets @ bank.T
    eigenvalues, eigenvectors = torch.linalg.eigh(gram)
    if ridge is None:
        tolerance = eigenvalues.max().clamp_min(1e-8) * max(bank.shape) * torch.finfo(bank.dtype).eps
        inverse = torch.where(eigenvalues > tolerance, 1.0 / eigenvalues, torch.zeros_like(eigenvalues))
    else:
        inverse = 1.0 / (eigenvalues + float(ridge))
    weights = (cross @ eigenvectors) * inverse[None, :] @ eigenvectors.T
    return weights, weights @ bank


def _metrics(prediction: np.ndarray, target: np.ndarray, de_mask: np.ndarray) -> dict[str, float]:
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    error = prediction - target
    centered_prediction = prediction - prediction.mean()
    centered_target = target - target.mean()
    cosine_den = np.linalg.norm(prediction) * np.linalg.norm(target)
    centered_den = np.linalg.norm(centered_prediction) * np.linalg.norm(centered_target)
    row = {
        "mse": float(np.mean(error * error)),
        "delta_pcc": float(np.dot(centered_prediction, centered_target) / centered_den) if centered_den > 1e-12 else 0.0,
        "delta_cosine": float(np.dot(prediction, target) / cosine_den) if cosine_den > 1e-12 else 0.0,
        "norm_ratio": float(np.linalg.norm(prediction) / max(np.linalg.norm(target), 1e-12)),
        "signflip_percentage": float(np.mean(np.sign(prediction) != np.sign(target))),
        "relative_l2": float(np.linalg.norm(error) / max(np.linalg.norm(target), 1e-12)),
    }
    mask = np.asarray(de_mask, dtype=bool)
    if mask.sum() == 0:
        row.update({"de_mse": np.nan, "de_delta_pcc": np.nan, "de_delta_cosine": np.nan, "de_norm_ratio": np.nan, "de_signflip_percentage": np.nan, "de_relative_l2": np.nan})
    else:
        de_prediction = prediction[mask]
        de_target = target[mask]
        de_error = de_prediction - de_target
        de_centered_prediction = de_prediction - de_prediction.mean()
        de_centered_target = de_target - de_target.mean()
        de_cosine_den = np.linalg.norm(de_prediction) * np.linalg.norm(de_target)
        de_centered_den = np.linalg.norm(de_centered_prediction) * np.linalg.norm(de_centered_target)
        row.update(
            {
                "de_mse": float(np.mean(de_error * de_error)),
                "de_delta_pcc": float(np.dot(de_centered_prediction, de_centered_target) / de_centered_den) if de_centered_den > 1e-12 else 0.0,
                "de_delta_cosine": float(np.dot(de_prediction, de_target) / de_cosine_den) if de_cosine_den > 1e-12 else 0.0,
                "de_norm_ratio": float(np.linalg.norm(de_prediction) / max(np.linalg.norm(de_target), 1e-12)),
                "de_signflip_percentage": float(np.mean(np.sign(de_prediction) != np.sign(de_target))),
                "de_relative_l2": float(np.linalg.norm(de_error) / max(np.linalg.norm(de_target), 1e-12)),
            }
        )
    return row


def _load_data(dataset: str, output_root: Path) -> DatasetData:
    config_path = E0_ROOT / "generated_configs" / dataset / "retrieval_composed_delta_entmax_retrieval_pretrain" / "fold_0.yaml"
    import yaml
    config = yaml.safe_load(config_path.read_text())
    h5ad_path = _resolve(config["data"]["h5ad_path"])
    shared_cache = REPO_ROOT / "benchmark_runs" / "relation_retrieval_diagnostics" / "e0_learned_keys_v1" / "pseudobulk_cache" / f"{dataset}.npz"
    cache_path = shared_cache if shared_cache.is_file() else output_root / "pseudobulk_cache" / f"{dataset}.npz"
    return load_or_build_pseudobulk(h5ad_path, cache_path)


def _split_queries(dataset: str, fold: int, data: DatasetData) -> list[dict[str, Any]]:
    split = json.loads((SPLIT_ROOT / dataset / f"fold_{fold}.json").read_text())
    train = [str(c) for c in split["train_conds"] if str(c) != "ctrl"]
    train_set = set(train)
    if len(train_set) != len(train):
        raise RuntimeError(f"duplicate training conditions in {dataset} fold {fold}")
    rows = []
    for split_name in ("val", "test"):
        for condition in split[f"{split_name}_conds"]:
            condition = str(condition)
            if condition == "ctrl" or condition not in data.condition_to_index:
                continue
            if condition in train_set:
                raise RuntimeError(f"train/query leakage: {dataset} fold {fold} {condition}")
            rows.append({"condition": condition, "split": split_name, "index": data.condition_to_index[condition]})
    return rows


def _semantic_rows(dataset: str, fold: int, queries: list[dict[str, Any]], train_conditions: list[str], data: DatasetData, weights: np.ndarray | None) -> list[dict[str, Any]]:
    config_path = E0_ROOT / "generated_configs" / dataset / "retrieval_composed_delta_entmax_retrieval_pretrain" / f"fold_{fold}.yaml"
    import yaml
    config = yaml.safe_load(config_path.read_text())
    embedding_path = _resolve(config["model"]["ot_gene_pert_root"]) / "dataset" / "gene_embs.pickle"
    try:
        embedding_map = pickle.loads(embedding_path.read_bytes())
    except (OSError, KeyError):
        return []
    names = [_primary(c) for c in train_conditions]
    available_indices = np.asarray([index for index, name in enumerate(names) if name in embedding_map], dtype=np.int64)
    if available_indices.size == 0:
        return [{"dataset": dataset, "fold": fold, "split": q["split"], "condition": q["condition"], "embedding_available": False} for q in queries]
    bank_embeddings = np.asarray([embedding_map[names[index]] for index in available_indices], dtype=np.float64)
    bank_embeddings /= np.linalg.norm(bank_embeddings, axis=1, keepdims=True).clip(1e-12)
    rows = []
    for query_number, query in enumerate(queries):
        name = _primary(query["condition"])
        record = {"dataset": dataset, "fold": fold, "split": query["split"], "condition": query["condition"], "embedding_available": name in embedding_map}
        if name not in embedding_map:
            rows.append(record)
            continue
        scores = bank_embeddings @ (np.asarray(embedding_map[name], dtype=np.float64) / max(np.linalg.norm(embedding_map[name]), 1e-12))
        order = np.argsort(-scores, kind="stable")
        global_order = available_indices[order]
        record["semantic_top1_condition"] = train_conditions[int(global_order[0])]
        record["semantic_top1_score"] = float(scores[order[0]])
        if weights is not None and query_number < len(weights):
            oracle_support = np.flatnonzero(weights[query_number] > 1e-6)
            record["oracle_support"] = int(oracle_support.size)
            record["oracle_mass_top1"] = float(weights[query_number, global_order[0]])
            for k in (5, 10, 20, 50):
                record[f"oracle_mass_top{k}"] = float(weights[query_number, global_order[: min(k, len(global_order))]].sum())
            record["oracle_support_recall_top10"] = float(np.mean(np.isin(oracle_support, global_order[: min(10, len(global_order))]))) if oracle_support.size else np.nan
        rows.append(record)
    return rows


def _run_fold(dataset: str, fold: int, *, device: torch.device, output_root: Path, gene_split_repeats: int, support_sizes: list[int], fit_objectives: list[str], force: bool) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    data = _load_data(dataset, output_root)
    query_rows = _split_queries(dataset, fold, data)
    split = json.loads((SPLIT_ROOT / dataset / f"fold_{fold}.json").read_text())
    train_conditions = [str(c) for c in split["train_conds"] if str(c) != "ctrl" and str(c) in data.condition_to_index]
    bank = torch.as_tensor(data.deltas[[data.condition_to_index[c] for c in train_conditions]], dtype=torch.float32, device=device)
    targets = torch.as_tensor(data.deltas[[q["index"] for q in query_rows]], dtype=torch.float32, device=device)
    masks = [data.de_masks[q["index"]] for q in query_rows]
    metric_rows: list[dict[str, Any]] = []
    semantic_rows: list[dict[str, Any]] = []
    coefficient_rows: list[dict[str, Any]] = []

    def add_method(name: str, predictions: torch.Tensor, weights: torch.Tensor | None = None, objective: str = "mse") -> None:
        prediction_np = predictions.detach().cpu().numpy()
        weight_np = weights.detach().cpu().numpy() if weights is not None else None
        for index, query in enumerate(query_rows):
            row = {"dataset": dataset, "fold": fold, "split": query["split"], "condition": query["condition"], "method": name, "fit_objective": objective, **_metrics(prediction_np[index], data.deltas[query["index"]], masks[index])}
            metric_rows.append(row)
        if weight_np is not None:
            coefficient_rows.append({"dataset": dataset, "fold": fold, "method": name, "weights": weight_np})

    zero = torch.zeros_like(targets)
    add_method("zero", zero)
    dot_products = targets @ bank.T
    donor_mse = (
        targets.square().sum(dim=1, keepdim=True)
        + bank.square().sum(dim=1)[None, :]
        - 2.0 * dot_products
    ).argmin(dim=1)
    donor_cos = (dot_products / (targets.norm(dim=1, keepdim=True).clamp_min(1e-8) * bank.norm(dim=1)[None, :].clamp_min(1e-8))).argmax(dim=1)
    add_method("single_mse", bank[donor_mse])
    add_method("single_cosine", bank[donor_cos])
    donor = bank[donor_mse]
    scale = (donor * targets).sum(dim=1) / donor.square().sum(dim=1).clamp_min(1e-8)
    add_method("single_scaled_nonnegative", scale.clamp_min(0.0)[:, None] * donor)

    objective_weights: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for objective in fit_objectives:
        if objective == "mse":
            objective_weights[objective] = _fit_mse_mixture(bank, targets, constraint="simplex")
        elif objective == "response_set":
            objective_weights[objective] = _fit_response_set_mixture(bank, targets)
    for objective, (simplex_weights, simplex_prediction) in objective_weights.items():
        add_method("convex_simplex", simplex_prediction, simplex_weights, objective)
        for support in support_sizes:
            top = torch.topk(simplex_weights, min(int(support), bank.shape[0]), dim=1).indices
            selected = torch.gather(simplex_weights, 1, top)
            selected = selected / selected.sum(dim=1, keepdim=True).clamp_min(1e-8)
            prediction = torch.zeros_like(targets)
            for row in range(targets.shape[0]):
                prediction[row] = selected[row] @ bank[top[row]]
            add_method(f"convex_truncated_k{support}", prediction, objective=objective)
        if objective == "mse":
            null_weights, null_prediction = _fit_mse_mixture(bank, targets, constraint="l1")
            cone_weights, cone_prediction = _fit_mse_mixture(bank, targets, constraint="cone")
            add_method("convex_null", null_prediction, null_weights, objective)
            add_method("nonnegative_cone", cone_prediction, cone_weights, objective)
    ridge_weights, ridge_prediction = _signed_projection(bank, targets, ridge=1e-4 * bank.square().mean())
    span_weights, span_prediction = _signed_projection(bank, targets, ridge=None)
    add_method("signed_ridge", ridge_prediction, ridge_weights)
    add_method("signed_span", span_prediction, span_weights)

    if objective_weights:
        semantic_rows = _semantic_rows(dataset, fold, query_rows, train_conditions, data, objective_weights.get("mse", (None, None))[0].detach().cpu().numpy() if objective_weights.get("mse") else None)

    rng = np.random.default_rng(1009 + fold * 7919 + sum(ord(c) for c in dataset))
    gene_count = data.deltas.shape[1]
    for repeat in range(max(int(gene_split_repeats), 0)):
        permutation = rng.permutation(gene_count)
        halves = (permutation[: gene_count // 2], permutation[gene_count // 2 :])
        for half_number, evaluation_genes in enumerate(halves):
            fitting_genes = halves[1 - half_number]
            fit_bank = bank[:, fitting_genes]
            fit_targets = targets[:, fitting_genes]
            cross_weights, _ = _fit_mse_mixture(fit_bank, fit_targets, constraint="simplex", iterations=200)
            cross_prediction = cross_weights @ bank[:, evaluation_genes]
            target_eval = targets[:, evaluation_genes]
            for index, query in enumerate(query_rows):
                target_np = target_eval[index].detach().cpu().numpy()
                pred_np = cross_prediction[index].detach().cpu().numpy()
                metric_rows.append({"dataset": dataset, "fold": fold, "split": query["split"], "condition": query["condition"], "method": "convex_cross_gene", "fit_objective": "mse", "gene_repeat": repeat, "gene_half": half_number, **_metrics(pred_np, target_np, np.zeros_like(target_np, dtype=bool))})
    return metric_rows, semantic_rows, coefficient_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--folds", nargs="+", type=int, default=list(range(5)))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--support-sizes", nargs="+", type=int, default=[2, 4, 8, 16, 32])
    parser.add_argument("--gene-split-repeats", type=int, default=5)
    parser.add_argument("--fit-objectives", nargs="+", choices=("mse", "response_set"), default=["mse", "response_set"])
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def _write_report(output_root: Path, summary: pd.DataFrame, semantic: pd.DataFrame) -> None:
    lines = [
        "# Training-delta representability report",
        "",
        "This is a target-using ceiling diagnostic. Every bank contains training perturbations only; validation/test deltas are used only to fit and score oracle counterfactuals.",
        "",
        "## Interpretation",
        "",
        "`convex_simplex` measures interpolation inside the training response hull. `convex_null` adds an implicit zero response, `nonnegative_cone` permits amplitude growth, and `signed_span` is an extrapolative linear-span ceiling. `convex_truncated_k*` is a support-size sensitivity obtained by truncating the full simplex solution, not an independently optimized sparse guarantee.",
        "",
    ]
    if summary.empty:
        lines.append("No oracle rows were generated.")
    else:
        aggregate = summary.groupby(["dataset", "split", "method", "fit_objective"], as_index=False)[["mse", "delta_pcc", "relative_l2", "de_mse", "de_delta_pcc"]].mean()
        lines.extend([
            "## Dataset summary",
            "",
            "| Dataset | Split | Method | Objective | MSE | delta PCC | Relative L2 | DE MSE | DE delta PCC |",
            "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for row in aggregate.sort_values(["dataset", "split", "fit_objective", "method"]).itertuples():
            lines.append(f"| {row.dataset} | {row.split} | {row.method} | {row.fit_objective} | {row.mse:.6f} | {row.delta_pcc:.4f} | {row.relative_l2:.4f} | {row.de_mse:.6f} | {row.de_delta_pcc:.4f} |")
    lines.extend(["", "## Semantic recoverability", ""])
    if semantic.empty:
        lines.append("No semantic embedding rows were generated.")
    else:
        available = semantic[semantic["embedding_available"] == True]  # noqa: E712
        lines.append(f"Embedding coverage: {len(available)}/{len(semantic)} query rows.")
        if not available.empty and "oracle_mass_top10" in available:
            lines.append(f"Mean oracle simplex mass in semantic top-10: {available['oracle_mass_top10'].mean():.4f}.")
    lines.extend(["", "Oracle rows are not deployable predictions and must not be used for model selection.", ""])
    (output_root / "REPORT.md").write_text("\n".join(lines))


def main() -> int:
    args = parse_args()
    device = torch.device("cuda:0" if args.device == "auto" and torch.cuda.is_available() else args.device if args.device != "auto" else "cpu")
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    all_metrics: list[dict[str, Any]] = []
    all_semantic: list[dict[str, Any]] = []
    all_coefficients: list[dict[str, Any]] = []
    coefficient_files: list[dict[str, Any]] = []
    for dataset in args.datasets:
        for fold in args.folds:
            cache_dir = output_root / "folds" / dataset / f"fold_{fold}"
            metric_path = cache_dir / "oracle_metrics.csv"
            semantic_path = cache_dir / "semantic_recoverability.csv"
            if metric_path.is_file() and semantic_path.is_file() and not args.force:
                all_metrics.extend(pd.read_csv(metric_path).to_dict("records"))
                all_semantic.extend(pd.read_csv(semantic_path).to_dict("records"))
                continue
            print(f"[delta-bank] {dataset} fold={fold} device={device}", flush=True)
            metrics, semantic, coefficients = _run_fold(dataset, fold, device=device, output_root=output_root, gene_split_repeats=args.gene_split_repeats, support_sizes=args.support_sizes, fit_objectives=args.fit_objectives, force=args.force)
            cache_dir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(metrics).to_csv(metric_path, index=False)
            pd.DataFrame(semantic).to_csv(semantic_path, index=False)
            all_metrics.extend(metrics)
            all_semantic.extend(semantic)
            for record in coefficients:
                coefficient_path = cache_dir / f"coefficients_{record['method']}.npz"
                np.savez_compressed(coefficient_path, weights=record["weights"])
                coefficient_files.append({"dataset": dataset, "fold": fold, "method": record["method"], "path": str(coefficient_path)})
            if device.type == "cuda":
                torch.cuda.empty_cache()
    metrics_frame = pd.DataFrame(all_metrics)
    semantic_frame = pd.DataFrame(all_semantic)
    metrics_frame.to_csv(output_root / "oracle_query_metrics.csv", index=False)
    semantic_frame.to_csv(output_root / "semantic_recoverability.csv", index=False)
    summary = metrics_frame.groupby(["dataset", "fold", "split", "method", "fit_objective"], as_index=False)[["mse", "delta_pcc", "delta_cosine", "norm_ratio", "relative_l2", "de_mse", "de_delta_pcc"]].mean()
    summary.to_csv(output_root / "fold_summary.csv", index=False)
    dataset_summary = metrics_frame.groupby(["dataset", "split", "method", "fit_objective"], as_index=False)[["mse", "delta_pcc", "delta_cosine", "norm_ratio", "relative_l2", "de_mse", "de_delta_pcc"]].mean()
    dataset_summary.to_csv(output_root / "dataset_summary.csv", index=False)
    pd.DataFrame(coefficient_files).to_csv(output_root / "coefficient_files.csv", index=False)
    manifest = {"schema_version": 1, "datasets": args.datasets, "folds": args.folds, "device": str(device), "fit_objectives": args.fit_objectives, "support_sizes": args.support_sizes, "gene_split_repeats": args.gene_split_repeats, "bank_is_train_only": True, "oracle_targets_used": True}
    (output_root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    _write_report(output_root, summary, semantic_frame)
    print(f"[delta-bank] complete: {output_root}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
