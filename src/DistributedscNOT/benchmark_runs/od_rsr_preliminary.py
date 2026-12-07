#!/usr/bin/env python3
"""Run the K562 preliminary oracle-headroom diagnostics.

This evaluates retrieval response reconstruction only.  It uses the existing
trained Entmax checkpoint and a training-only response bank, while held-out
test responses are used strictly as diagnostic targets for the hindsight
oracle comparisons.  Results are checkpointed after every query.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import tempfile
from pathlib import Path
from typing import Any

import numba

_original_njit = numba.njit


def _non_caching_njit(*args: Any, **kwargs: Any):
    kwargs["cache"] = False
    return _original_njit(*args, **kwargs)


numba.njit = _non_caching_njit
os.environ.setdefault("MPLCONFIGDIR", "/tmp/distributedscnot_mplconfig")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import yaml  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmark_runs.infer_entmax_deg_metrics import (  # noqa: E402
    _dense_matrix,
    _filter_conditions_with_embeddings,
    _load_eval_data,
    _load_model_and_artifacts,
    _mean_from_adata,
)
from benchmark_runs.otgenepert_benchmark_common import REPO_ROOT  # noqa: E402
from finnish_model import (  # noqa: E402
    _build_bank_valid_mask,
    _ensure_gene_name_column,
    condition_is_single_gene,
    condition_to_primary_pert,
)
from models import entmax_bisect  # noqa: E402
from od_rsr import (  # noqa: E402
    _oracle_fit_weights_batch,
    _response_set_loss_batch,
    response_set_loss,
)


DEFAULT_CONFIG = REPO_ROOT / "benchmark_runs/entmax_retrieval_five_datasets/entmax_retrieval_only_pretrain_v1/generated_configs/replogle_k562_essential/retrieval_composed_delta_entmax_retrieval_pretrain/fold_0.yaml"
DEFAULT_CHECKPOINT = REPO_ROOT / "benchmark_runs/entmax_retrieval_five_datasets/entmax_retrieval_only_pretrain_v1/runs/replogle_k562_essential/retrieval_composed_delta_entmax_retrieval_pretrain/fold_0/ot_gene_pert_model.pth"
DEFAULT_SPLIT = REPO_ROOT / "benchmark_runs/retrieval_otgenepert_task_benchmark/splits/replogle_k562_essential/fold_0.json"
DEFAULT_OUTPUT = REPO_ROOT / "benchmark_runs/od_rsr_preliminary/k562_fold0.json"


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(payload, handle, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _pcc(prediction: np.ndarray, target: np.ndarray) -> float:
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    prediction = prediction - prediction.mean()
    target = target - target.mean()
    denominator = np.linalg.norm(prediction) * np.linalg.norm(target)
    return float(np.dot(prediction, target) / denominator) if denominator > 1e-12 else 0.0


def _metrics(prediction: torch.Tensor, target: torch.Tensor, *, cardinality: int, null_mass: float) -> dict[str, float]:
    prediction = prediction.reshape(-1).detach().cpu().numpy()
    target = target.reshape(-1).detach().cpu().numpy()
    prediction_tensor = torch.as_tensor(prediction)
    target_tensor = torch.as_tensor(target)
    return {
        "response_loss": float(response_set_loss(prediction_tensor, target_tensor).item()),
        "delta_pcc": _pcc(prediction, target),
        "selected_cardinality": float(cardinality),
        "null_mass": float(null_mass),
    }


def _legal_scores(model, control, gene_embs, query_idx, bank_idx, valid_mask):
    latent_stack, source_weights, _, _ = model._source_components(control, gene_embs, query_idx)
    similarities = []
    for adapter, embedding, query_latent in zip(model.source_adapters, gene_embs, latent_stack):
        bank_latent = adapter(embedding[bank_idx])
        similarities.append(F.cosine_similarity(bank_latent, query_latent.unsqueeze(0), dim=-1))
    scores = (source_weights.reshape(-1, 1) * torch.stack(similarities)).sum(dim=0)
    if valid_mask is not None:
        scores = scores.masked_fill(~valid_mask, float("-inf"))
    return scores, source_weights


def _candidate_pool(model, control, gene_embs, query_idx, bank_idx, valid_mask, *, topk, pool_size):
    scores, source_weights = _legal_scores(model, control, gene_embs, query_idx, bank_idx, valid_mask)
    query_latents = [adapter(embedding[query_idx]).mean(dim=0, keepdim=True) for adapter, embedding in zip(model.source_adapters, gene_embs)]
    candidates: set[int] = set()
    for adapter, embedding, query_latent in zip(model.source_adapters, gene_embs, query_latents):
        similarities = F.cosine_similarity(adapter(embedding[bank_idx]), query_latent, dim=-1)
        if valid_mask is not None:
            similarities = similarities.masked_fill(~valid_mask, float("-inf"))
        valid_count = int(torch.isfinite(similarities).sum().item())
        if valid_count:
            candidates.update(torch.topk(similarities, min(topk, valid_count)).indices.tolist())
    candidate_indices = torch.tensor(sorted(candidates), dtype=torch.long, device=bank_idx.device)
    order = torch.argsort(scores[candidate_indices], descending=True, stable=True)[:pool_size]
    return candidate_indices[order], scores


def _fit_set(bank_deltas, indices, target, *, fit_iterations):
    if not indices:
        return bank_deltas.new_zeros(bank_deltas.shape[1]), bank_deltas.new_tensor(0.0), bank_deltas.new_tensor(1.0)
    selected = torch.as_tensor(indices, dtype=torch.long, device=bank_deltas.device)
    matrix = bank_deltas[selected]
    weights = _oracle_fit_weights_batch(
        matrix.unsqueeze(0), target, huber_weight=1.0, correlation_weight=1.0, magnitude_weight=0.1, iterations=fit_iterations
    )[0]
    prediction = weights @ matrix
    objective = response_set_loss(prediction, target) + bank_deltas.new_tensor(0.01 * len(indices))
    return prediction, objective, float(1.0 - weights.sum().item())


def _greedy_oracle(bank_deltas, candidate_indices, target, *, max_selected, fit_iterations):
    candidates = [int(index) for index in candidate_indices]
    selected: list[int] = []
    current = response_set_loss(torch.zeros_like(target), target)
    for _ in range(max_selected):
        remaining = [index for index in candidates if index not in selected]
        if not remaining:
            break
        proposals = torch.as_tensor([selected + [index] for index in remaining], dtype=torch.long, device=bank_deltas.device)
        matrices = bank_deltas[proposals]
        weights = _oracle_fit_weights_batch(
            matrices, target, huber_weight=1.0, correlation_weight=1.0, magnitude_weight=0.1, iterations=fit_iterations
        )
        predictions = torch.einsum("nk,nkg->ng", weights, matrices)
        objectives = _response_set_loss_batch(
            predictions, target, huber_weight=1.0, correlation_weight=1.0, magnitude_weight=0.1
        ) + bank_deltas.new_tensor(0.01 * (len(selected) + 1))
        best_position = int(torch.argmin(objectives).item())
        gain = float((current - objectives[best_position]).item())
        if gain <= 0:
            break
        selected.append(remaining[best_position])
        current = objectives[best_position].detach()
    prediction, objective, null_mass = _fit_set(bank_deltas, selected, target, fit_iterations=fit_iterations)
    return prediction, objective, selected, null_mass


def _summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    methods = sorted({method for record in records for method in record["metrics"]})
    output: dict[str, Any] = {}
    for method in methods:
        rows = [record["metrics"][method] for record in records if method in record["metrics"]]
        output[method] = {
            key: {
                "mean": float(np.mean([row[key] for row in rows])),
                "std": float(np.std([row[key] for row in rows])),
            }
            for key in ("response_loss", "delta_pcc", "selected_cardinality", "null_mass")
        }
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-queries", type=int, default=0)
    parser.add_argument("--full-oracle-queries", type=int, default=8)
    parser.add_argument("--candidate-topk", type=int, default=16)
    parser.add_argument("--candidate-pool-size", type=int, default=64)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--oracle-fit-iterations", type=int, default=10)
    args = parser.parse_args()
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    with args.config.open() as handle:
        config = yaml.safe_load(handle)
    adata, train_adata, val_adata, test_adata = _load_eval_data(config, args.split.resolve())
    artifacts, model = _load_model_and_artifacts(config, adata, train_adata, val_adata, test_adata, device)
    model.eval()
    gene_embs = [embedding.to(device) for embedding in artifacts.gene_embs_list]
    bank_idx = artifacts.bank_gene_pert_idx.to(device)
    bank_deltas = artifacts.bank_deltas.to(device)
    embedding_map_path = artifacts.modules["root"] / "dataset" / "gene_embs.pickle"
    with embedding_map_path.open("rb") as handle:
        embedding_map = {str(key): value for key, value in pickle.load(handle).items()}
    test_filtered = _filter_conditions_with_embeddings(_ensure_gene_name_column(test_adata), embedding_map)
    train_ctrl = train_adata[train_adata.obs["condition"].astype(str) == "ctrl"]
    test_ctrl = test_filtered[test_filtered.obs["condition"].astype(str) == "ctrl"]
    control = _mean_from_adata(test_ctrl if test_ctrl.n_obs else train_ctrl, chunk_size=4096)
    control = torch.as_tensor(control, dtype=torch.float32, device=device).unsqueeze(0)
    pert_names = list(artifacts.pert_gene_names or [])
    pert_to_idx = {name: index for index, name in enumerate(pert_names)}
    conditions = sorted(condition for condition in test_filtered.obs["condition"].astype(str).unique() if condition != "ctrl" and condition_is_single_gene(condition))
    if args.max_queries > 0:
        conditions = conditions[: args.max_queries]
    full_oracle_conditions = set(conditions[: max(args.full_oracle_queries, 0)])
    records: list[dict[str, Any]] = []
    if args.output.is_file():
        try:
            with args.output.open() as handle:
                previous = json.load(handle)
            if previous.get("schema_version") == 1:
                records = [
                    record for record in previous.get("records", [])
                    if str(record.get("condition")) in conditions
                ]
                if records:
                    print(f"Resuming {len(records)} completed queries from {args.output}", flush=True)
        except (OSError, json.JSONDecodeError, AttributeError):
            records = []
    completed_conditions = {str(record.get("condition")) for record in records}
    for query_number, condition in enumerate(conditions, start=1):
        if condition in completed_conditions:
            continue
        primary = condition_to_primary_pert(condition)
        if primary not in pert_to_idx:
            continue
        query_idx = torch.tensor([pert_to_idx[primary]], dtype=torch.long, device=device)
        valid_mask = _build_bank_valid_mask(
            current_condition_name=condition,
            bank_condition_names=artifacts.bank_condition_names,
            bank_primary_pert_names=artifacts.bank_primary_pert_names,
            device=device,
        )
        condition_adata = test_filtered[test_filtered.obs["condition"].astype(str) == condition]
        target = torch.as_tensor(_mean_from_adata(condition_adata, chunk_size=4096), dtype=torch.float32, device=device) - control.squeeze(0)
        with torch.no_grad():
            scores, source_weights = _legal_scores(model, control, gene_embs, query_idx, bank_idx, valid_mask)
            candidate_pool, _ = _candidate_pool(model, control, gene_embs, query_idx, bank_idx, valid_mask, topk=args.candidate_topk, pool_size=args.candidate_pool_size)
            entmax_weights = entmax_bisect(scores / float(model.retrieval_temperature), alpha=float(model.retrieval_alpha))
            entmax_prediction = entmax_weights @ bank_deltas
            legal = torch.isfinite(scores).nonzero(as_tuple=False).reshape(-1)
            top_count = min(args.top_k, int(legal.numel()))
            top_positions = torch.topk(scores, top_count).indices
            top_weights = torch.softmax(scores[top_positions] / float(model.retrieval_temperature), dim=0)
            top_prediction = top_weights @ bank_deltas[top_positions]
        metrics = {
            "entmax": _metrics(entmax_prediction, target, cardinality=int((entmax_weights > 1e-8).sum()), null_mass=0.0),
            "top_k": _metrics(top_prediction, target, cardinality=top_count, null_mass=0.0),
        }
        single_prediction, single_objective, single_selected, single_null = _greedy_oracle(bank_deltas, legal.tolist(), target, max_selected=1, fit_iterations=args.oracle_fit_iterations)
        metrics["best_single_hindsight"] = _metrics(single_prediction, target, cardinality=len(single_selected), null_mass=single_null)
        candidate_objectives: dict[str, float] = {}
        for max_selected in (1, 2, 4, 8):
            prediction, objective, selected, null_mass = _greedy_oracle(bank_deltas, candidate_pool.tolist(), target, max_selected=max_selected, fit_iterations=args.oracle_fit_iterations)
            metrics[f"candidate_oracle_k{max_selected}"] = _metrics(prediction, target, cardinality=len(selected), null_mass=null_mass)
            candidate_objectives[f"k{max_selected}"] = float(objective.item())
        full_info: dict[str, Any] = {}
        if condition in full_oracle_conditions:
            prediction, objective, selected, null_mass = _greedy_oracle(bank_deltas, legal.tolist(), target, max_selected=8, fit_iterations=args.oracle_fit_iterations)
            full_info = {
                "metrics": _metrics(prediction, target, cardinality=len(selected), null_mass=null_mass),
                "selected_count": len(selected),
                "candidate_pool_recall": float(len(set(selected) & set(candidate_pool.tolist())) / max(len(selected), 1)),
                "regret_vs_full": float(candidate_objectives["k8"] - objective.item()),
            }
        record = {
            "condition": condition,
            "query_number": query_number,
            "n_test_cells": int(condition_adata.n_obs),
            "candidate_pool_size": int(candidate_pool.numel()),
            "candidate_pool_indices": [int(index) for index in candidate_pool.cpu().tolist()],
            "source_weights": [float(value) for value in source_weights.cpu().tolist()],
            "metrics": metrics,
            "full_memory_oracle": full_info,
        }
        records.append(record)
        _write_json(args.output, {"schema_version": 1, "status": "running", "records": records, "summary": _summary(records)})
        print(f"[{query_number}/{len(conditions)}] {condition} pool={candidate_pool.numel()}", flush=True)
    _write_json(args.output, {"schema_version": 1, "status": "complete", "config": str(args.config), "checkpoint": str(args.checkpoint), "device": str(device), "n_queries": len(records), "full_oracle_queries": len(full_oracle_conditions), "oracle_fit_iterations": args.oracle_fit_iterations, "records": records, "summary": _summary(records)})
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
