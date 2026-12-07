#!/usr/bin/env python3
"""Extract gene-retrieval explanations from trained OTGenePert checkpoints.

This is intentionally a standalone analysis entry point.  It reconstructs the
same data artifacts and model architecture used by ``main.py``, loads a saved
state dict, and records the bank genes selected for every validation/test query.
It does not modify training code or checkpoints.

The recommended input is a JSON manifest with one object per checkpoint task::

    {"tasks": [{
      "dataset": "replogle_k562_essential",
      "variant": "retrieval_full",
      "fold": 0,
      "config_path": "...yaml",
      "split_path": ".../split.json",
      "checkpoint_path": ".../ot_gene_pert_model.pth"
    }]}

See retrieval_interpretability.md for the full output schema and examples.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import numba
import torch
import torch.nn.functional as F
import yaml


# Match the repository entry points before importing Scanpy.  This avoids
# environment-specific Numba cache failures when the script is launched from a
# read-only or network-mounted source tree.
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/distributedscnot_numba_cache")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/distributedscnot_mplconfig")
_original_numba_njit = numba.njit


def _non_caching_njit(*args, **kwargs):
    kwargs["cache"] = False
    return _original_numba_njit(*args, **kwargs)


numba.njit = _non_caching_njit

import scanpy as sc


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from finnish_model import (  # noqa: E402
    _ensure_gene_name_column,
    _filter_conditions_with_embeddings,
    _load_llm_embeddings,
    build_ot_gene_pert_model,
    condition_is_single_gene,
    condition_to_primary_pert,
    prepare_ot_gene_pert_data,
)
from utils import perform_qc_log_data  # noqa: E402


RETRIEVAL_MODEL_TYPES = {
    "retrieval_prior_sourcewise_lowrank",
    "retrieval_graph_mixed_prior_sourcewise_lowrank",
    "retrieval_only_delta",
    "retrieval_uniform_fusion_sourcewise_lowrank",
    "retrieval_composed_delta",
}


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    return value


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open() as handle:
        payload = yaml.safe_load(handle) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a mapping in config: {path}")
    return payload


def _resolve(path_value: str | Path, *, base: Path) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else (base / path).resolve()


def _load_tasks(manifest_path: Path) -> list[dict[str, Any]]:
    with manifest_path.open() as handle:
        payload = json.load(handle)
    tasks = payload.get("tasks", payload) if isinstance(payload, dict) else payload
    if not isinstance(tasks, list) or not tasks:
        raise ValueError("Manifest must contain a non-empty list or a {'tasks': [...]} list")
    required = {"dataset", "variant", "fold", "config_path", "split_path", "checkpoint_path"}
    output = []
    for index, task in enumerate(tasks):
        if not isinstance(task, dict):
            raise ValueError(f"Manifest task {index} is not an object")
        missing = sorted(required - set(task))
        if missing:
            raise ValueError(f"Manifest task {index} is missing: {', '.join(missing)}")
        output.append(dict(task))
    return output


def _matrix_mean(adata) -> np.ndarray:
    if adata.n_obs == 0:
        raise ValueError("Cannot compute a mean for an empty AnnData slice")
    value = adata.X.mean(axis=0)
    if hasattr(value, "A1"):
        value = value.A1
    return np.asarray(value, dtype=np.float32).reshape(-1)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom > 0 else float("nan")


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _delta_metrics(delta: np.ndarray, target: np.ndarray) -> dict[str, float]:
    error = delta - target
    return {
        "delta_cosine": _cosine(delta, target),
        "delta_pearson": _pearson(delta, target),
        "delta_mse": float(np.mean(error * error)),
    }


def _split_adata(adata, split_payload: dict[str, Any], split_name: str):
    # DistributedscNOT split files use ``*_conds``; the fixed-split files
    # exported alongside the other reproducibility runs use ``train``/``val``/
    # ``test``.  Both contain condition names and are equivalent here.
    keys = (f"{split_name}_conds", split_name)
    key = next((candidate for candidate in keys if candidate in split_payload), None)
    if key is None:
        raise KeyError(f"Split JSON has neither {keys[0]!r} nor {keys[1]!r}")
    conditions = set(map(str, split_payload[key]))
    # main.py normally puts controls in all three splits.  Adding them here
    # makes the analyzer robust to older split files that only listed queries.
    conditions.add("ctrl")
    return adata[adata.obs["condition"].astype(str).isin(conditions)].copy()


def _make_bank_mask(query_condition: str, names: list[str] | None, primary: list[str] | None, device):
    if not names:
        return None
    mask = torch.ones(len(names), dtype=torch.bool, device=device)
    current_primary = condition_to_primary_pert(query_condition)
    for index, name in enumerate(names):
        if name == query_condition or (primary is not None and primary[index] == current_primary):
            mask[index] = False
    # Returning None preserves the model's original no-mask behavior when no
    # exclusion is needed; this is also what finnish_model does.
    return mask if not bool(mask.all().item()) else None


def _source_names(count: int) -> list[str]:
    return ["llm", "hig2vec", "go", "string", "pcnet_rw"][:count]


def _source_similarity(model, gene_embs, query_idx, bank_idx, source_weights):
    similarities = []
    for adapter, emb_matrix in zip(model.source_adapters, gene_embs):
        query_latent = adapter(emb_matrix[query_idx]).mean(dim=0, keepdim=True)
        bank_latent = adapter(emb_matrix[bank_idx])
        similarities.append(
            torch.matmul(
                F.normalize(bank_latent, dim=-1),
                F.normalize(query_latent, dim=-1).T,
            ).squeeze(-1)
        )
    stack = torch.stack(similarities, dim=1)
    combined = (stack * source_weights.reshape(1, -1)).sum(dim=1)
    return combined, stack


def _retrieval_scores(model, x, gene_embs, query_idx, bank_idx, bank_mask):
    """Return the exact final retrieval scores, including graph mixing."""
    _, source_weights, pooled_query, _ = model._source_components(x, gene_embs, query_idx)
    graph_debug = None
    if model.__class__.__name__ == "RetrievalGraphMixedPriorSourcewiseLowRankModel":
        query_key = F.normalize(pooled_query, dim=-1)
        bank_keys = model.encode_bank_retrieval_keys(
            gene_embs=gene_embs, bank_gene_pert_idx=bank_idx, control_x=x
        )
        mixed_query, mixed_bank, graph_debug = model.graph_mixer(
            query_latent=query_key, bank_latents=bank_keys, bank_valid_mask=bank_mask
        )
        scores = torch.matmul(
            F.normalize(mixed_bank, dim=-1), F.normalize(mixed_query, dim=-1).T
        ).squeeze(-1)
        return scores, source_weights, graph_debug, None
    scores, per_source = _source_similarity(
        model, gene_embs, query_idx, bank_idx, source_weights
    )
    return scores, source_weights, graph_debug, per_source


def _rank_rows(
    *,
    scores: torch.Tensor,
    bank_deltas: torch.Tensor,
    bank_mask: torch.Tensor | None,
    topk: int,
    temperature: float,
):
    if scores.numel() == 0:
        return []
    valid = torch.ones(scores.shape[0], dtype=torch.bool, device=scores.device)
    if bank_mask is not None:
        valid = bank_mask.bool()
    valid_indices = torch.arange(scores.shape[0], device=scores.device)[valid]
    if valid_indices.numel() == 0:
        return []
    valid_scores = scores[valid]
    k = min(topk, int(valid_scores.numel())) if topk > 0 else int(valid_scores.numel())
    values, local = torch.topk(valid_scores, k=k)
    indices = valid_indices[local]
    weights = torch.softmax(values / max(float(temperature), 1e-4), dim=0)
    return [
        (int(index), float(value), float(weight))
        for index, value, weight in zip(indices, values, weights)
    ]


def _load_checkpoint(model, checkpoint_path: Path, device: torch.device) -> None:
    state = torch.load(checkpoint_path, map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if not isinstance(state, dict):
        raise ValueError(f"Checkpoint is not a state dict: {checkpoint_path}")
    model.load_state_dict(state, strict=True)


def _make_control_inputs(split_adata, train_ctrl_mean, mode: str, repeats: int, seed: int):
    controls = split_adata[split_adata.obs["condition"].astype(str) == "ctrl"]
    if controls.n_obs == 0:
        raise ValueError("A split has no control cells")
    if mode == "train_mean":
        if train_ctrl_mean is None:
            raise ValueError("train_mean requested but the training split has no controls")
        row = train_ctrl_mean.detach().cpu().numpy().reshape(1, -1)
        return [row.astype(np.float32)] * repeats
    if mode == "split_mean":
        return [_matrix_mean(controls).reshape(1, -1).astype(np.float32)] * repeats
    if mode != "sampled":
        raise ValueError(f"Unknown control mode: {mode}")
    rng = np.random.default_rng(seed)
    count = max(1, min(controls.n_obs, 64))
    rows = controls.X
    if hasattr(rows, "toarray"):
        rows = rows.toarray()
    rows = np.asarray(rows, dtype=np.float32)
    return [rows[rng.choice(rows.shape[0], size=count, replace=False)] for _ in range(repeats)]


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows({key: _jsonable(value) for key, value in row.items()} for row in rows)


def _run_task(
    task: dict[str, Any],
    *,
    device: torch.device,
    topk_values: list[int],
    split_names: list[str],
    control_mode: str,
    control_repeats: int,
    seed: int,
    include_raw_baseline: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    config_path = _resolve(task["config_path"], base=REPO_ROOT)
    split_path = _resolve(task["split_path"], base=REPO_ROOT)
    checkpoint_path = _resolve(task["checkpoint_path"], base=REPO_ROOT)
    config = _read_yaml(config_path)
    model_cfg = config.get("model", {})
    data_cfg = config.get("data", {})
    train_cfg = config.get("training", {})
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")
    if not split_path.exists():
        raise FileNotFoundError(f"Missing split JSON: {split_path}")

    h5ad_path = _resolve(data_cfg["h5ad_path"], base=REPO_ROOT)
    if not h5ad_path.exists():
        raise FileNotFoundError(f"Missing h5ad: {h5ad_path}")
    with split_path.open() as handle:
        split_payload = json.load(handle)

    adata = perform_qc_log_data(sc.read_h5ad(h5ad_path))
    if bool(data_cfg.get("use_hvg", False)) and "highly_variable" in adata.var:
        adata = adata[:, adata.var["highly_variable"]].copy()
    train_adata = _split_adata(adata, split_payload, "train")
    val_adata = _split_adata(adata, split_payload, "val")
    test_adata = _split_adata(adata, split_payload, "test")

    dataset_name = str(model_cfg.get("ot_gene_pert_dataset_name", task["dataset"]))
    ot_root = _resolve(model_cfg.get("ot_gene_pert_root", "./ot-gene-pert"), base=REPO_ROOT)
    artifacts = prepare_ot_gene_pert_data(
        adata=adata,
        train_adata=train_adata,
        val_adata=val_adata,
        test_adata=test_adata,
        batch_size=int(train_cfg.get("batch_size", 64)),
        dataset_name=dataset_name,
        ot_gene_pert_root=str(ot_root),
        use_go=bool(model_cfg.get("ot_gene_pert_use_go", False)),
        use_string=bool(model_cfg.get("ot_gene_pert_use_string", False)),
        use_hig2vec=bool(model_cfg.get("ot_gene_pert_use_hig2vec", False)),
        hig2vec_path=model_cfg.get("ot_gene_pert_hig2vec_path"),
        use_pcnet_rw=bool(model_cfg.get("ot_gene_pert_use_pcnet_rw", False)),
        pcnet_graph_path=model_cfg.get("ot_gene_pert_pcnet_graph_path"),
        pcnet_walk_steps=int(model_cfg.get("ot_gene_pert_pcnet_walk_steps", 3)),
        pcnet_restart_prob=float(model_cfg.get("ot_gene_pert_pcnet_restart_prob", 0.15)),
    )

    model_type = str(model_cfg.get("ot_gene_pert_model_type"))
    model = build_ot_gene_pert_model(
        artifacts,
        n_genes=train_adata.n_vars,
        ablation_model=model_cfg.get("ot_gene_pert_ablation"),
        model_type=model_type,
        hidden_dim=int(model_cfg.get("ot_gene_pert_hidden_dim", 128)),
        latent_dim=int(model_cfg.get("ot_gene_pert_latent_dim", 96)),
        noise_dim=int(model_cfg.get("ot_gene_pert_noise_dim", 0)),
        low_rank=int(model_cfg.get("ot_gene_pert_low_rank", 128)),
        lora_rank=int(model_cfg.get("ot_gene_pert_lora_rank", 16)),
        dropout=float(model_cfg.get("ot_gene_pert_dropout", 0.05)),
        retrieval_topk=int(model_cfg.get("ot_gene_pert_retrieval_topk", 8)),
        retrieval_temperature=float(model_cfg.get("ot_gene_pert_retrieval_temperature", 0.2)),
        graph_mix_layers=int(model_cfg.get("ot_gene_pert_graph_mix_layers", 2)),
        graph_mix_topk=int(model_cfg.get("ot_gene_pert_graph_mix_topk", 8)),
        graph_mix_temperature=float(model_cfg.get("ot_gene_pert_graph_mix_temperature", 0.2)),
    ).to(device)
    _load_checkpoint(model, checkpoint_path, device)
    model.eval()
    if not getattr(model, "uses_perturbation_bank", False):
        raise ValueError(f"{model_type} does not expose a perturbation bank")

    llm_map = _load_llm_embeddings(artifacts.modules["root"])
    train_filtered = _filter_conditions_with_embeddings(_ensure_gene_name_column(train_adata), llm_map)
    val_filtered = _filter_conditions_with_embeddings(_ensure_gene_name_column(val_adata), llm_map)
    test_filtered = _filter_conditions_with_embeddings(_ensure_gene_name_column(test_adata), llm_map)
    available = set(train_filtered.obs["condition"].astype(str))
    available.update(val_filtered.obs["condition"].astype(str))
    available.update(test_filtered.obs["condition"].astype(str))
    pert_genes = sorted(
        gene
        for condition in available
        if condition != "ctrl"
        for gene in condition.split("+")
        if gene != "ctrl"
    )
    pert_gene_to_idx = {gene: index for index, gene in enumerate(pert_genes)}
    bank_names = artifacts.bank_condition_names or []
    bank_primary = artifacts.bank_primary_pert_names
    bank_idx = artifacts.bank_gene_pert_idx.to(device)
    bank_deltas = artifacts.bank_deltas.to(device)
    gene_embs = [embedding.to(device) for embedding in artifacts.gene_embs_list]
    source_names = _source_names(len(gene_embs))
    retrieval_active = model_type != "retrieval_no_prior_sourcewise_lowrank"
    true_data = {"train": train_filtered, "val": val_filtered, "test": test_filtered}

    edge_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    graph_rows: list[dict[str, Any]] = []
    raw_rows: list[dict[str, Any]] = []
    for split_name in split_names:
        split_data = true_data[split_name]
        conditions = [
            str(value)
            for value in split_data.obs["condition"].astype(str).unique()
            if value != "ctrl" and condition_is_single_gene(value)
        ]
        for query_number, condition in enumerate(conditions):
            query_gene = condition_to_primary_pert(condition)
            if query_gene not in pert_gene_to_idx:
                continue
            query_idx = torch.tensor([pert_gene_to_idx[query_gene]], dtype=torch.long, device=device)
            query_target = _matrix_mean(split_data[split_data.obs["condition"].astype(str) == condition])
            control_inputs = _make_control_inputs(
                split_data,
                artifacts.train_ctrl_mean,
                control_mode,
                control_repeats,
                seed + query_number,
            )
            bank_mask = _make_bank_mask(condition, bank_names, bank_primary, device)
            for repeat, control_array in enumerate(control_inputs):
                x = torch.tensor(control_array, dtype=torch.float32, device=device)
                with torch.no_grad():
                    output = model(
                        x,
                        gene_embs,
                        query_idx,
                        bank_gene_pert_idx=bank_idx,
                        bank_deltas=bank_deltas,
                        bank_valid_mask=bank_mask,
                        return_aux=True,
                    )
                    scores, source_weights, graph_debug, per_source_scores = _retrieval_scores(
                        model, x, gene_embs, query_idx, bank_idx, bank_mask
                    )
                source_weight_map = {
                    f"source_weight_{name}": float(source_weights[index].item())
                    for index, name in enumerate(source_names)
                }
                retrieved = output.get("retrieved_delta_prior")
                retrieved_metrics = {}
                if retrieved is not None:
                    retrieved_metrics = _delta_metrics(
                        retrieved[0].detach().cpu().numpy(), query_target
                    )
                debug = output.get("retrieval_debug") or {}
                for topk in topk_values:
                    ranked = _rank_rows(
                        scores=scores,
                        bank_deltas=bank_deltas,
                        bank_mask=bank_mask,
                        topk=topk,
                        temperature=float(model.retrieval_temperature),
                    )
                    selected_metrics = {}
                    if ranked:
                        selected_weights = torch.tensor(
                            [row[2] for row in ranked], dtype=bank_deltas.dtype, device=device
                        )
                        selected_positions = torch.tensor(
                            [row[0] for row in ranked], dtype=torch.long, device=device
                        )
                        selected_delta = torch.sum(
                            selected_weights.unsqueeze(1) * bank_deltas[selected_positions], dim=0
                        )
                        selected_metrics = {
                            f"selected_{key}": value
                            for key, value in _delta_metrics(
                                selected_delta.detach().cpu().numpy(), query_target
                            ).items()
                        }
                    summary = {
                        "dataset": task["dataset"],
                        "variant": task["variant"],
                        "fold": task["fold"],
                        "split": split_name,
                        "control_repeat": repeat,
                        "control_mode": control_mode,
                        "query_condition": condition,
                        "query_gene": query_gene,
                        "topk": topk,
                        "bank_size": len(bank_names),
                        "valid_bank_size": int(bank_mask.sum().item()) if bank_mask is not None else len(bank_names),
                        "retrieval_active": retrieval_active,
                        "ranking_kind": "retrieval" if retrieval_active else "latent_neighbor_control",
                        "retrieval_available": bool(ranked) and retrieval_active,
                        "model_debug_top_indices": debug.get("top_indices", []),
                        "model_debug_attention_weights": debug.get("attention_weights", []),
                        "effective_k": len(ranked),
                        **source_weight_map,
                        **{f"retrieved_{key}": value for key, value in retrieved_metrics.items()},
                        **selected_metrics,
                    }
                    summary_rows.append(summary)
                    for rank, (bank_position, similarity, weight) in enumerate(ranked, start=1):
                        candidate_metrics = _delta_metrics(
                            bank_deltas[bank_position].detach().cpu().numpy(), query_target
                        )
                        edge_rows.append({
                            **{key: value for key, value in summary.items() if not key.startswith("model_debug")},
                            "rank": rank,
                            "bank_position": bank_position,
                            "bank_condition": bank_names[bank_position],
                            "bank_gene": bank_primary[bank_position] if bank_primary else "",
                            "similarity": similarity,
                            "retrieval_weight": weight,
                            **{f"candidate_{key}": value for key, value in candidate_metrics.items()},
                        })
                    if graph_debug and graph_debug.get("query_neighbor_indices"):
                        graph_indices = graph_debug["query_neighbor_indices"]
                        graph_weights = graph_debug.get("query_neighbor_weights", [])
                        graph_sims = graph_debug.get("query_neighbor_similarities", [])
                        for rank, bank_position in enumerate(graph_indices, start=1):
                            if 0 <= bank_position < len(bank_names):
                                graph_rows.append({
                                    "dataset": task["dataset"], "variant": task["variant"], "fold": task["fold"],
                                    "split": split_name, "control_repeat": repeat,
                                    "query_condition": condition, "query_gene": query_gene,
                                    "topk": topk,
                                    "graph_rank": rank, "bank_position": bank_position,
                                    "bank_condition": bank_names[bank_position],
                                    "bank_gene": bank_primary[bank_position] if bank_primary else "",
                                    "graph_weight": graph_weights[rank - 1] if rank <= len(graph_weights) else "",
                                    "graph_similarity": graph_sims[rank - 1] if rank <= len(graph_sims) else "",
                                })
                if include_raw_baseline and per_source_scores is not None:
                    for source_index, source_name in enumerate(source_names):
                        raw_ranked = torch.topk(per_source_scores[:, source_index], k=min(8, len(bank_names)))
                        for rank, (bank_position, similarity) in enumerate(zip(raw_ranked.indices, raw_ranked.values), start=1):
                            position = int(bank_position.item())
                            raw_rows.append({
                                "dataset": task["dataset"], "variant": task["variant"], "fold": task["fold"],
                                "split": split_name, "control_repeat": repeat,
                                "query_condition": condition, "query_gene": query_gene,
                                "source": source_name, "rank": rank, "bank_position": position,
                                "bank_condition": bank_names[position],
                                "bank_gene": bank_primary[position] if bank_primary else "",
                                "raw_similarity": float(similarity.item()),
                            })

    metadata = {
        "dataset": task["dataset"], "variant": task["variant"], "fold": task["fold"],
        "model_type": model_type, "config_path": str(config_path),
        "split_path": str(split_path), "checkpoint_path": str(checkpoint_path),
        "n_genes": int(train_adata.n_vars), "n_bank_conditions": len(bank_names),
        "n_query_conditions": {name: len([c for c in true_data[name].obs["condition"].unique() if c != "ctrl"]) for name in split_names},
        "sources": source_names,
    }
    return edge_rows, summary_rows, graph_rows + raw_rows, metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="JSON task manifest")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--topk-values", type=int, nargs="+", default=[1, 4, 8])
    parser.add_argument("--splits", nargs="+", choices=["val", "test"], default=["val", "test"])
    parser.add_argument("--control-mode", choices=["train_mean", "split_mean", "sampled"], default="train_mean")
    parser.add_argument("--control-repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--include-raw-baseline", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.control_repeats < 1 or any(value < 0 for value in args.topk_values):
        raise ValueError("control-repeats must be positive and top-k values must be non-negative")
    device = torch.device(args.device)
    tasks = _load_tasks(_resolve(args.manifest, base=REPO_ROOT))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_edges: list[dict[str, Any]] = []
    all_summaries: list[dict[str, Any]] = []
    all_graph: list[dict[str, Any]] = []
    metadata: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    for task in tasks:
        label = f"{task['dataset']} / {task['variant']} / fold {task['fold']}"
        print(f"[retrieval-interpretability] {label}", flush=True)
        try:
            edges, summaries, graph_and_raw, task_metadata = _run_task(
                task,
                device=device,
                topk_values=args.topk_values,
                split_names=args.splits,
                control_mode=args.control_mode,
                control_repeats=args.control_repeats,
                seed=args.seed + int(task["fold"]),
                include_raw_baseline=args.include_raw_baseline,
            )
            all_edges.extend(edges)
            all_summaries.extend(summaries)
            all_graph.extend(graph_and_raw)
            metadata.append(task_metadata)
        except Exception as exc:  # keep a five-fold run auditable when one fold is unavailable
            failure = {"dataset": str(task["dataset"]), "variant": str(task["variant"]), "fold": str(task["fold"]), "error": repr(exc)}
            failures.append(failure)
            print(f"[retrieval-interpretability] FAILED {label}: {exc}", file=sys.stderr, flush=True)
            if not args.continue_on_error:
                raise

    _write_csv(args.output_dir / "retrieval_edges.csv", all_edges)
    _write_csv(args.output_dir / "query_summaries.csv", all_summaries)
    if all_graph:
        graph_rows = [row for row in all_graph if "graph_rank" in row]
        raw_rows = [row for row in all_graph if "source" in row]
        _write_csv(args.output_dir / "graph_edges.csv", graph_rows)
        if raw_rows:
            _write_csv(args.output_dir / "raw_source_edges.csv", raw_rows)
    run_metadata = {
        "manifest": str(_resolve(args.manifest, base=REPO_ROOT)),
        "device": str(device), "topk_values": args.topk_values,
        "splits": args.splits, "control_mode": args.control_mode,
        "control_repeats": args.control_repeats, "tasks": metadata, "failures": failures,
    }
    with (args.output_dir / "run_metadata.json").open("w") as handle:
        json.dump(run_metadata, handle, indent=2, default=_jsonable)
    print(f"Wrote {len(all_edges)} retrieval rows and {len(all_summaries)} query summaries to {args.output_dir}")
    if failures:
        print(f"Completed with {len(failures)} failed task(s); see run_metadata.json", file=sys.stderr)


if __name__ == "__main__":
    main()
