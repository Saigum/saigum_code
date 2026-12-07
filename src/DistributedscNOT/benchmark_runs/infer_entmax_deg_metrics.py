#!/usr/bin/env python3
"""Score trained Entmax OT-Gene-Pert checkpoints for DE agreement.

The script is task-parallel under ``torchrun``: each rank evaluates a disjoint
subset of dataset/variant/fold tasks, writes one task JSON, and rank zero
creates the aggregate summary.  It does not retrain or alter checkpoints.

Two DE protocols are reported for every task:

``computed``
    Both observed and generated perturbed cells are compared with the same
    sampled control cells using a Welch-statistic gene ranking.

``precomputed``
    Generated cells still receive the Welch ranking, while observed DE labels
    come from the H5AD ``top_non_dropout_de_20`` and
    ``rank_genes_groups_cov_all`` annotations.

The top-100/top-200 PCC fields use the observed ranking for the selected
protocol.  Delta PCC centers both means on the same control mean.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import zlib
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

# Scanpy imports Numba-decorated helpers at import time.  The source tree is
# mounted read-only on some nodes, so disable Numba's source cache first.
import numba

_original_njit = numba.njit


def _non_caching_njit(*args: Any, **kwargs: Any):
    kwargs["cache"] = False
    return _original_njit(*args, **kwargs)


numba.njit = _non_caching_njit
os.environ.setdefault("MPLCONFIGDIR", "/tmp/distributedscnot_mplconfig")

import scanpy as sc  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import yaml  # noqa: E402

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmark_runs.entmax_deg_metrics import (  # noqa: E402
    aggregate_rows,
    set_metrics,
    top_k_pcc_metrics,
    top_welch_genes,
    top_welch_genes_from_stats,
)
from finnish_model import (  # noqa: E402
    _build_bank_valid_mask,
    _filter_conditions_with_embeddings,
    _model_forward,
    _ensure_gene_name_column,
    build_ot_gene_pert_model,
    condition_is_single_gene,
    condition_to_primary_pert,
    prepare_ot_gene_pert_data,
)
from utils import perform_qc_log_data  # noqa: E402


DEFAULT_PRECOMPUTED_LABEL_KEY = "top_non_dropout_de_20"
DEFAULT_PRECOMPUTED_RANK_KEY = "rank_genes_groups_cov_all"
# Bump this whenever the meaning or implementation of a stored metric result
# changes.  It keeps a resumed run from silently reusing results made by the
# pre-canonical-index evaluator.
INFERENCE_SCHEMA_VERSION = 2


def _stamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
        return value if np.isfinite(value) else None
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # A pre-emption or node failure must not leave a syntactically valid-looking
    # partial result that causes a later resume to skip the task.
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            json.dump(_jsonable(payload), handle, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _task_result_path(output_root: Path, task: dict[str, Any]) -> Path:
    return (
        output_root
        / "runs"
        / str(task["dataset"])
        / str(task["variant"])
        / f"fold_{int(task['fold'])}"
        / "deg_metrics.json"
    )


def _result_is_reusable(
    result_path: Path,
    task: dict[str, Any],
    args: argparse.Namespace,
) -> bool:
    """Return true only for a complete result from this evaluator protocol."""
    if not result_path.is_file() or args.force:
        return False
    try:
        with result_path.open() as handle:
            result = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return False
    return _result_matches_request(result, task, args)


def _result_matches_request(
    result: dict[str, Any],
    task: dict[str, Any],
    args: argparse.Namespace,
) -> bool:
    try:
        fold = int(result.get("fold", -1))
        deg_top_k = int(result.get("deg_top_k", -1))
    except (TypeError, ValueError):
        return False
    return (
        result.get("inference_schema_version") == INFERENCE_SCHEMA_VERSION
        and result.get("dataset") == task["dataset"]
        and result.get("variant") == task["variant"]
        and fold == int(task["fold"])
        and result.get("control_mode") == args.control_mode
        and deg_top_k == int(args.deg_top_k)
        and int(result.get("prediction_batch_size", -1)) == int(args.prediction_batch_size)
        and int(result.get("seed", -1)) == int(args.seed)
        and result.get("precomputed_label_key") == args.precomputed_label_key
        and result.get("precomputed_rank_key") == args.precomputed_rank_key
    )


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open() as handle:
        payload = yaml.safe_load(handle) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a mapping in config: {path}")
    return payload


def _resolve(path_value: str | Path, *, base: Path = REPO_ROOT) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else (base / path).resolve()


def _dense_matrix(value: Any) -> np.ndarray:
    if hasattr(value, "toarray"):
        value = value.toarray()
    array = np.asarray(value, dtype=np.float32)
    if array.ndim == 1:
        array = array.reshape(1, -1)
    return array


def _split_adata(adata: Any, split_payload: dict[str, Any], split_name: str):
    key = f"{split_name}_conds" if f"{split_name}_conds" in split_payload else split_name
    if key not in split_payload:
        raise KeyError(f"Split JSON has no {split_name!r} or {split_name + '_conds'!r}")
    conditions = set(map(str, split_payload[key])) | {"ctrl"}
    return adata[adata.obs["condition"].astype(str).isin(conditions)].copy()


def _load_eval_data(config: dict[str, Any], split_path: Path):
    data_cfg = config.get("data", {})
    model_cfg = config.get("model", {})
    h5ad_path = _resolve(data_cfg["h5ad_path"])
    adata = perform_qc_log_data(sc.read_h5ad(h5ad_path))
    if bool(data_cfg.get("use_hvg", False)):
        if "highly_variable" not in adata.var:
            raise KeyError(f"use_hvg=True but highly_variable is absent: {h5ad_path}")
        adata = adata[:, adata.var["highly_variable"]].copy()
    with split_path.open() as handle:
        split_payload = json.load(handle)
    train_adata = _split_adata(adata, split_payload, "train")
    val_adata = _split_adata(adata, split_payload, "val")
    test_adata = _split_adata(adata, split_payload, "test")
    if bool(model_cfg.get("ot_gene_pert_filter_single_gene_only", False)):
        keep = adata.obs["condition"].astype(str).map(condition_is_single_gene) | (
            adata.obs["condition"].astype(str) == "ctrl"
        )
        adata = adata[keep].copy()
        train_adata = train_adata[
            train_adata.obs["condition"].astype(str).map(condition_is_single_gene)
            | (train_adata.obs["condition"].astype(str) == "ctrl")
        ].copy()
        val_adata = val_adata[
            val_adata.obs["condition"].astype(str).map(condition_is_single_gene)
            | (val_adata.obs["condition"].astype(str) == "ctrl")
        ].copy()
        test_adata = test_adata[
            test_adata.obs["condition"].astype(str).map(condition_is_single_gene)
            | (test_adata.obs["condition"].astype(str) == "ctrl")
        ].copy()
    return adata, train_adata, val_adata, test_adata


def _annotation_condition_map(adata: Any) -> dict[str, str]:
    if "condition_name" not in adata.obs:
        return {str(condition): str(condition) for condition in adata.obs["condition"].astype(str).unique()}
    output: dict[str, str] = {}
    for condition, condition_name in adata.obs[["condition", "condition_name"]].drop_duplicates().itertuples(index=False):
        output.setdefault(str(condition), str(condition_name))
    return output


def _annotation_gene_indices(adata: Any, key: str, condition_name: str, n_genes: int) -> np.ndarray:
    annotations = adata.uns.get(key, {})
    if not hasattr(annotations, "get"):
        return np.empty(0, dtype=np.int64)
    ranked = annotations.get(condition_name)
    if ranked is None:
        return np.empty(0, dtype=np.int64)
    identifiers: dict[str, int] = {str(name): index for index, name in enumerate(adata.var_names)}
    for column in ("gene_name", "ensembl_id"):
        if column in adata.var:
            for index, name in enumerate(adata.var[column].astype(str).to_numpy()):
                if name not in {"nan", "None"}:
                    identifiers.setdefault(name, index)
    output: list[int] = []
    seen: set[int] = set()
    for value in np.asarray(ranked).reshape(-1):
        index = identifiers.get(str(value))
        if index is not None and index not in seen and 0 <= index < n_genes:
            output.append(index)
            seen.add(index)
    return np.asarray(output, dtype=np.int64)


def _model_kwargs(model_cfg: dict[str, Any]) -> dict[str, Any]:
    return {
        "n_genes": 0,  # filled from the prepared training matrix
        "ablation_model": model_cfg.get("ot_gene_pert_ablation"),
        "model_type": str(model_cfg.get("ot_gene_pert_model_type")),
        "hidden_dim": int(model_cfg.get("ot_gene_pert_hidden_dim", 128)),
        "latent_dim": int(model_cfg.get("ot_gene_pert_latent_dim", 96)),
        "noise_dim": int(model_cfg.get("ot_gene_pert_noise_dim", 0)),
        "low_rank": int(model_cfg.get("ot_gene_pert_low_rank", 128)),
        "lora_rank": int(model_cfg.get("ot_gene_pert_lora_rank", 16)),
        "dropout": float(model_cfg.get("ot_gene_pert_dropout", 0.05)),
        "retrieval_topk": int(model_cfg.get("ot_gene_pert_retrieval_topk", 8)),
        "retrieval_temperature": float(model_cfg.get("ot_gene_pert_retrieval_temperature", 0.2)),
        "retrieval_mode": str(model_cfg.get("ot_gene_pert_retrieval_mode", "topk")),
        "retrieval_alpha": float(model_cfg.get("ot_gene_pert_retrieval_alpha", 1.5)),
        "learn_retrieval_alpha": bool(model_cfg.get("ot_gene_pert_learn_retrieval_alpha", False)),
        "retrieval_alpha_min": float(model_cfg.get("ot_gene_pert_retrieval_alpha_min", 1.1)),
        "retrieval_alpha_max": float(model_cfg.get("ot_gene_pert_retrieval_alpha_max", 2.0)),
        "entmax_bisection_iterations": int(model_cfg.get("ot_gene_pert_entmax_bisection_iterations", 50)),
        "graph_mix_layers": int(model_cfg.get("ot_gene_pert_graph_mix_layers", 2)),
        "graph_mix_topk": int(model_cfg.get("ot_gene_pert_graph_mix_topk", 8)),
        "graph_mix_temperature": float(model_cfg.get("ot_gene_pert_graph_mix_temperature", 0.2)),
        "od_rsr_candidate_topk_per_source": int(model_cfg.get("ot_gene_pert_od_rsr_candidate_topk_per_source", 16)),
        "od_rsr_candidate_pool_size": int(model_cfg.get("ot_gene_pert_od_rsr_candidate_pool_size", 64)),
        "od_rsr_max_selected": int(model_cfg.get("ot_gene_pert_od_rsr_max_selected", 8)),
        "od_rsr_key_dim": int(model_cfg.get("ot_gene_pert_od_rsr_key_dim", 128)),
        "od_rsr_response_dim": int(model_cfg.get("ot_gene_pert_od_rsr_response_dim", 64)),
    }


def _load_model_and_artifacts(
    config: dict[str, Any],
    adata: Any,
    train_adata: Any,
    val_adata: Any,
    test_adata: Any,
    device: torch.device,
    *,
    build_loaders: bool = False,
):
    model_cfg = config.get("model", {})
    artifacts = prepare_ot_gene_pert_data(
        adata=adata,
        train_adata=train_adata,
        val_adata=val_adata,
        test_adata=test_adata,
        batch_size=int(config.get("training", {}).get("batch_size", 64)),
        dataset_name=str(model_cfg.get("ot_gene_pert_dataset_name", "")),
        ot_gene_pert_root=str(_resolve(model_cfg.get("ot_gene_pert_root", "./ot-gene-pert"))),
        use_go=bool(model_cfg.get("ot_gene_pert_use_go", False)),
        use_string=bool(model_cfg.get("ot_gene_pert_use_string", False)),
        use_hig2vec=bool(model_cfg.get("ot_gene_pert_use_hig2vec", False)),
        hig2vec_path=model_cfg.get("ot_gene_pert_hig2vec_path"),
        use_pcnet_rw=bool(model_cfg.get("ot_gene_pert_use_pcnet_rw", False)),
        pcnet_graph_path=model_cfg.get("ot_gene_pert_pcnet_graph_path"),
        pcnet_walk_steps=int(model_cfg.get("ot_gene_pert_pcnet_walk_steps", 3)),
        pcnet_restart_prob=float(model_cfg.get("ot_gene_pert_pcnet_restart_prob", 0.15)),
        build_loaders=build_loaders,
    )
    kwargs = _model_kwargs(model_cfg)
    kwargs["n_genes"] = int(train_adata.n_vars)
    model = build_ot_gene_pert_model(artifacts, **kwargs).to(device)
    checkpoint_path = _resolve(config["training"]["output_dir"]) / "ot_gene_pert_model.pth"
    state = torch.load(checkpoint_path, map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state, strict=True)
    model.eval()
    return artifacts, model


def _mean_from_adata(adata: Any, *, chunk_size: int) -> np.ndarray:
    stats = _RunningStats(int(adata.n_vars))
    for start in range(0, int(adata.n_obs), chunk_size):
        stats.update(_dense_matrix(adata.X[start : min(start + chunk_size, adata.n_obs)]))
    return stats.mean


class _RunningStats:
    """Streaming count/mean/M2 accumulator for cell-by-gene matrices."""

    def __init__(self, n_genes: int):
        self.count = 0
        self.mean = np.zeros(n_genes, dtype=np.float64)
        self.m2 = np.zeros(n_genes, dtype=np.float64)

    def update(self, values: np.ndarray) -> None:
        values = np.asarray(values, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != self.mean.size or values.shape[0] == 0:
            return
        count = values.shape[0]
        batch_mean = values.mean(axis=0)
        batch_m2 = ((values - batch_mean) ** 2).sum(axis=0)
        if self.count == 0:
            self.count = count
            self.mean = batch_mean
            self.m2 = batch_m2
            return
        total = self.count + count
        delta = batch_mean - self.mean
        self.m2 += batch_m2 + delta * delta * self.count * count / total
        self.mean += delta * count / total
        self.count = total

    @property
    def variance(self) -> np.ndarray:
        if self.count < 2:
            return np.zeros_like(self.mean)
        return self.m2 / (self.count - 1)


def _control_matrix(
    train_adata: Any,
    test_adata: Any,
    n_rows: int,
    *,
    mode: str,
    seed: int,
) -> np.ndarray:
    train_control_adata = train_adata[train_adata.obs["condition"].astype(str) == "ctrl"]
    test_control_adata = test_adata[test_adata.obs["condition"].astype(str) == "ctrl"]
    if train_control_adata.n_obs == 0 or test_control_adata.n_obs == 0:
        raise ValueError("Both train and test splits must contain control cells")
    if mode == "train_mean":
        return np.repeat(_mean_from_adata(train_control_adata, chunk_size=4096)[None, :], n_rows, axis=0)
    if mode == "test_mean":
        return np.repeat(_mean_from_adata(test_control_adata, chunk_size=4096)[None, :], n_rows, axis=0)
    if mode != "matched_test":
        raise ValueError(f"Unknown control mode: {mode}")
    rng = np.random.default_rng(seed)
    indices = rng.choice(test_control_adata.n_obs, size=n_rows, replace=test_control_adata.n_obs < n_rows)
    return _dense_matrix(test_control_adata.X[indices])


@torch.no_grad()
def _predict_batch(
    model: torch.nn.Module,
    condition: str,
    controls: np.ndarray,
    *,
    gene_index: int,
    artifacts: Any,
    gene_embs: list[torch.Tensor],
    device: torch.device,
) -> np.ndarray:
    bank_idx = artifacts.bank_gene_pert_idx.to(device) if artifacts.bank_gene_pert_idx is not None else None
    bank_deltas = artifacts.bank_deltas.to(device) if artifacts.bank_deltas is not None else None
    bank_mask = _build_bank_valid_mask(
        current_condition_name=condition,
        bank_condition_names=artifacts.bank_condition_names,
        bank_primary_pert_names=artifacts.bank_primary_pert_names,
        device=device,
    )
    query_idx = torch.tensor([gene_index], dtype=torch.long, device=device)
    control_batch = torch.as_tensor(controls, dtype=torch.float32, device=device)
    _validate_retrieval_inputs(
        condition=condition,
        query_idx=query_idx,
        bank_idx=bank_idx,
        bank_deltas=bank_deltas,
        bank_mask=bank_mask,
        gene_embs=gene_embs,
    )
    output = _model_forward(
        model,
        control_batch,
        gene_embs,
        query_idx,
        bank_gene_pert_idx=bank_idx,
        bank_deltas=bank_deltas,
        bank_valid_mask=bank_mask,
        return_aux=False,
    )
    return output.detach().cpu().numpy().astype(np.float32, copy=False)


def _validate_retrieval_inputs(
    *,
    condition: str,
    query_idx: torch.Tensor,
    bank_idx: torch.Tensor | None,
    bank_deltas: torch.Tensor | None,
    bank_mask: torch.Tensor | None,
    gene_embs: list[torch.Tensor],
) -> None:
    """Raise a useful CPU-side error before an invalid CUDA index is used.

    All embedding rows are constructed from the same ``pert_gene_names``
    mapping in ``prepare_ot_gene_pert_data``.  This check is intentionally
    kept at the inference boundary because a stale/reconstructed mapping
    otherwise turns into an asynchronous device-side assertion in the model.
    """
    if query_idx.ndim != 1 or query_idx.numel() == 0:
        raise ValueError(f"Invalid empty query perturbation index for {condition!r}")
    for source_idx, embedding in enumerate(gene_embs):
        n_rows = int(embedding.shape[0])
        query_min = int(query_idx.min().item())
        query_max = int(query_idx.max().item())
        if query_min < 0 or query_max >= n_rows:
            raise IndexError(
                f"Query perturbation index out of bounds for {condition!r}: "
                f"source={source_idx} query_range=[{query_min}, {query_max}] rows={n_rows}"
            )
        if bank_idx is not None and bank_idx.numel():
            bank_min = int(bank_idx.min().item())
            bank_max = int(bank_idx.max().item())
            if bank_min < 0 or bank_max >= n_rows:
                raise IndexError(
                    f"Retrieval bank index out of bounds for {condition!r}: "
                    f"source={source_idx} bank_range=[{bank_min}, {bank_max}] rows={n_rows}"
                )
    if bank_idx is not None and bank_deltas is not None:
        if bank_idx.ndim != 1 or bank_deltas.ndim != 2 or bank_idx.shape[0] != bank_deltas.shape[0]:
            raise ValueError(
                f"Retrieval bank shape mismatch for {condition!r}: "
                f"indices={tuple(bank_idx.shape)} deltas={tuple(bank_deltas.shape)}"
            )
    if bank_mask is not None and bank_idx is not None and bank_mask.shape != bank_idx.shape:
        raise ValueError(
            f"Retrieval validity mask shape mismatch for {condition!r}: "
            f"mask={tuple(bank_mask.shape)} indices={tuple(bank_idx.shape)}"
        )


def _score_condition_from_stats(
    *,
    predicted_stats: _RunningStats,
    observed_stats: _RunningStats,
    control_stats: _RunningStats,
    annotation_true_20: np.ndarray,
    annotation_ranked: np.ndarray,
    top_k: int,
) -> dict[str, dict[str, Any]]:
    predicted_mean = predicted_stats.mean
    observed_mean = observed_stats.mean
    control_mean = control_stats.mean
    max_rank = max(top_k, 200)
    predicted_ranked = top_welch_genes_from_stats(
        n_perturbed=predicted_stats.count,
        perturbed_mean=predicted_stats.mean,
        perturbed_var=predicted_stats.variance,
        n_control=control_stats.count,
        control_mean=control_stats.mean,
        control_var=control_stats.variance,
        top_k=max_rank,
    )
    observed_ranked = top_welch_genes_from_stats(
        n_perturbed=observed_stats.count,
        perturbed_mean=observed_stats.mean,
        perturbed_var=observed_stats.variance,
        n_control=control_stats.count,
        control_mean=control_stats.mean,
        control_var=control_stats.variance,
        top_k=max_rank,
    )
    n_genes = observed_stats.mean.size

    protocols = {
        "computed": {
            "true_20": observed_ranked[:top_k],
            "ranked": observed_ranked,
            "label_source": "welch_t_abs(ground_truth_perturbed_vs_control)",
        },
        "precomputed": {
            "true_20": annotation_true_20[:top_k],
            "ranked": annotation_ranked[:max_rank],
            "label_source": "h5ad:top_non_dropout_de_20",
        },
    }
    output: dict[str, dict[str, Any]] = {}
    for protocol, values in protocols.items():
        set_result = set_metrics(values["true_20"], predicted_ranked[:top_k], n_genes)
        pcc_100 = top_k_pcc_metrics(predicted_mean, observed_mean, control_mean, values["ranked"][:100])
        pcc_200 = top_k_pcc_metrics(predicted_mean, observed_mean, control_mean, values["ranked"][:200])
        set_result.update(
            {
                "test/deg100_delta_pcc": pcc_100["delta_pcc"],
                "test/deg_100_pcc": pcc_100["pcc"],
                "test/deg200delta_pcc": pcc_200["delta_pcc"],
                # Keep the requested spelling as an alias for the delta
                # top-200 PCC, and also expose the unambiguous regular name.
                "test/deg_200delta_pcc": pcc_200["delta_pcc"],
                "test/deg_200_pcc": pcc_200["pcc"],
            }
        )
        output[protocol] = {
            "metrics": set_result,
            "label_source": values["label_source"],
            "true_deg_indices": [int(index) for index in values["true_20"]],
            "predicted_deg_indices": [int(index) for index in predicted_ranked[:top_k]],
            "observed_ranked_count": int(len(values["ranked"])),
        }
    return output


def evaluate_task(task: dict[str, Any], *, device: torch.device, args: argparse.Namespace) -> dict[str, Any]:
    config_path = _resolve(task["config_path"])
    split_path = _resolve(task["split_path"])
    checkpoint_path = _resolve(task["checkpoint_path"])
    config = _read_yaml(config_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    adata, train_adata, val_adata, test_adata = _load_eval_data(config, split_path)
    artifacts, model = _load_model_and_artifacts(config, adata, train_adata, val_adata, test_adata, device)
    llm_map = artifacts.modules["root"] / "dataset" / "gene_embs.pickle"
    # prepare_ot_gene_pert_data performs this same embedding filter internally;
    # use its map to keep the evaluation condition set identical to inference.
    import pickle

    with llm_map.open("rb") as handle:
        embedding_map = {str(key): value for key, value in pickle.load(handle).items()}
    train_filtered = _filter_conditions_with_embeddings(_ensure_gene_name_column(train_adata), embedding_map)
    val_filtered = _filter_conditions_with_embeddings(_ensure_gene_name_column(val_adata), embedding_map)
    test_filtered = _filter_conditions_with_embeddings(_ensure_gene_name_column(test_adata), embedding_map)
    if test_filtered.n_obs == 0:
        raise ValueError("No test cells remain after embedding filtering")

    pert_genes = list(artifacts.pert_gene_names or [])
    if not pert_genes:
        # Backward-compatible fallback for artifacts created before the
        # mapping was stored.  Include validation conditions: this is the
        # same index universe used by prepare_ot_gene_pert_data.
        available = (
            set(train_filtered.obs["condition"].astype(str))
            | set(val_filtered.obs["condition"].astype(str))
            | set(test_filtered.obs["condition"].astype(str))
        )
        pert_genes = sorted(
            gene
            for condition in available
            if condition != "ctrl"
            for gene in condition.split("+")
            if gene != "ctrl"
        )
    pert_gene_to_idx = {gene: index for index, gene in enumerate(pert_genes)}
    if any(int(embedding.shape[0]) != len(pert_genes) for embedding in artifacts.gene_embs_list):
        raise RuntimeError(
            "Prepared perturbation embedding rows do not match the stored "
            f"gene mapping: mapping={len(pert_genes)} "
            f"rows={[int(embedding.shape[0]) for embedding in artifacts.gene_embs_list]}"
        )
    condition_names = _annotation_condition_map(adata)
    gene_embs_device = [embedding.to(device) for embedding in artifacts.gene_embs_list]
    test_conditions = sorted(
        condition
        for condition in test_filtered.obs["condition"].astype(str).unique()
        if condition != "ctrl" and condition_is_single_gene(condition)
    )
    per_condition: dict[str, list[dict[str, Any]]] = defaultdict(list)
    test_cell_count = 0
    for condition_number, condition in enumerate(test_conditions):
        condition_adata = test_filtered[test_filtered.obs["condition"].astype(str) == condition]
        if condition_adata.n_obs == 0:
            continue
        primary_gene = condition_to_primary_pert(condition)
        if primary_gene not in pert_gene_to_idx:
            continue
        observed_stats = _RunningStats(int(condition_adata.n_vars))
        predicted_stats = _RunningStats(int(condition_adata.n_vars))
        control_stats = _RunningStats(int(condition_adata.n_vars))
        condition_seed = args.seed + int(task["fold"]) * 100003 + zlib.crc32(condition.encode("utf-8")) + condition_number
        for start in range(0, int(condition_adata.n_obs), args.prediction_batch_size):
            stop = min(start + args.prediction_batch_size, int(condition_adata.n_obs))
            observed_batch = _dense_matrix(condition_adata.X[start:stop])
            controls_batch = _control_matrix(
                train_filtered,
                test_filtered,
                stop - start,
                mode=args.control_mode,
                seed=condition_seed + start,
            )
            predicted_batch = _predict_batch(
                model,
                condition,
                controls_batch,
                gene_index=pert_gene_to_idx[primary_gene],
                artifacts=artifacts,
                gene_embs=gene_embs_device,
                device=device,
            )
            if predicted_batch.shape[0] != observed_batch.shape[0]:
                raise RuntimeError(
                    f"Prediction count mismatch for {condition}: "
                    f"predicted={predicted_batch.shape[0]} observed={observed_batch.shape[0]}"
                )
            observed_stats.update(observed_batch)
            control_stats.update(controls_batch)
            predicted_stats.update(predicted_batch)
        annotation_condition = condition_names.get(condition, condition)
        true_20 = _annotation_gene_indices(adata, args.precomputed_label_key, annotation_condition, observed_stats.mean.size)
        ranked = _annotation_gene_indices(adata, args.precomputed_rank_key, annotation_condition, observed_stats.mean.size)
        if true_20.size == 0:
            raise ValueError(f"No precomputed DE labels for test condition {condition!r} ({annotation_condition!r})")
        if ranked.size == 0:
            ranked = true_20
        scored = _score_condition_from_stats(
            predicted_stats=predicted_stats,
            observed_stats=observed_stats,
            control_stats=control_stats,
            annotation_true_20=true_20,
            annotation_ranked=ranked,
            top_k=args.deg_top_k,
        )
        test_cell_count += observed_stats.count
        for protocol, values in scored.items():
            per_condition[protocol].append(
                {
                    "condition": condition,
                    "n_observed_cells": int(observed_stats.count),
                    "n_predicted_cells": int(predicted_stats.count),
                    "metrics": values["metrics"],
                    "label_source": values["label_source"],
                    "true_deg_indices": values["true_deg_indices"],
                    "predicted_deg_indices": values["predicted_deg_indices"],
                }
            )
    return {
        "inference_schema_version": INFERENCE_SCHEMA_VERSION,
        "dataset": task["dataset"],
        "variant": task["variant"],
        "fold": int(task["fold"]),
        "config_path": str(config_path),
        "split_path": str(split_path),
        "checkpoint_path": str(checkpoint_path),
        "h5ad_path": str(_resolve(config["data"]["h5ad_path"])),
        "model_type": config.get("model", {}).get("ot_gene_pert_model_type"),
        "retrieval_mode": config.get("model", {}).get("ot_gene_pert_retrieval_mode"),
        "retrieval_alpha": config.get("model", {}).get("ot_gene_pert_retrieval_alpha"),
        "control_mode": args.control_mode,
        "prediction_batch_size": int(args.prediction_batch_size),
        "seed": int(args.seed),
        "precomputed_label_key": args.precomputed_label_key,
        "precomputed_rank_key": args.precomputed_rank_key,
        "deg_top_k": int(args.deg_top_k),
        "n_genes": int(train_filtered.n_vars),
        "n_test_conditions": int(len(test_conditions)),
        "n_test_cells": int(test_cell_count),
        "metrics": {
            protocol: aggregate_rows([
                row["metrics"] for row in rows
            ])
            for protocol, rows in per_condition.items()
        },
        "per_condition": dict(per_condition),
    }


def _init_distributed() -> tuple[int, int, int, bool]:
    if "RANK" not in os.environ:
        return 0, 1, 0, False
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        backend = "nccl"
    else:
        backend = "gloo"
    if backend == "nccl":
        # Make the rank-to-device assignment explicit.  Besides removing the
        # NCCL warning, this prevents a failed forward on one local device
        # from being reported as an unrelated barrier/device-mapping error.
        dist.init_process_group(
            backend=backend,
            rank=rank,
            world_size=world_size,
            device_id=torch.device(f"cuda:{local_rank}"),
        )
    else:
        dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
    return rank, world_size, local_rank, True


def _destroy_distributed(enabled: bool) -> None:
    if enabled and dist.is_initialized():
        dist.destroy_process_group()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--prediction-batch-size", type=int, default=512)
    parser.add_argument("--deg-top-k", type=int, default=20)
    parser.add_argument("--control-mode", choices=["matched_test", "test_mean", "train_mean"], default="matched_test")
    parser.add_argument("--precomputed-label-key", default=DEFAULT_PRECOMPUTED_LABEL_KEY)
    parser.add_argument("--precomputed-rank-key", default=DEFAULT_PRECOMPUTED_RANK_KEY)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.prediction_batch_size < 1 or args.deg_top_k < 1:
        raise ValueError("prediction-batch-size and deg-top-k must be positive")
    manifest_path = _resolve(args.manifest)
    output_root = _resolve(args.output_root)
    with manifest_path.open() as handle:
        payload = json.load(handle)
    tasks = payload.get("tasks", payload) if isinstance(payload, dict) else payload
    if not isinstance(tasks, list) or not tasks:
        raise ValueError("Manifest must contain a non-empty task list")

    rank, world_size, local_rank, distributed = _init_distributed()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    rank_root = output_root / "rank_outputs" / f"rank_{rank}"
    failures: list[dict[str, Any]] = []
    for task in tasks[rank::world_size]:
        result_path = _task_result_path(output_root, task)
        if _result_is_reusable(result_path, task, args):
            print(f"[{_stamp()}] rank={rank} reusing {result_path}", flush=True)
            continue
        label = f"{task['dataset']} / {task['variant']} / fold {task['fold']}"
        print(f"[{_stamp()}] rank={rank}/{world_size} evaluating {label}", flush=True)
        try:
            result = evaluate_task(task, device=device, args=args)
            _write_json(result_path, result)
        except Exception as exc:
            failure = {"task": task, "error": repr(exc), "rank": rank}
            failures.append(failure)
            _write_json(rank_root / f"failure_{task['dataset']}_{task['variant']}_fold_{task['fold']}.json", failure)
            print(f"[{_stamp()}] FAILED {label}: {exc}", file=sys.stderr, flush=True)

    if distributed:
        if torch.cuda.is_available():
            dist.barrier(device_ids=[local_rank])
        else:
            dist.barrier()
    if rank == 0:
        result_files = sorted(output_root.glob("runs/*/*/fold_*/deg_metrics.json"))
        results = []
        for path in result_files:
            with path.open() as handle:
                result = json.load(handle)
            result_task = {
                "dataset": result.get("dataset"),
                "variant": result.get("variant"),
                "fold": result.get("fold"),
            }
            if _result_matches_request(result, result_task, args):
                results.append(result)
        failure_files = sorted(output_root.glob("rank_outputs/rank_*/failure_*.json"))
        all_failures = []
        for path in failure_files:
            with path.open() as handle:
                failure = json.load(handle)
            # A later successful retry supersedes an earlier failure record.
            # Keep the failure file on disk for debugging, but do not report it
            # as an active failure in the aggregate summary.
            if not _result_is_reusable(_task_result_path(output_root, failure["task"]), failure["task"], args):
                all_failures.append(failure)
        summary = {
            "inference_schema_version": INFERENCE_SCHEMA_VERSION,
            "generated_at_utc": _stamp(),
            "manifest": str(manifest_path),
            "output_root": str(output_root),
            "world_size": world_size,
            "device": str(device),
            "control_mode": args.control_mode,
            "deg_top_k": args.deg_top_k,
            "precomputed_label_key": args.precomputed_label_key,
            "precomputed_rank_key": args.precomputed_rank_key,
            "result_count": len(results),
            "failure_count": len(all_failures),
            "results": results,
            "failures": all_failures,
        }
        _write_json(output_root / "summary.json", summary)
        print(f"[{_stamp()}] wrote {output_root / 'summary.json'} ({len(results)} results, {len(all_failures)} failures)", flush=True)
    _destroy_distributed(distributed)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
