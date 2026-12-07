"""Weak OT training script (single-GPU)

Converted from the DDP version: all torch.distributed / torchrun
infrastructure has been removed. Run directly with:

    python train.py --config_path config.yaml
"""

####### imports ###########################
import argparse
import gc
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional, Union

os.environ.setdefault("NUMBA_CACHE_DIR", "./numba_cache")
os.environ.setdefault("MPLCONFIGDIR", "./matplotlib")

import pickle
import numpy as np
import numba
import pandas as pd
_original_numba_njit = numba.njit


def _non_caching_njit(*args, **kwargs):
    kwargs["cache"] = False
    return _original_numba_njit(*args, **kwargs)


numba.njit = _non_caching_njit


def _wandb_disabled() -> bool:
    for key in ("WANDB_DISABLED", "WANDB_MODE"):
        value = os.environ.get(key, "")
        if value.lower() in {"true", "1", "yes", "disabled", "offline"}:
            return True
    return False

import scanpy as sc
import torch
from ignite.engine import Engine
from ignite.metrics import MaximumMeanDiscrepancy
from geomloss import SamplesLoss
from torch.nn import functional as F
from torch.optim import Adam, AdamW
from tqdm import tqdm

from sklearn.model_selection import train_test_split
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfTransformer

from torch_geometric.data import Data

from datasets import (
    PerturbationDataset,
    PerturbationDatasetExperiment,
    build_heterodata_from_root,
    build_heterodata_from_root_dummy,
    PerturbationContrastiveDataset,
)

from models import (
    PotentialNetworkv2,
    PotentialNetworkv3,
    TransportMapAttn,
    TransportMapGRN,
    PotentialNetwork,
    GeneExpressionAE,
    TransportMapAttnv2,
    TransportMapWithGeneOntology,
    SimpleCycleNetwork,
    AIDOCellPotentialNetwork,
    FiLMPotentialNetwork,
    TransportMapHyperNet,
    TransportMapPCNet,
    TransportMapMoE,
)
from utils import (
    perform_qc_log_data,
    print_model_params,
    CollectPValues,
    freeze,
    unfreeze,
    MeanAggregatedPseduoBulkMSE,
    load_nw_from_tsv,
    return_edge_index_from_nx,
    PseudoBulkDeltaPearson,
    PseudoBulkPearson,
    PseudoBulkSignFlipPercentage,
    PseudoBulkMSELoss,
    wass2,
    Wass2AllPredictions,
    ExactEarthMoversDistanceAllPredictions,
    SinkhornAllPredictions,
    SlicedWassersteinAllPredictions,
    MMDAllPredictions,
    pseudobulk_mse,
    load_pcnet_edge_index,
    valid_de_gene_indices,
)
import wandb

from gears.pertdata import PertData
from gears import GEARS
from gears.data_utils import DataSplitter
from gears.utils import print_sys
from gears.inference import evaluate

from pydantic import BaseModel, Field
from typing import Optional, Dict
from torch.optim.lr_scheduler import StepLR
import yaml

from finnish_model import (
    build_ot_gene_pert_model,
    collect_ot_gene_pert_predictions,
    compute_canonical_train_overlap,
    compute_deg_inference_metrics,
    condition_is_single_gene,
    prepare_ot_gene_pert_data,
    train_ot_gene_pert_model,
)


def parse_any_pert(p):
    return p.split('+')


def condition_to_primary_pert(condition: str) -> str:
    parts = str(condition).split('+')
    non_ctrl = [part for part in parts if part.lower() != 'ctrl']
    if not non_ctrl:
        return 'ctrl'
    return non_ctrl[0]


def build_pathway_cluster_assignments(
    gene_names: list[str],
    pathway_file: str,
    num_buckets: int,
    seed: int,
) -> tuple[torch.Tensor, dict[str, Any]]:
    if not os.path.exists(pathway_file):
        raise FileNotFoundError(f"Pathway routing file not found: {pathway_file}")

    pathway_df = pd.read_csv(pathway_file, sep='\t')
    if 'hgnc_symbol_ids' not in pathway_df.columns:
        raise ValueError(
            f"Expected 'hgnc_symbol_ids' in {pathway_file}, found {list(pathway_df.columns)}"
        )

    gene_to_pathways: dict[str, list[int]] = defaultdict(list)
    for pathway_idx, raw_genes in enumerate(pathway_df['hgnc_symbol_ids'].fillna('')):
        for gene in str(raw_genes).split(','):
            gene = gene.strip()
            if gene and gene != 'nan':
                gene_to_pathways[gene].append(pathway_idx)

    pathway_matrix = np.zeros((len(gene_names), len(pathway_df)), dtype=np.float32)
    for gene_idx, gene_name in enumerate(gene_names):
        for pathway_idx in gene_to_pathways.get(str(gene_name), []):
            pathway_matrix[gene_idx, pathway_idx] = 1.0

    covered_mask = pathway_matrix.sum(axis=1) > 0
    covered_count = int(covered_mask.sum())
    assignments = np.full(len(gene_names), -1, dtype=np.int64)
    bucket_sizes: list[int] = []
    effective_buckets = min(max(1, num_buckets), max(1, covered_count))
    if covered_count > 0:
        if effective_buckets == 1:
            labels = np.zeros(covered_count, dtype=np.int64)
        else:
            tfidf = TfidfTransformer(norm='l2', use_idf=True, smooth_idf=True).fit_transform(pathway_matrix[covered_mask])
            labels = KMeans(n_clusters=effective_buckets, random_state=seed, n_init=20).fit_predict(tfidf)
        assignments[covered_mask] = labels
        bucket_sizes = sorted(pd.Series(labels).value_counts().tolist(), reverse=True)

    stats = {
        'pathway_file': pathway_file,
        'num_pathways': int(len(pathway_df)),
        'num_genes': int(len(gene_names)),
        'num_covered_genes': covered_count,
        'num_uncovered_genes': int(len(gene_names) - covered_count),
        'coverage_pct': float((100.0 * covered_count / len(gene_names)) if gene_names else 0.0),
        'num_buckets_requested': int(num_buckets),
        'num_buckets_used': int(effective_buckets if covered_count > 0 else 0),
        'largest_bucket': int(max(bucket_sizes) if bucket_sizes else 0),
        'smallest_bucket': int(min(bucket_sizes) if bucket_sizes else 0),
        'median_bucket': float(np.median(bucket_sizes) if bucket_sizes else 0.0),
        'mean_bucket': float(np.mean(bucket_sizes) if bucket_sizes else 0.0),
    }
    return torch.tensor(assignments, dtype=torch.long), stats


def summarize_perturbation_bucket_coverage(
    conditions: list[str],
    gene2num: dict[str, int],
    expert_assignments: torch.Tensor,
) -> dict[str, Any]:
    pert_genes = sorted({condition_to_primary_pert(cond) for cond in conditions if condition_to_primary_pert(cond) != 'ctrl'})
    covered = 0
    uncovered = 0
    bucket_counts: dict[int, int] = defaultdict(int)
    missing_from_gene_space = 0
    for gene in pert_genes:
        gene_idx = gene2num.get(gene)
        if gene_idx is None:
            missing_from_gene_space += 1
            continue
        bucket = int(expert_assignments[gene_idx].item())
        if bucket >= 0:
            covered += 1
            bucket_counts[bucket] += 1
        else:
            uncovered += 1

    bucket_size_values = list(bucket_counts.values())
    return {
        'num_unique_perturbed_genes': len(pert_genes),
        'num_covered_perturbed_genes': covered,
        'num_uncovered_perturbed_genes': uncovered,
        'num_missing_from_gene_space': missing_from_gene_space,
        'coverage_pct': float((100.0 * covered / len(pert_genes)) if pert_genes else 0.0),
        'num_buckets_used_by_perturbations': len(bucket_counts),
        'largest_perturbation_bucket': int(max(bucket_size_values) if bucket_size_values else 0),
        'median_perturbation_bucket': float(np.median(bucket_size_values) if bucket_size_values else 0.0),
        'bucket_distribution': {str(k): int(v) for k, v in sorted(bucket_counts.items())},
    }


def build_pathway_supervision_data(
    gene_names: list[str],
    pathway_file: str,
    conditions: list[str],
) -> dict[str, Any]:
    if not os.path.exists(pathway_file):
        raise FileNotFoundError(f"Pathway supervision file not found: {pathway_file}")

    pathway_df = pd.read_csv(pathway_file, sep='\t')
    if 'hgnc_symbol_ids' not in pathway_df.columns:
        raise ValueError(
            f"Expected 'hgnc_symbol_ids' in {pathway_file}, found {list(pathway_df.columns)}"
        )

    gene_to_idx = {str(gene): idx for idx, gene in enumerate(gene_names)}
    num_genes = len(gene_names)

    pathway_gene_indices: list[torch.Tensor] = []
    pathway_specificity_weights: list[float] = []
    pert_gene_to_pathway_ids: dict[int, list[int]] = defaultdict(list)

    for _, row in pathway_df.iterrows():
        pathway_genes = sorted(
            {
                gene_to_idx[gene.strip()]
                for gene in str(row['hgnc_symbol_ids']).split(',')
                if gene.strip() and gene.strip() != 'nan' and gene.strip() in gene_to_idx
            }
        )
        if not pathway_genes:
            continue
        pathway_id = len(pathway_gene_indices)
        pathway_gene_indices.append(torch.tensor(pathway_genes, dtype=torch.long))
        specificity = float(np.log((1.0 + num_genes) / (1.0 + len(pathway_genes))) + 1.0)
        pathway_specificity_weights.append(specificity)
        for gene_idx in pathway_genes:
            pert_gene_to_pathway_ids[gene_idx].append(pathway_id)

    pertnum_to_gene_weights: dict[int, torch.Tensor] = {}
    for gene_idx, pathway_ids in pert_gene_to_pathway_ids.items():
        weight_vec = torch.zeros(num_genes, dtype=torch.float32)
        for pathway_id in pathway_ids:
            weight_vec[pathway_gene_indices[pathway_id]] += pathway_specificity_weights[pathway_id]
        positive = weight_vec > 0
        if positive.any():
            weight_vec[positive] = weight_vec[positive] / weight_vec[positive].mean().clamp_min(1e-8)
            pertnum_to_gene_weights[gene_idx] = weight_vec

    pert_genes = sorted({condition_to_primary_pert(cond) for cond in conditions if condition_to_primary_pert(cond) != 'ctrl'})
    covered_perts = 0
    for gene in pert_genes:
        gene_idx = gene_to_idx.get(gene)
        if gene_idx is not None and gene_idx in pert_gene_to_pathway_ids:
            covered_perts += 1

    return {
        'pathway_file': pathway_file,
        'pathway_gene_indices': pathway_gene_indices,
        'pathway_specificity_weights': pathway_specificity_weights,
        'pertnum_to_pathway_ids': dict(pert_gene_to_pathway_ids),
        'pertnum_to_gene_weights': pertnum_to_gene_weights,
        'stats': {
            'num_dataset_genes': num_genes,
            'num_supervised_genes': len(pert_gene_to_pathway_ids),
            'gene_coverage_pct': float(100.0 * len(pert_gene_to_pathway_ids) / num_genes) if num_genes else 0.0,
            'num_unique_perturbed_genes': len(pert_genes),
            'num_covered_perturbed_genes': covered_perts,
            'pert_coverage_pct': float(100.0 * covered_perts / len(pert_genes)) if pert_genes else 0.0,
            'num_pathways_used': len(pathway_gene_indices),
        },
    }


def compute_pathway_local_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    pertnums: torch.Tensor,
    pertnum_to_gene_weights: dict[int, torch.Tensor],
    device: torch.device,
) -> torch.Tensor:
    sample_losses = []
    for row_idx, pertnum in enumerate(pertnums.detach().cpu().tolist()):
        weights = pertnum_to_gene_weights.get(int(pertnum))
        if weights is None:
            continue
        weights = weights.to(device=device, dtype=pred.dtype)
        denom = weights.sum().clamp_min(1e-8)
        sample_losses.append((((pred[row_idx] - target[row_idx]) ** 2) * weights).sum() / denom)
    if not sample_losses:
        return pred.new_tensor(0.0)
    return torch.stack(sample_losses).mean()


def compute_pathway_delta_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    ctrl: torch.Tensor,
    pertnums: torch.Tensor,
    pathway_gene_indices: list[torch.Tensor],
    pathway_specificity_weights: list[float],
    pertnum_to_pathway_ids: dict[int, list[int]],
    device: torch.device,
) -> torch.Tensor:
    sample_losses = []
    delta_pred = pred - ctrl
    delta_true = target - ctrl
    for row_idx, pertnum in enumerate(pertnums.detach().cpu().tolist()):
        pathway_ids = pertnum_to_pathway_ids.get(int(pertnum), [])
        if not pathway_ids:
            continue
        pred_pathway_vals = []
        true_pathway_vals = []
        pathway_weights = []
        for pathway_id in pathway_ids:
            gene_idx = pathway_gene_indices[pathway_id].to(device=device)
            pred_pathway_vals.append(delta_pred[row_idx].index_select(0, gene_idx).mean())
            true_pathway_vals.append(delta_true[row_idx].index_select(0, gene_idx).mean())
            pathway_weights.append(pathway_specificity_weights[pathway_id])
        pred_vec = torch.stack(pred_pathway_vals)
        true_vec = torch.stack(true_pathway_vals)
        weights = torch.tensor(pathway_weights, device=device, dtype=pred.dtype)
        mse = (((pred_vec - true_vec) ** 2) * weights).sum() / weights.sum().clamp_min(1e-8)
        sample_losses.append(mse)
    if not sample_losses:
        return pred.new_tensor(0.0)
    return torch.stack(sample_losses).mean()


class _NoOpWandbRun:
    def log(self, *args, **kwargs):
        return None

    def finish(self):
        return None


def init_wandb_safely(**kwargs):
    try:
        return wandb.init(**kwargs)
    except Exception as exc:
        print(f"W&B disabled: {exc}")
        return _NoOpWandbRun()


############################
# Defaults (ALL-CAPS style)
############################
BATCH_SIZE = 4
HIDDEN_DIM = 256
NHEAD = 4
T_ITER = 5
Z_SIZE = 4
GAMMA = 0.1
PRETRAIN_STEPS = 2000
PRETRAIN_EPOCHS = 6
NUM_STEPS = 200
NUM_EPOCHS = 6
USE_EMBEDDINGS: bool = False
EMBEDDING_DIM = 768
USE_LATENT: bool = False
LATENT_DIM = 50
USE_GRAPH: bool = False
USE_SINKHORN: bool = False
USE_GEARS: bool = False
F_ITER: int = 3
WARMUP_EPOCHS = 2

PRETRAINING_BSZ = 8

H5AD_PATH = "/kaggle/input/adamsonautoencoderrepresentations/perturb_processed_latents.h5ad"
AE_WEIGHTS_PATH = "/kaggle/input/adamsonautoencoderrepresentations/autoencoder.pt"
GRN_TSV_PATH = "/kaggle/input/adamsongrns/arbreto_networks/adamson_ctrl_network.tsv"
EMBEDDINGS_JSON_PATH = "/kaggle/input/adamsonbertembedding/gene2embed_dnabert.json"
GO_ROOT_PATH = "godata/adamson"
AIDO_MODEL_PATH = "/scratch/saigum/DistributedscNOT/aido/"

TRAIN_SPLIT = 0.8
TEST_SPLIT = 0.2
VAL_SPLIT = 0.1

LAMBDA_DIRECTIONALITY = 0.8
LR_TRANSPORT = 1e-4
LR_POTENTIAL = 1e-4 
HYBRID_SINKHORN_WEIGHT = 0.3
HYBRID_POINTWISE_WEIGHT = 0.08


############################
# Config models
############################

class ModelConfig(BaseModel):
    hidden_dim: int = 256
    nhead: int = 8
    z_size: int = 128
    use_latent: bool = True
    use_graph: bool = False
    external_pert_embeddings_path: Optional[str] = None
    latent_dim: int = 64
    pert_embeddings_file: Optional[str] = None
    freeze_pert_gradients: Optional[bool] = False
    use_cheaper_potential: Optional[bool] = False
    use_aido_potential: Optional[bool] = False
    aido_model_path: str = AIDO_MODEL_PATH
    conditional_potential:bool=True
    use_film_potential:bool=False
    use_hypernetwork:bool=False
    use_pcnet:bool=False
    use_moe_decoder: bool = False
    moe_num_experts: int = 4
    moe_top_k: int = 2
    moe_prior_weight: float = 0.75
    moe_router_hidden_dim: Optional[int] = None
    moe_use_pathway_clusters: bool = False
    moe_pathway_file: Optional[str] = None
    moe_pathway_num_buckets: int = 32
    moe_pathway_cluster_seed: int = 0
    use_ot_gene_pert_model: bool = False
    ot_gene_pert_root: str = "../ot-gene-pert"
    ot_gene_pert_dataset_name: Optional[str] = None
    ot_gene_pert_ablation: Optional[str] = None
    ot_gene_pert_model_type: str = "flexible_embs"
    ot_gene_pert_use_go: bool = False
    ot_gene_pert_use_string: bool = False
    ot_gene_pert_filter_single_gene_only: bool = False
    ot_gene_pert_use_hig2vec: bool = False
    ot_gene_pert_hig2vec_path: Optional[str] = None
    ot_gene_pert_use_pcnet_rw: bool = False
    ot_gene_pert_pcnet_graph_path: Optional[str] = None
    ot_gene_pert_pcnet_walk_steps: int = 3
    ot_gene_pert_pcnet_restart_prob: float = 0.15
    ot_gene_pert_icnn_hidden: list[int] = Field(default_factory=lambda: [256, 256])
    ot_gene_pert_strong_convexity: float = 0.5
    ot_gene_pert_hidden_dim: int = 128
    ot_gene_pert_latent_dim: int = 96
    ot_gene_pert_noise_dim: int = 16
    ot_gene_pert_low_rank: int = 128
    ot_gene_pert_lora_rank: int = 16
    ot_gene_pert_dropout: float = 0.05
    ot_gene_pert_retrieval_topk: int = 8
    ot_gene_pert_retrieval_temperature: float = 0.2
    ot_gene_pert_retrieval_mode: str = "topk"
    ot_gene_pert_retrieval_alpha: float = 1.5
    ot_gene_pert_learn_retrieval_alpha: bool = False
    ot_gene_pert_retrieval_alpha_min: float = 1.1
    ot_gene_pert_retrieval_alpha_max: float = 2.0
    ot_gene_pert_entmax_bisection_iterations: int = 50
    ot_gene_pert_signed_retrieval_mode: str = "none"
    # v2 uses a bounded subtraction gate. Legacy signed aliases override
    # this field with their historical value explicitly.
    ot_gene_pert_signed_negative_ratio_max: float = 1.0
    ot_gene_pert_signed_negative_ratio_init: float = 0.05
    ot_gene_pert_signed_head_dim: int = 64
    # v2 signed-residual controls.  Defaults preserve every existing alias.
    ot_gene_pert_init_checkpoint_path: Optional[str] = None
    ot_gene_pert_signed_response_dim: int = 64
    ot_gene_pert_freeze_positive_retrieval: bool = False
    ot_gene_pert_signed_correction_enabled: bool = True
    # S3: independent Entmax alpha/temperature for the negative (signed)
    # branch. None keeps the legacy shared-with-positive-branch behavior.
    ot_gene_pert_signed_negative_retrieval_alpha: Optional[float] = None
    ot_gene_pert_signed_negative_retrieval_temperature: Optional[float] = None
    # Opt-in query-conditioned amplitude gain on the retrieved-delta scale,
    # fit from existing retrieval-diagnostic scalars (support size, effective
    # neighbor count, response disagreement). Disabled by default so existing
    # aliases remain reproducible.
    ot_gene_pert_retrieval_confidence_gain_enabled: bool = False
    ot_gene_pert_retrieval_confidence_gain_min: float = 0.5
    ot_gene_pert_retrieval_confidence_gain_max: float = 1.5
    # Stage A: train-only shared/specific response-program decomposition
    # (Delta_i = mu + B @ a_i). Disabled by default; only used by Stage B's
    # rank-consistency retrieval-pretraining loss below when both are set.
    ot_gene_pert_use_response_program_decomposition: bool = False
    # TAR-style target alignment (both disabled by default). The first
    # removes each bank row's own-target knockdown spike; the second writes a
    # retrieved relative self-knockdown at the query's own target gene
    # inside the retrieved delta prior (requires the first).
    ot_gene_pert_target_aligned_bank: bool = False
    ot_gene_pert_target_self_knockdown: bool = False
    # Welch-based DEG set-overlap/precision/recall/F1/jaccard and top-100/200
    # PCC metrics, computed automatically as part of ordinary test-time
    # metric serialization. Additive and read-only; does not affect training.
    ot_gene_pert_compute_deg_inference_metrics: bool = True
    ot_gene_pert_deg_inference_top_k: int = 20
    ot_gene_pert_graph_mix_layers: int = 2
    ot_gene_pert_graph_mix_topk: int = 8
    ot_gene_pert_graph_mix_temperature: float = 0.2
    ot_gene_pert_od_rsr_candidate_topk_per_source: int = 16
    ot_gene_pert_od_rsr_candidate_pool_size: int = 64
    ot_gene_pert_od_rsr_max_selected: int = 8
    ot_gene_pert_od_rsr_key_dim: int = 128
    ot_gene_pert_od_rsr_response_dim: int = 64

class DataConfig(BaseModel):
    h5ad_path: str
    grn_tsv_path: Optional[str] = None
    splits: dict = Field(default_factory=lambda: {"train": 0.8, "val": 0.1, "test": 0.1})
    split_json_path: Optional[str] = None
    ae_weights_path: Optional[str] = None
    go_root_path: Optional[str] = None
    subset_percent: Optional[float] = None
    use_hvg:bool=False

class TrainingConfig(BaseModel):
    batch_size: int = 32
    num_epochs: int = 10
    num_steps: int = 200
    t_iter: int = 5
    f_iter: int = 3
    gamma: float = 0.1
    lr_transport: float = 1e-4
    lr_potential: float = 1e-4
    lambda_directionality: float = 0.2
    use_sinkhorn: bool = False
    use_pseudobulk_mse: bool = False
    use_gene_ontology: bool = True
    weight_decay: float = 0.0
    lr_scheduler_step_size: Optional[int] = None
    lr_scheduler_gamma: Optional[float] = None
    ablate_potential_network: bool = False
    contrastive_pretraining: bool = False
    enforce_cycle_consistency: bool = False
    warmup_epochs: int = 0
    use_aido_potential: bool = False
    critic_drift: float = 0.0
    lambda_var_matching: float = 0.8
    lambda_cov_matching: float = 0.8
    validation_steps: Optional[int] = None
    test_steps: Optional[int] = None
    run_test: bool = True
    output_dir: str = "/scratch/saigum/ot_runs"
    foundation_emb_key: str = "X_aido_cell"
    foundation_pretrain_epochs: int = 3
    foundation_pretrain_batch_size: int = 256
    foundation_pretrain_lr: float = 5e-4
    moe_aux_loss_weight: float = 0.01
    wandb_run_name: Optional[str] = None
    pathway_supervision_file: Optional[str] = None
    pathway_local_loss_weight: float = 0.0
    pathway_delta_loss_weight: float = 0.0
    use_hybrid_distribution_loss: bool = True
    hybrid_sinkhorn_weight: float = HYBRID_SINKHORN_WEIGHT
    hybrid_pointwise_weight: float = HYBRID_POINTWISE_WEIGHT
    ot_gene_pert_n_critic_steps: int = 5
    ot_gene_pert_pretrain_epochs: int = 10
    ot_gene_pert_early_stop_patience: int = 20
    ot_gene_pert_pretrain_lr: float = 1e-3
    ot_gene_pert_recon_coeff: float = 0.01
    ot_gene_pert_use_sinkhorn_loss: bool = True
    ot_gene_pert_only_sinkhorn_val: bool = False
    ot_gene_pert_separate_deg_loss: bool = True
    ot_gene_pert_de_genes_coeff: float = 2.0
    ot_gene_pert_mean_mse_coeff: float = 0.3
    ot_gene_pert_pointwise_coeff: float = 0.0
    ot_gene_pert_delta_cosine_coeff: float = 0.0
    ot_gene_pert_delta_cosine_de_coeff: float = 0.0
    ot_gene_pert_retrieved_prior_coeff: float = 0.0
    ot_gene_pert_de_gate_supervision_coeff: float = 0.0
    ot_gene_pert_retrieval_pretrain_epochs: int = 0
    ot_gene_pert_retrieval_pretrain_lr: float = 1e-3
    ot_gene_pert_retrieval_pretrain_mse_coeff: float = 1.0
    ot_gene_pert_retrieval_pretrain_cosine_coeff: float = 1.0
    ot_gene_pert_retrieval_pretrain_magnitude_coeff: float = 0.1
    ot_gene_pert_retrieval_pretrain_de_reconstruction_coeff: float = 0.0
    ot_gene_pert_retrieval_pretrain_de_delta_pearson_coeff: float = 0.0
    # Stage B: rank-consistency retrieval-pretraining loss (requires
    # model.ot_gene_pert_use_response_program_decomposition=True to have any
    # effect, since it targets Stage A's program-coefficient similarity).
    ot_gene_pert_retrieval_pretrain_rank_consistency_coeff: float = 0.0
    ot_gene_pert_retrieval_pretrain_rank_consistency_num_pairs: int = 64
    # Cheap hyperparameter-sweep aid: scores the raw (unit-scaled) retrieval
    # prior against the validation split right after retrieval pretraining,
    # under a retrieval_pretrain_only_val_* history/metrics prefix. Never
    # touches test. Combine with num_epochs=0 and run_test=False to skip
    # metric-pretrain/final-training/test-eval entirely for a sweep screen.
    # Disabled by default so existing aliases remain reproducible.
    ot_gene_pert_retrieval_pretrain_only_eval: bool = False
    ot_gene_pert_signed_overlap_coeff: float = 0.0
    ot_gene_pert_signed_oracle_distribution_coeff: float = 0.0
    ot_gene_pert_signed_oracle_ratio_coeff: float = 0.0
    # S3: leave-one-bank-item-out pretraining phase for the negative branch's
    # raw pre-Entmax score, via the same pairwise rank-consistency mechanism
    # as Stage B (finnish_model._pretrain_signed_negative_prior). Disabled by
    # default so existing S1/S2 aliases remain reproducible.
    ot_gene_pert_signed_negative_pretrain_epochs: int = 0
    ot_gene_pert_signed_negative_pretrain_lr: float = 1e-3
    ot_gene_pert_signed_negative_pretrain_rank_consistency_coeff: float = 1.0
    ot_gene_pert_signed_negative_pretrain_rank_consistency_num_pairs: int = 64
    # S3: anti-collapse entropy regularizer on the negative branch's
    # post-Entmax weights during final training. 0.0 disables it.
    ot_gene_pert_signed_negative_entropy_coeff: float = 0.0
    # Post-S3 alpha/temperature screen (2026-09-27): read-only diagnostic
    # dump of the negative branch's per-condition support/magnitude/rank-
    # consistency stats, computed right after pretraining with no training
    # side effects. Both default off/empty so existing aliases are unchanged.
    ot_gene_pert_signed_negative_diagnostic_dump_path: Optional[str] = None
    ot_gene_pert_signed_negative_diagnostic_only: bool = False
    ot_gene_pert_final_de_reconstruction_coeff: float = 0.0
    ot_gene_pert_final_de_delta_pearson_coeff: float = 0.0
    ot_gene_pert_metric_pretrain_epochs: int = 0
    ot_gene_pert_metric_pretrain_lr: float = 1e-3
    ot_gene_pert_metric_pretrain_ranking_coeff: float = 0.0
    ot_gene_pert_metric_pretrain_ranking_margin: float = 0.05
    ot_gene_pert_metric_pretrain_ranking_topk: int = 5
    ot_gene_pert_freeze_metric_after_pretrain: bool = False
    ot_gene_pert_od_rsr_pretrain_epochs: int = 0
    ot_gene_pert_od_rsr_pretrain_lr: float = 1e-3
    ot_gene_pert_od_rsr_pretrain_temperature: float = 1.0
    ot_gene_pert_od_rsr_final_loss_coeff: float = 0.0
    ot_gene_pert_od_rsr_oracle_lambda_k: float = 0.01
    ot_gene_pert_od_rsr_oracle_huber_weight: float = 1.0
    ot_gene_pert_od_rsr_oracle_correlation_weight: float = 1.0
    ot_gene_pert_od_rsr_oracle_magnitude_weight: float = 0.1
    ot_gene_pert_od_rsr_oracle_fit_iterations: int = 20


def load_frozen_decoder(
    input_dim: int,
    latent_dim: int,
    weights_path: str,
    device: torch.device,
) -> Optional[torch.nn.Module]:
    if not weights_path:
        return None
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Encoder-decoder weights not found: {weights_path}")

    gene_expression_ae = GeneExpressionAE(input_dim=input_dim, latent_dim=latent_dim).to(device)
    state_dict = torch.load(weights_path, map_location=device)
    gene_expression_ae.load_state_dict(state_dict)
    decoder = gene_expression_ae.decoder
    decoder.eval()
    for parameter in decoder.parameters():
        parameter.requires_grad_(False)
    return decoder


def decode_predictions(prediction: torch.Tensor, decoder: Optional[torch.nn.Module]) -> torch.Tensor:
    return prediction if decoder is None else decoder(prediction)


def deg_mse(pred: torch.Tensor, target: torch.Tensor, de_idxs: torch.Tensor) -> torch.Tensor:
    valid_rows = []
    valid_targets = []
    for row_idx in range(pred.shape[0]):
        curr_idx = valid_de_gene_indices(de_idxs[row_idx].detach().cpu().numpy(), pred.shape[1])
        if len(curr_idx) == 0:
            continue
        idx_tensor = torch.as_tensor(curr_idx, device=pred.device, dtype=torch.long)
        valid_rows.append(pred[row_idx].index_select(0, idx_tensor))
        valid_targets.append(target[row_idx].index_select(0, idx_tensor))

    if not valid_rows:
        return pred.new_tensor(0.0)

    pred_flat = torch.cat(valid_rows, dim=0)
    target_flat = torch.cat(valid_targets, dim=0)
    return F.mse_loss(pred_flat, target_flat)


def gather_de_predictions(
    pred: torch.Tensor,
    de_idxs: torch.Tensor,
) -> list[torch.Tensor]:
    gathered = []
    for row_idx in range(pred.shape[0]):
        curr_idx = valid_de_gene_indices(de_idxs[row_idx].detach().cpu().numpy(), pred.shape[1])
        if len(curr_idx) == 0:
            gathered.append(pred.new_empty((0,), device="cpu"))
            continue
        idx_tensor = torch.as_tensor(curr_idx, device=pred.device, dtype=torch.long)
        gathered.append(pred[row_idx].index_select(0, idx_tensor).detach().cpu())
    return gathered


def stabilize_ot_samples(
    x: torch.Tensor,
    y: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.nan_to_num(x.float(), nan=0.0, posinf=1e4, neginf=-1e4)
    y = torch.nan_to_num(y.float(), nan=0.0, posinf=1e4, neginf=-1e4)
    pooled = torch.cat([x.detach(), y.detach()], dim=0)
    center = pooled.mean(dim=0, keepdim=True)
    scale = pooled.std(dim=0, keepdim=True, unbiased=False).clamp_min(1e-4)
    x = ((x - center) / scale).clamp(-20.0, 20.0).contiguous()
    y = ((y - center) / scale).clamp(-20.0, 20.0).contiguous()
    return x, y


def build_deg_weight_vector(
    de_idxs: torch.Tensor,
    output_dim: int,
    device: torch.device,
    *,
    deg_weight: float = 2.0,
) -> torch.Tensor:
    weight = torch.ones(output_dim, device=device, dtype=torch.float32)
    valid_idx = valid_de_gene_indices(de_idxs.detach().cpu().numpy(), output_dim)
    if len(valid_idx) > 0:
        idx_tensor = torch.as_tensor(valid_idx, device=device, dtype=torch.long)
        weight.index_fill_(0, idx_tensor, float(deg_weight) ** 0.5)
    return weight


def sinkhorn_transport_loss(
    sinkhorn_solver,
    pred_samples: torch.Tensor,
    true_samples: torch.Tensor,
    *,
    de_idxs: Optional[torch.Tensor] = None,
    deg_weight: float = 2.0,
) -> torch.Tensor:
    pred_samples, true_samples = stabilize_ot_samples(pred_samples, true_samples)
    loss = sinkhorn_solver(true_samples, pred_samples)
    if de_idxs is not None:
        deg_factor = build_deg_weight_vector(
            de_idxs=de_idxs,
            output_dim=pred_samples.shape[1],
            device=pred_samples.device,
            deg_weight=deg_weight,
        )
        loss = loss + sinkhorn_solver(true_samples * deg_factor, pred_samples * deg_factor)
    return loss


def compute_distribution_metrics(
    PertPredictions: dict,
    eval_adata,
    idx2pert: dict,
    *,
    use_latent: bool,
    latent_key: str = "X_enc",
    seed: int = 0,
) -> dict[str, float]:
    wass2distance = Wass2AllPredictions(
        PertPredictions=PertPredictions,
        adata=eval_adata,
        idx2pert=idx2pert,
        use_latent=use_latent,
        latent_key=latent_key,
    )
    exact_emd = ExactEarthMoversDistanceAllPredictions(
        PertPredictions=PertPredictions,
        adata=eval_adata,
        idx2pert=idx2pert,
        use_latent=use_latent,
        latent_key=latent_key,
    )
    sinkhorn_eval = SinkhornAllPredictions(
        PertPredictions=PertPredictions,
        adata=eval_adata,
        idx2pert=idx2pert,
        use_latent=use_latent,
        latent_key=latent_key,
    )
    sliced_wasserstein = SlicedWassersteinAllPredictions(
        PertPredictions=PertPredictions,
        adata=eval_adata,
        idx2pert=idx2pert,
        seed=seed,
        use_latent=use_latent,
        latent_key=latent_key,
    )
    mmd = MMDAllPredictions(
        PertPredictions=PertPredictions,
        adata=eval_adata,
        idx2pert=idx2pert,
        seed=seed,
        use_latent=use_latent,
        latent_key=latent_key,
    )
    return {
        "wass2_mean": float(wass2distance["wass2_mean"]),
        "emd_mean": float(exact_emd["emd_mean"]),
        "sinkhorn_mean": float(sinkhorn_eval["sinkhorn_mean"]),
        "sliced_wasserstein_mean": float(sliced_wasserstein["sliced_wasserstein_mean"]),
        "mmd_mean": float(mmd["mmd_mean"]),
    }

class FullConfig(BaseModel):
    model: ModelConfig
    data: DataConfig
    training: TrainingConfig
    seed: int = 0


############################
# Main training entrypoint
############################

def main(
    # === hyperparams ===
    BATCH_SIZE: int = BATCH_SIZE,
    HIDDEN_DIM: int = HIDDEN_DIM,
    NHEAD: int = NHEAD,
    T_ITER: int = T_ITER,
    F_ITER: int = F_ITER,
    Z_SIZE: int = Z_SIZE,
    GAMMA: float = GAMMA,
    PRETRAIN_STEPS=PRETRAIN_STEPS,
    PRETRAIN_EPOCHS=PRETRAIN_EPOCHS,
    NUM_STEPS: int = NUM_STEPS,
    NUM_EPOCHS: int = NUM_EPOCHS,
    USE_EMBEDDINGS: bool = USE_EMBEDDINGS,
    EMBEDDING_DIM: int = EMBEDDING_DIM,
    USE_LATENT: bool = USE_LATENT,
    LATENT_DIM: int = LATENT_DIM,
    USE_GRAPH: bool = USE_GRAPH,
    USE_SINKHORN: bool = USE_SINKHORN,
    USE_PSEUDOBULK_MSE: bool = False,
    USE_SINKHORN_PSUEDOBULK: bool = False,
    USE_GEARS: bool = USE_GEARS,
    USE_GENE_ONTOLOGY: bool = False,
    ABLATE_POTENTIAL_NETWORK: bool = False,
    USE_CHEAPER_POTENTIAL: bool = False,
    CONTRASTIVE_PRETRAINING: bool = False,
    PRETRAIN_BSZ: int = PRETRAINING_BSZ,
    ENFORCE_CYCLE_CONSISTENCY: bool = False,
    USE_AIDO_POTENTIAL: bool = False,
    AIDO_MODEL_PATH: str = AIDO_MODEL_PATH,
    USE_FILM_POTENTIAL:bool=False,
    USE_HYPERNETWORK:bool=False,
    USE_PCNET:bool=False,
    USE_MOE_DECODER: bool = False,
    MOE_NUM_EXPERTS: int = 4,
    MOE_TOP_K: int = 2,
    MOE_PRIOR_WEIGHT: float = 0.75,
    MOE_ROUTER_HIDDEN_DIM: Optional[int] = None,
    MOE_USE_PATHWAY_CLUSTERS: bool = False,
    MOE_PATHWAY_FILE: Optional[str] = None,
    MOE_PATHWAY_NUM_BUCKETS: int = 32,
    MOE_PATHWAY_CLUSTER_SEED: int = 0,
    USE_OT_GENE_PERT_MODEL: bool = False,
    OT_GENE_PERT_ROOT: str = "../ot-gene-pert",
    OT_GENE_PERT_DATASET_NAME: Optional[str] = None,
    OT_GENE_PERT_ABLATION: Optional[str] = None,
    OT_GENE_PERT_MODEL_TYPE: str = "flexible_embs",
    OT_GENE_PERT_USE_GO: bool = False,
    OT_GENE_PERT_USE_STRING: bool = False,
    OT_GENE_PERT_FILTER_SINGLE_GENE_ONLY: bool = False,
    OT_GENE_PERT_USE_HIG2VEC: bool = False,
    OT_GENE_PERT_HIG2VEC_PATH: Optional[str] = None,
    OT_GENE_PERT_USE_PCNET_RW: bool = False,
    OT_GENE_PERT_PCNET_GRAPH_PATH: Optional[str] = None,
    OT_GENE_PERT_PCNET_WALK_STEPS: int = 3,
    OT_GENE_PERT_PCNET_RESTART_PROB: float = 0.15,
    OT_GENE_PERT_ICNN_HIDDEN: Optional[list[int]] = None,
    OT_GENE_PERT_STRONG_CONVEXITY: float = 0.5,
    OT_GENE_PERT_HIDDEN_DIM: int = 128,
    OT_GENE_PERT_LATENT_DIM: int = 96,
    OT_GENE_PERT_NOISE_DIM: int = 16,
    OT_GENE_PERT_LOW_RANK: int = 128,
    OT_GENE_PERT_LORA_RANK: int = 16,
    OT_GENE_PERT_DROPOUT: float = 0.05,
    OT_GENE_PERT_RETRIEVAL_TOPK: int = 8,
    OT_GENE_PERT_RETRIEVAL_TEMPERATURE: float = 0.2,
    OT_GENE_PERT_RETRIEVAL_MODE: str = "topk",
    OT_GENE_PERT_RETRIEVAL_ALPHA: float = 1.5,
    OT_GENE_PERT_LEARN_RETRIEVAL_ALPHA: bool = False,
    OT_GENE_PERT_RETRIEVAL_ALPHA_MIN: float = 1.1,
    OT_GENE_PERT_RETRIEVAL_ALPHA_MAX: float = 2.0,
    OT_GENE_PERT_ENTMAX_BISECTION_ITERATIONS: int = 50,
    OT_GENE_PERT_SIGNED_RETRIEVAL_MODE: str = "none",
    OT_GENE_PERT_SIGNED_NEGATIVE_RATIO_MAX: float = 1.0,
    OT_GENE_PERT_SIGNED_NEGATIVE_RATIO_INIT: float = 0.05,
    OT_GENE_PERT_SIGNED_HEAD_DIM: int = 64,
    OT_GENE_PERT_INIT_CHECKPOINT_PATH: Optional[str] = None,
    OT_GENE_PERT_SIGNED_RESPONSE_DIM: int = 64,
    OT_GENE_PERT_FREEZE_POSITIVE_RETRIEVAL: bool = False,
    OT_GENE_PERT_SIGNED_CORRECTION_ENABLED: bool = True,
    OT_GENE_PERT_SIGNED_NEGATIVE_RETRIEVAL_ALPHA: Optional[float] = None,
    OT_GENE_PERT_SIGNED_NEGATIVE_RETRIEVAL_TEMPERATURE: Optional[float] = None,
    OT_GENE_PERT_RETRIEVAL_CONFIDENCE_GAIN_ENABLED: bool = False,
    OT_GENE_PERT_RETRIEVAL_CONFIDENCE_GAIN_MIN: float = 0.5,
    OT_GENE_PERT_RETRIEVAL_CONFIDENCE_GAIN_MAX: float = 1.5,
    OT_GENE_PERT_USE_RESPONSE_PROGRAM_DECOMPOSITION: bool = False,
    OT_GENE_PERT_TARGET_ALIGNED_BANK: bool = False,
    OT_GENE_PERT_TARGET_SELF_KNOCKDOWN: bool = False,
    OT_GENE_PERT_COMPUTE_DEG_INFERENCE_METRICS: bool = True,
    OT_GENE_PERT_DEG_INFERENCE_TOP_K: int = 20,
    OT_GENE_PERT_GRAPH_MIX_LAYERS: int = 2,
    OT_GENE_PERT_GRAPH_MIX_TOPK: int = 8,
    OT_GENE_PERT_GRAPH_MIX_TEMPERATURE: float = 0.2,
    OT_GENE_PERT_OD_RSR_CANDIDATE_TOPK_PER_SOURCE: int = 16,
    OT_GENE_PERT_OD_RSR_CANDIDATE_POOL_SIZE: int = 64,
    OT_GENE_PERT_OD_RSR_MAX_SELECTED: int = 8,
    OT_GENE_PERT_OD_RSR_KEY_DIM: int = 128,
    OT_GENE_PERT_OD_RSR_RESPONSE_DIM: int = 64,
    USE_HVG:bool=False,
    # === data paths ===
    H5AD_PATH: str = H5AD_PATH,
    AE_WEIGHTS_PATH: str = AE_WEIGHTS_PATH,
    GRN_TSV_PATH: str = GRN_TSV_PATH,
    EMBEDDINGS_JSON_PATH: str = EMBEDDINGS_JSON_PATH,
    GO_ROOT_PATH: str = GO_ROOT_PATH,
    SPLIT_JSON_PATH: Optional[str] = None,
    SUBSET_PERCENT: Optional[float] = None,
    # === splits ===
    TRAIN_SPLIT: float = TRAIN_SPLIT,
    TEST_SPLIT: float = TEST_SPLIT,
    VAL_SPLIT: float = VAL_SPLIT,
    # === optim ===
    LR_TRANSPORT: float = LR_TRANSPORT,
    LR_POTENTIAL: float = LR_POTENTIAL,
    LAMBDA_DIRECTIONALITY: float = LAMBDA_DIRECTIONALITY,
    CRITIC_DRIFT: float = 0.0,
    LAMBDA_VAR_MATCHING: float = 0.8,
    LAMBDA_COV_MATCHING: float = 0.8,
    WARMUP_EPOCHS: int = WARMUP_EPOCHS,
    VALIDATION_STEPS: Optional[int] = None,
    TEST_STEPS: Optional[int] = None,
    RUN_TEST: bool = True,
    OUTPUT_DIR: str = "/scratch/saigum/ot_runs",
    FOUNDATION_EMB_KEY: str = "X_aido_cell",
    FOUNDATION_PRETRAIN_EPOCHS: int = 3,
    FOUNDATION_PRETRAIN_BATCH_SIZE: int = 256,
    FOUNDATION_PRETRAIN_LR: float = 5e-4,
    MOE_AUX_LOSS_WEIGHT: float = 0.01,
    PATHWAY_SUPERVISION_FILE: Optional[str] = None,
    PATHWAY_LOCAL_LOSS_WEIGHT: float = 0.0,
    PATHWAY_DELTA_LOSS_WEIGHT: float = 0.0,
    USE_HYBRID_DISTRIBUTION_LOSS: bool = True,
    HYBRID_SINKHORN_WEIGHT: float = HYBRID_SINKHORN_WEIGHT,
    HYBRID_POINTWISE_WEIGHT: float = HYBRID_POINTWISE_WEIGHT,
    OT_GENE_PERT_N_CRITIC_STEPS: int = 5,
    OT_GENE_PERT_PRETRAIN_EPOCHS: int = 10,
    OT_GENE_PERT_EARLY_STOP_PATIENCE: int = 20,
    OT_GENE_PERT_PRETRAIN_LR: float = 1e-3,
    OT_GENE_PERT_RECON_COEFF: float = 0.01,
    OT_GENE_PERT_USE_SINKHORN_LOSS: bool = True,
    OT_GENE_PERT_ONLY_SINKHORN_VAL: bool = False,
    OT_GENE_PERT_SEPARATE_DEG_LOSS: bool = True,
    OT_GENE_PERT_DE_GENES_COEFF: float = 2.0,
    OT_GENE_PERT_MEAN_MSE_COEFF: float = 0.3,
    OT_GENE_PERT_POINTWISE_COEFF: float = 0.0,
    OT_GENE_PERT_DELTA_COSINE_COEFF: float = 0.0,
    OT_GENE_PERT_DELTA_COSINE_DE_COEFF: float = 0.0,
    OT_GENE_PERT_RETRIEVED_PRIOR_COEFF: float = 0.0,
    OT_GENE_PERT_DE_GATE_SUPERVISION_COEFF: float = 0.0,
    OT_GENE_PERT_RETRIEVAL_PRETRAIN_EPOCHS: int = 0,
    OT_GENE_PERT_RETRIEVAL_PRETRAIN_LR: float = 1e-3,
    OT_GENE_PERT_RETRIEVAL_PRETRAIN_MSE_COEFF: float = 1.0,
    OT_GENE_PERT_RETRIEVAL_PRETRAIN_COSINE_COEFF: float = 1.0,
    OT_GENE_PERT_RETRIEVAL_PRETRAIN_MAGNITUDE_COEFF: float = 0.1,
    OT_GENE_PERT_RETRIEVAL_PRETRAIN_DE_RECONSTRUCTION_COEFF: float = 0.0,
    OT_GENE_PERT_RETRIEVAL_PRETRAIN_DE_DELTA_PEARSON_COEFF: float = 0.0,
    OT_GENE_PERT_RETRIEVAL_PRETRAIN_RANK_CONSISTENCY_COEFF: float = 0.0,
    OT_GENE_PERT_RETRIEVAL_PRETRAIN_RANK_CONSISTENCY_NUM_PAIRS: int = 64,
    OT_GENE_PERT_RETRIEVAL_PRETRAIN_ONLY_EVAL: bool = False,
    OT_GENE_PERT_SIGNED_OVERLAP_COEFF: float = 0.0,
    OT_GENE_PERT_SIGNED_ORACLE_DISTRIBUTION_COEFF: float = 0.0,
    OT_GENE_PERT_SIGNED_ORACLE_RATIO_COEFF: float = 0.0,
    OT_GENE_PERT_SIGNED_NEGATIVE_PRETRAIN_EPOCHS: int = 0,
    OT_GENE_PERT_SIGNED_NEGATIVE_PRETRAIN_LR: float = 1e-3,
    OT_GENE_PERT_SIGNED_NEGATIVE_PRETRAIN_RANK_CONSISTENCY_COEFF: float = 1.0,
    OT_GENE_PERT_SIGNED_NEGATIVE_PRETRAIN_RANK_CONSISTENCY_NUM_PAIRS: int = 64,
    OT_GENE_PERT_SIGNED_NEGATIVE_ENTROPY_COEFF: float = 0.0,
    OT_GENE_PERT_SIGNED_NEGATIVE_DIAGNOSTIC_DUMP_PATH: Optional[str] = None,
    OT_GENE_PERT_SIGNED_NEGATIVE_DIAGNOSTIC_ONLY: bool = False,
    OT_GENE_PERT_FINAL_DE_RECONSTRUCTION_COEFF: float = 0.0,
    OT_GENE_PERT_FINAL_DE_DELTA_PEARSON_COEFF: float = 0.0,
    OT_GENE_PERT_METRIC_PRETRAIN_EPOCHS: int = 0,
    OT_GENE_PERT_METRIC_PRETRAIN_LR: float = 1e-3,
    OT_GENE_PERT_METRIC_PRETRAIN_RANKING_COEFF: float = 0.0,
    OT_GENE_PERT_METRIC_PRETRAIN_RANKING_MARGIN: float = 0.05,
    OT_GENE_PERT_METRIC_PRETRAIN_RANKING_TOPK: int = 5,
    OT_GENE_PERT_FREEZE_METRIC_AFTER_PRETRAIN: bool = False,
    OT_GENE_PERT_OD_RSR_PRETRAIN_EPOCHS: int = 0,
    OT_GENE_PERT_OD_RSR_PRETRAIN_LR: float = 1e-3,
    OT_GENE_PERT_OD_RSR_PRETRAIN_TEMPERATURE: float = 1.0,
    OT_GENE_PERT_OD_RSR_FINAL_LOSS_COEFF: float = 0.0,
    OT_GENE_PERT_OD_RSR_ORACLE_LAMBDA_K: float = 0.01,
    OT_GENE_PERT_OD_RSR_ORACLE_HUBER_WEIGHT: float = 1.0,
    OT_GENE_PERT_OD_RSR_ORACLE_CORRELATION_WEIGHT: float = 1.0,
    OT_GENE_PERT_OD_RSR_ORACLE_MAGNITUDE_WEIGHT: float = 0.1,
    OT_GENE_PERT_OD_RSR_ORACLE_FIT_ITERATIONS: int = 20,
    CONDITIONAL_POTENTIAL:bool=True,
    # === misc ===
    SEED: int = 0,
    WEIGHT_DECAY: float = 0.0,
    pert_embeddings_file: Optional[str] = None,
    freeze_pert_gradients: Optional[bool] = False,
    WANDB_RUN_NAME: Optional[str] = None,
    config_dict:Optional[dict]=None,
):
    """Train + validate + test your Weak OT transport model (single GPU)."""

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wandb_run = init_wandb_safely(
        project="weak-ot-genomics",
        name=WANDB_RUN_NAME,
        config= config_dict if config_dict is not None else {
            "batch_size": BATCH_SIZE,
            "learning_rate_T": LR_TRANSPORT,
            "learning_rate_f": LR_POTENTIAL,
            "epochs": NUM_EPOCHS,
            "gamma": GAMMA,
            "use_latent": USE_LATENT,
            "use_graph": USE_GRAPH,
            "use_sinkhorn": USE_SINKHORN,
            "has_potential_network": ABLATE_POTENTIAL_NETWORK,
            "h5ad_path":H5AD_PATH,
        }
    )

    # --------------------
    # Reproducibility
    # --------------------
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    print(f"Device: {DEVICE}")

    # --------------------
    # Load data
    # --------------------
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    adata = sc.read_h5ad(H5AD_PATH)
    adata = perform_qc_log_data(adata)

    ## potentially keep only highly variable genes plus 
    if USE_HVG:
        adata= adata[:,adata.var["highly_variable"]]

    if SPLIT_JSON_PATH:
        with open(SPLIT_JSON_PATH, "r") as f:
            split_payload = json.load(f)
        train_conds = split_payload["train_conds"]
        test_conds = split_payload["test_conds"]
        val_conds = split_payload["val_conds"]
    else:
        conds = list(adata.obs["condition"].unique())

        train_conds, test_conds = train_test_split(conds, test_size=TEST_SPLIT, random_state=SEED)
        train_conds, val_conds = train_test_split(train_conds, test_size=VAL_SPLIT, random_state=SEED)

        train_conds = list(set(train_conds) | {"ctrl"})
        test_conds = list(set(test_conds) | {"ctrl"})
        val_conds = list(set(val_conds) | {"ctrl"})

    with open(os.path.join(OUTPUT_DIR, "split.json"), "w") as f:
        json.dump({"train_conds": train_conds, "test_conds": test_conds, "val_conds": val_conds}, f, indent=4)

    train_adata = adata[adata.obs["condition"].isin(train_conds)]
    test_adata = adata[adata.obs["condition"].isin(test_conds)]
    val_adata = adata[adata.obs["condition"].isin(val_conds)]

    if USE_OT_GENE_PERT_MODEL and OT_GENE_PERT_FILTER_SINGLE_GENE_ONLY:
        keep_mask = adata.obs["condition"].astype(str).map(condition_is_single_gene) | (adata.obs["condition"].astype(str) == "ctrl")
        adata = adata[keep_mask].copy()
        train_adata = train_adata[train_adata.obs["condition"].astype(str).map(condition_is_single_gene) | (train_adata.obs["condition"].astype(str) == "ctrl")].copy()
        test_adata = test_adata[test_adata.obs["condition"].astype(str).map(condition_is_single_gene) | (test_adata.obs["condition"].astype(str) == "ctrl")].copy()
        val_adata = val_adata[val_adata.obs["condition"].astype(str).map(condition_is_single_gene) | (val_adata.obs["condition"].astype(str) == "ctrl")].copy()

    print(f"USE_EMBEDDINGS = {USE_EMBEDDINGS}")
    if USE_EMBEDDINGS:
        train_dataset = PerturbationDatasetExperiment(adata_object=train_adata, subset_percent=SUBSET_PERCENT, use_latents=USE_LATENT)
        test_dataset = PerturbationDatasetExperiment(adata_object=test_adata, subset_percent=SUBSET_PERCENT, use_latents=USE_LATENT)
        val_dataset = PerturbationDatasetExperiment(adata_object=val_adata, subset_percent=SUBSET_PERCENT, use_latents=USE_LATENT)
        with open(EMBEDDINGS_JSON_PATH, "r") as f:
            eid2embedding = json.load(f)
        eid2name = adata.var
        gene2embedding = {}
        for eid, embedding in eid2embedding.items():
            if eid in eid2name.index:
                gene_name = eid2name.loc[eid].values[0]
                gene2embedding[gene_name] = np.array(embedding)
        train_dataset.update_gene2embedding(gene2embedding)
        val_dataset.update_gene2embedding(gene2embedding)
        test_dataset.update_gene2embedding(gene2embedding)
    else:
        train_dataset = PerturbationDataset(adata_object=train_adata, subset_percent=SUBSET_PERCENT, use_latents=USE_LATENT)
        test_dataset = PerturbationDataset(adata_object=test_adata, subset_percent=SUBSET_PERCENT, use_latents=USE_LATENT)
        val_dataset = PerturbationDataset(adata_object=val_adata, subset_percent=SUBSET_PERCENT, use_latents=USE_LATENT)

    if USE_OT_GENE_PERT_MODEL:
        if USE_LATENT:
            raise ValueError("use_ot_gene_pert_model=True requires use_latent=False because ModelFlexibleEmbs operates in gene-expression space.")

        ot_dataset_name = OT_GENE_PERT_DATASET_NAME or Path(H5AD_PATH).stem
        ot_artifacts = prepare_ot_gene_pert_data(
            adata=adata,
            train_adata=train_adata,
            val_adata=val_adata,
            test_adata=test_adata,
            batch_size=BATCH_SIZE,
            dataset_name=ot_dataset_name,
            ot_gene_pert_root=OT_GENE_PERT_ROOT,
            use_go=OT_GENE_PERT_USE_GO,
            use_string=OT_GENE_PERT_USE_STRING,
            use_hig2vec=OT_GENE_PERT_USE_HIG2VEC,
            hig2vec_path=OT_GENE_PERT_HIG2VEC_PATH,
            use_pcnet_rw=OT_GENE_PERT_USE_PCNET_RW,
            pcnet_graph_path=OT_GENE_PERT_PCNET_GRAPH_PATH,
            pcnet_walk_steps=OT_GENE_PERT_PCNET_WALK_STEPS,
            pcnet_restart_prob=OT_GENE_PERT_PCNET_RESTART_PROB,
            use_response_program_decomposition=OT_GENE_PERT_USE_RESPONSE_PROGRAM_DECOMPOSITION,
            target_aligned_bank=OT_GENE_PERT_TARGET_ALIGNED_BANK,
        )
        ot_model = build_ot_gene_pert_model(
            ot_artifacts,
            target_self_knockdown=OT_GENE_PERT_TARGET_SELF_KNOCKDOWN,
            n_genes=train_dataset.adata.shape[1],
            ablation_model=OT_GENE_PERT_ABLATION,
            model_type=OT_GENE_PERT_MODEL_TYPE,
            hidden_dim=OT_GENE_PERT_HIDDEN_DIM,
            latent_dim=OT_GENE_PERT_LATENT_DIM,
            noise_dim=OT_GENE_PERT_NOISE_DIM,
            low_rank=OT_GENE_PERT_LOW_RANK,
            lora_rank=OT_GENE_PERT_LORA_RANK,
            dropout=OT_GENE_PERT_DROPOUT,
            retrieval_topk=OT_GENE_PERT_RETRIEVAL_TOPK,
            retrieval_temperature=OT_GENE_PERT_RETRIEVAL_TEMPERATURE,
            retrieval_mode=OT_GENE_PERT_RETRIEVAL_MODE,
            retrieval_alpha=OT_GENE_PERT_RETRIEVAL_ALPHA,
            learn_retrieval_alpha=OT_GENE_PERT_LEARN_RETRIEVAL_ALPHA,
            retrieval_alpha_min=OT_GENE_PERT_RETRIEVAL_ALPHA_MIN,
            retrieval_alpha_max=OT_GENE_PERT_RETRIEVAL_ALPHA_MAX,
            entmax_bisection_iterations=OT_GENE_PERT_ENTMAX_BISECTION_ITERATIONS,
            signed_retrieval_mode=OT_GENE_PERT_SIGNED_RETRIEVAL_MODE,
            signed_negative_ratio_max=OT_GENE_PERT_SIGNED_NEGATIVE_RATIO_MAX,
            signed_negative_ratio_init=OT_GENE_PERT_SIGNED_NEGATIVE_RATIO_INIT,
            signed_head_dim=OT_GENE_PERT_SIGNED_HEAD_DIM,
            signed_response_dim=OT_GENE_PERT_SIGNED_RESPONSE_DIM,
            signed_correction_enabled=OT_GENE_PERT_SIGNED_CORRECTION_ENABLED,
            signed_negative_retrieval_alpha=OT_GENE_PERT_SIGNED_NEGATIVE_RETRIEVAL_ALPHA,
            signed_negative_retrieval_temperature=OT_GENE_PERT_SIGNED_NEGATIVE_RETRIEVAL_TEMPERATURE,
            retrieval_confidence_gain_enabled=OT_GENE_PERT_RETRIEVAL_CONFIDENCE_GAIN_ENABLED,
            retrieval_confidence_gain_min=OT_GENE_PERT_RETRIEVAL_CONFIDENCE_GAIN_MIN,
            retrieval_confidence_gain_max=OT_GENE_PERT_RETRIEVAL_CONFIDENCE_GAIN_MAX,
            graph_mix_layers=OT_GENE_PERT_GRAPH_MIX_LAYERS,
            graph_mix_topk=OT_GENE_PERT_GRAPH_MIX_TOPK,
            graph_mix_temperature=OT_GENE_PERT_GRAPH_MIX_TEMPERATURE,
            od_rsr_candidate_topk_per_source=OT_GENE_PERT_OD_RSR_CANDIDATE_TOPK_PER_SOURCE,
            od_rsr_candidate_pool_size=OT_GENE_PERT_OD_RSR_CANDIDATE_POOL_SIZE,
            od_rsr_max_selected=OT_GENE_PERT_OD_RSR_MAX_SELECTED,
            od_rsr_key_dim=OT_GENE_PERT_OD_RSR_KEY_DIM,
            od_rsr_response_dim=OT_GENE_PERT_OD_RSR_RESPONSE_DIM,
        )
        ot_model, ot_history = train_ot_gene_pert_model(
            ot_artifacts,
            ot_model,
            train_loader=ot_artifacts.train_loader,
            val_loader=ot_artifacts.val_loader,
            gene_embs=ot_artifacts.gene_embs_list,
            device=DEVICE,
            max_epochs=NUM_EPOCHS,
            early_stop_patience=OT_GENE_PERT_EARLY_STOP_PATIENCE,
            lr=LR_TRANSPORT,
            weight_decay=WEIGHT_DECAY,
            de_genes_coeff=OT_GENE_PERT_DE_GENES_COEFF,
            mean_mse_coeff=OT_GENE_PERT_MEAN_MSE_COEFF,
            pretrain_epochs=OT_GENE_PERT_PRETRAIN_EPOCHS,
            pretrain_lr=OT_GENE_PERT_PRETRAIN_LR,
            recon_coeff=OT_GENE_PERT_RECON_COEFF,
            use_sinkhorn_loss=OT_GENE_PERT_USE_SINKHORN_LOSS,
            only_sinkhorn_val=OT_GENE_PERT_ONLY_SINKHORN_VAL,
            separate_deg_loss=OT_GENE_PERT_SEPARATE_DEG_LOSS,
            pointwise_coeff=OT_GENE_PERT_POINTWISE_COEFF,
            delta_cosine_coeff=OT_GENE_PERT_DELTA_COSINE_COEFF,
            delta_cosine_de_coeff=OT_GENE_PERT_DELTA_COSINE_DE_COEFF,
            retrieved_prior_coeff=OT_GENE_PERT_RETRIEVED_PRIOR_COEFF,
            de_gate_supervision_coeff=OT_GENE_PERT_DE_GATE_SUPERVISION_COEFF,
            retrieval_pretrain_epochs=OT_GENE_PERT_RETRIEVAL_PRETRAIN_EPOCHS,
            retrieval_pretrain_lr=OT_GENE_PERT_RETRIEVAL_PRETRAIN_LR,
            retrieval_pretrain_mse_coeff=OT_GENE_PERT_RETRIEVAL_PRETRAIN_MSE_COEFF,
            retrieval_pretrain_cosine_coeff=OT_GENE_PERT_RETRIEVAL_PRETRAIN_COSINE_COEFF,
            retrieval_pretrain_magnitude_coeff=OT_GENE_PERT_RETRIEVAL_PRETRAIN_MAGNITUDE_COEFF,
            retrieval_pretrain_de_reconstruction_coeff=OT_GENE_PERT_RETRIEVAL_PRETRAIN_DE_RECONSTRUCTION_COEFF,
            retrieval_pretrain_de_delta_pearson_coeff=OT_GENE_PERT_RETRIEVAL_PRETRAIN_DE_DELTA_PEARSON_COEFF,
            retrieval_pretrain_rank_consistency_coeff=OT_GENE_PERT_RETRIEVAL_PRETRAIN_RANK_CONSISTENCY_COEFF,
            retrieval_pretrain_rank_consistency_num_pairs=OT_GENE_PERT_RETRIEVAL_PRETRAIN_RANK_CONSISTENCY_NUM_PAIRS,
            retrieval_pretrain_only_eval=OT_GENE_PERT_RETRIEVAL_PRETRAIN_ONLY_EVAL,
            signed_overlap_coeff=OT_GENE_PERT_SIGNED_OVERLAP_COEFF,
            final_de_reconstruction_coeff=OT_GENE_PERT_FINAL_DE_RECONSTRUCTION_COEFF,
            final_de_delta_pearson_coeff=OT_GENE_PERT_FINAL_DE_DELTA_PEARSON_COEFF,
            metric_pretrain_epochs=OT_GENE_PERT_METRIC_PRETRAIN_EPOCHS,
            metric_pretrain_lr=OT_GENE_PERT_METRIC_PRETRAIN_LR,
            metric_pretrain_ranking_coeff=OT_GENE_PERT_METRIC_PRETRAIN_RANKING_COEFF,
            metric_pretrain_ranking_margin=OT_GENE_PERT_METRIC_PRETRAIN_RANKING_MARGIN,
            metric_pretrain_ranking_topk=OT_GENE_PERT_METRIC_PRETRAIN_RANKING_TOPK,
            freeze_metric_after_pretrain=OT_GENE_PERT_FREEZE_METRIC_AFTER_PRETRAIN,
            od_rsr_pretrain_epochs=OT_GENE_PERT_OD_RSR_PRETRAIN_EPOCHS,
            od_rsr_pretrain_lr=OT_GENE_PERT_OD_RSR_PRETRAIN_LR,
            od_rsr_pretrain_temperature=OT_GENE_PERT_OD_RSR_PRETRAIN_TEMPERATURE,
            od_rsr_final_loss_coeff=OT_GENE_PERT_OD_RSR_FINAL_LOSS_COEFF,
            od_rsr_oracle_cache_path=os.path.join(OUTPUT_DIR, "od_rsr_oracle.pt"),
            od_rsr_candidate_topk_per_source=OT_GENE_PERT_OD_RSR_CANDIDATE_TOPK_PER_SOURCE,
            od_rsr_candidate_pool_size=OT_GENE_PERT_OD_RSR_CANDIDATE_POOL_SIZE,
            od_rsr_max_selected=OT_GENE_PERT_OD_RSR_MAX_SELECTED,
            od_rsr_key_dim=OT_GENE_PERT_OD_RSR_KEY_DIM,
            od_rsr_response_dim=OT_GENE_PERT_OD_RSR_RESPONSE_DIM,
            od_rsr_oracle_lambda_k=OT_GENE_PERT_OD_RSR_ORACLE_LAMBDA_K,
            od_rsr_oracle_huber_weight=OT_GENE_PERT_OD_RSR_ORACLE_HUBER_WEIGHT,
            od_rsr_oracle_correlation_weight=OT_GENE_PERT_OD_RSR_ORACLE_CORRELATION_WEIGHT,
            od_rsr_oracle_magnitude_weight=OT_GENE_PERT_OD_RSR_ORACLE_MAGNITUDE_WEIGHT,
            od_rsr_oracle_fit_iterations=OT_GENE_PERT_OD_RSR_ORACLE_FIT_ITERATIONS,
            init_checkpoint_path=OT_GENE_PERT_INIT_CHECKPOINT_PATH,
            signed_oracle_distribution_coeff=OT_GENE_PERT_SIGNED_ORACLE_DISTRIBUTION_COEFF,
            signed_oracle_ratio_coeff=OT_GENE_PERT_SIGNED_ORACLE_RATIO_COEFF,
            freeze_positive_retrieval=OT_GENE_PERT_FREEZE_POSITIVE_RETRIEVAL,
            signed_oracle_cache_path=os.path.join(OUTPUT_DIR, "signed_retrieval_oracle.pt"),
            signed_negative_pretrain_epochs=OT_GENE_PERT_SIGNED_NEGATIVE_PRETRAIN_EPOCHS,
            signed_negative_pretrain_lr=OT_GENE_PERT_SIGNED_NEGATIVE_PRETRAIN_LR,
            signed_negative_pretrain_rank_consistency_coeff=OT_GENE_PERT_SIGNED_NEGATIVE_PRETRAIN_RANK_CONSISTENCY_COEFF,
            signed_negative_pretrain_rank_consistency_num_pairs=OT_GENE_PERT_SIGNED_NEGATIVE_PRETRAIN_RANK_CONSISTENCY_NUM_PAIRS,
            signed_negative_entropy_coeff=OT_GENE_PERT_SIGNED_NEGATIVE_ENTROPY_COEFF,
            signed_negative_diagnostic_dump_path=OT_GENE_PERT_SIGNED_NEGATIVE_DIAGNOSTIC_DUMP_PATH,
            signed_negative_diagnostic_only=OT_GENE_PERT_SIGNED_NEGATIVE_DIAGNOSTIC_ONLY,
        )

        torch.save(ot_model.state_dict(), os.path.join(OUTPUT_DIR, "ot_gene_pert_model.pth"))

        if not RUN_TEST:
            final_metrics = {
                "ot_gene_pert/train_loss_final": float(ot_history["train_loss"][-1]) if ot_history["train_loss"] else float("nan"),
                "ot_gene_pert/val_loss_final": float(ot_history["val_loss"][-1]) if ot_history["val_loss"] else float("nan"),
            }
            for history_key, values in ot_history.items():
                if (
                    history_key.startswith("metric_pretrain_")
                    or history_key.startswith("retrieval_pretrain_")
                    or history_key.startswith("od_rsr_")
                    or history_key.startswith("signed_")
                    or history_key.startswith("train_")
                    or history_key.startswith("val_")
                    or history_key.startswith("de_mask_")
                ) and values:
                    final_metrics[f"ot_gene_pert/{history_key}_final"] = float(values[-1])
            for prefix, payload in (
                ("de_mask", getattr(ot_artifacts, "de_mask_metadata", None)),
                ("bank", getattr(ot_artifacts, "bank_gene_stats", None)),
            ):
                for key, value in (payload or {}).items():
                    if isinstance(value, (int, float, bool)):
                        final_metrics[f"ot_gene_pert/{prefix}_{key}"] = value
            wandb_run.log(final_metrics)
            with open(os.path.join(OUTPUT_DIR, "ot_gene_pert_metrics.json"), "w") as fp:
                json.dump(final_metrics, fp, indent=2)
            if not _wandb_disabled():
                wandb_run.finish()
            print("Done.")
            return final_metrics

        idx2gene = {idx: gene for gene, idx in train_dataset.gene2num.items()}
        collect_retrieval_diagnostics = (
            getattr(ot_model, "retrieval_mode", None) == "entmax"
        )
        prediction_output = collect_ot_gene_pert_predictions(
            ot_model,
            test_loader=ot_artifacts.test_loader,
            gene_embs=ot_artifacts.gene_embs_list,
            device=DEVICE,
            gene2num=train_dataset.gene2num,
            bank_gene_pert_idx=ot_artifacts.bank_gene_pert_idx,
            bank_gene_pert_mask=getattr(ot_artifacts, "bank_gene_pert_mask", None),
            bank_deltas=ot_artifacts.bank_deltas,
            bank_condition_names=ot_artifacts.bank_condition_names,
            bank_primary_pert_names=ot_artifacts.bank_primary_pert_names,
            apply_inference_bank_exclusion=collect_retrieval_diagnostics,
            return_retrieval_diagnostics=collect_retrieval_diagnostics,
        )
        retrieval_diagnostics = []
        if collect_retrieval_diagnostics:
            PertPredictions, retrieval_diagnostics = prediction_output
            with open(os.path.join(OUTPUT_DIR, "retrieval_diagnostics.json"), "w") as fp:
                json.dump(
                    {
                        "model_type": OT_GENE_PERT_MODEL_TYPE,
                        "bank_condition_names": ot_artifacts.bank_condition_names or [],
                        "de_mask_metadata": getattr(ot_artifacts, "de_mask_metadata", None),
                        "bank_gene_stats": getattr(ot_artifacts, "bank_gene_stats", None),
                        "queries": retrieval_diagnostics,
                    },
                    fp,
                    indent=2,
                )
        else:
            PertPredictions = prediction_output
        distribution_metrics = compute_distribution_metrics(
            PertPredictions=PertPredictions,
            eval_adata=test_dataset.adata,
            idx2pert=idx2gene,
            use_latent=False,
            seed=SEED,
        )
        pdict = CollectPValues(PertPredictions, test_dataset)
        average_pvalue = float(np.mean([np.mean(v) for v in pdict.values()])) if pdict else float("nan")
        ma_pseudo_bulked_mse = MeanAggregatedPseduoBulkMSE(
            PertPredictions=PertPredictions,
            adata=test_dataset.adata,
            Pert2De=test_dataset.pert2de,
            idx2pert=idx2gene,
        )
        pseduo_bulked_flip_percentage = PseudoBulkSignFlipPercentage(
            PertPredictions=PertPredictions,
            adata=test_dataset.adata,
            Pert2De=test_dataset.pert2de,
            idx2pert=idx2gene,
        )
        pseduo_bulked_pearson_correlation_coefficient = PseudoBulkPearson(
            PertPredictions=PertPredictions,
            adata=test_dataset.adata,
            idx2pert=idx2gene,
            Pert2De=test_dataset.pert2de,
        )
        psuedo_bulked_detlapearson_correlation_coefficient = PseudoBulkDeltaPearson(
            PertPredictions=PertPredictions,
            adata=test_dataset.adata,
            idx2pert=idx2gene,
            Pert2De=test_dataset.pert2de,
        )

        final_metrics = {
            "test/mse": float(ma_pseudo_bulked_mse["pertwide_mse"]),
            "test/de_mse": float(ma_pseudo_bulked_mse["pertwide_demse"]),
            "test/avg_pvalue": average_pvalue,
            "test/pseudo_bulked_pcc": float(pseduo_bulked_pearson_correlation_coefficient["pcc_mean_gears"]),
            "test/pseudo_bulked_pcc_de": float(pseduo_bulked_pearson_correlation_coefficient["pcc_mean_gears_de"]),
            "test/pseudo_bulked_delta_pcc": float(psuedo_bulked_detlapearson_correlation_coefficient["pcc_delta_mean"]),
            "test/pseudo_bulked_delta_pcc_de": float(psuedo_bulked_detlapearson_correlation_coefficient["pcc_delta_mean_de"]),
            "test/signflip_percentage": float(pseduo_bulked_flip_percentage["pertwide_flip_all"]),
            "test/singflip_percentage_de": float(pseduo_bulked_flip_percentage["pertwide_flip_de"]),
            "test/wass2_dist": float(distribution_metrics["wass2_mean"]),
            "test/emd_dist": float(distribution_metrics["emd_mean"]),
            "test/sinkhorn_dist": float(distribution_metrics["sinkhorn_mean"]),
            "test/sliced_wasserstein_dist": float(distribution_metrics["sliced_wasserstein_mean"]),
            "test/mmd": float(distribution_metrics["mmd_mean"]),
            "ot_gene_pert/train_loss_final": float(ot_history["train_loss"][-1]) if ot_history["train_loss"] else float("nan"),
            "ot_gene_pert/val_loss_final": float(ot_history["val_loss"][-1]) if ot_history["val_loss"] else float("nan"),
        }
        for history_key, values in ot_history.items():
            if values and (
                history_key.startswith("metric_pretrain_")
                or history_key.startswith("retrieval_pretrain_")
                or history_key.startswith("train_")
                or history_key.startswith("val_")
            ):
                final_metrics[f"ot_gene_pert/{history_key}_final"] = float(values[-1])
        for key, value in (getattr(ot_artifacts, "de_mask_metadata", None) or {}).items():
            if isinstance(value, (int, float, bool)):
                final_metrics[f"ot_gene_pert/de_mask_{key}"] = value
        for key, value in (getattr(ot_artifacts, "bank_gene_stats", None) or {}).items():
            if isinstance(value, (int, float, bool)):
                final_metrics[f"ot_gene_pert/bank_{key}"] = value
        response_program_metadata = getattr(ot_artifacts, "bank_program_metadata", None)
        if response_program_metadata:
            for key, value in response_program_metadata.items():
                if isinstance(value, (int, float, bool)):
                    final_metrics[f"ot_gene_pert/response_program_{key}"] = value
            with open(os.path.join(OUTPUT_DIR, "response_program_metadata.json"), "w") as fp:
                json.dump(response_program_metadata, fp, indent=2)
        if retrieval_diagnostics:
            for key in (
                "support_size",
                "max_weight",
                "weight_entropy",
                "effective_neighbor_count",
                "response_disagreement",
                "positive_support_size",
                "negative_support_size",
                "positive_max_weight",
                "negative_max_weight",
                "negative_ratio",
                "positive_norm",
                "negative_norm",
                "branch_overlap",
                "branch_response_cosine",
            ):
                final_metrics[f"retrieval/{key}_mean"] = float(
                    np.mean([float(row.get(key, 0.0)) for row in retrieval_diagnostics])
                )
            final_metrics["retrieval/negative_branch_empty_rate"] = float(
                np.mean([bool(row.get("negative_branch_empty", True)) for row in retrieval_diagnostics])
            )
            alpha_values = [
                float(row["retrieval_alpha"])
                for row in retrieval_diagnostics
                if row.get("retrieval_alpha") is not None
            ]
            if alpha_values:
                final_metrics["retrieval/alpha_final"] = float(np.mean(alpha_values))

        if OT_GENE_PERT_COMPUTE_DEG_INFERENCE_METRICS:
            deg_inference_metrics = compute_deg_inference_metrics(
                predictions=PertPredictions,
                adata=test_dataset.adata,
                idx2pert=idx2gene,
                top_k=OT_GENE_PERT_DEG_INFERENCE_TOP_K,
            )
            final_metrics.update(deg_inference_metrics)

        # Read-only audit: flag held-out test conditions that are only a
        # reordered duplicate of a training condition (e.g. "GENEA+GENEB" vs
        # "GENEB+GENEA", or "GENE+ctrl" vs "ctrl+GENE"). These are not
        # modified or removed from evaluation; they are surfaced so a
        # "canonical-clean" unseen subset can be reported separately.
        canonical_overlap = compute_canonical_train_overlap(
            train_condition_names=list(ot_artifacts.bank_condition_names or []),
            evaluated_condition_names=[
                condition for condition in test_dataset.adata.obs["condition"].astype(str).unique()
                if condition != "ctrl"
            ],
        )
        final_metrics["test/canonical_train_overlap_count"] = float(canonical_overlap["num_canonical_overlap"])
        final_metrics["test/canonical_train_overlap_fraction"] = float(canonical_overlap["canonical_overlap_fraction"])
        with open(os.path.join(OUTPUT_DIR, "canonical_condition_overlap.json"), "w") as fp:
            json.dump(canonical_overlap, fp, indent=2)

        wandb_run.log(final_metrics)

        with open(os.path.join(OUTPUT_DIR, "ot_gene_pert_metrics.json"), "w") as fp:
            json.dump(final_metrics, fp, indent=2)

        if not _wandb_disabled():
            wandb_run.finish()
        print("Done.")
        return final_metrics

    pathway_supervision = None
    if (PATHWAY_LOCAL_LOSS_WEIGHT > 0.0 or PATHWAY_DELTA_LOSS_WEIGHT > 0.0):
        if USE_LATENT:
            print("Pathway supervision requested with use_latent=True. Disabling pathway losses because supervision requires gene-space outputs.")
            PATHWAY_LOCAL_LOSS_WEIGHT = 0.0
            PATHWAY_DELTA_LOSS_WEIGHT = 0.0
        else:
            if not PATHWAY_SUPERVISION_FILE:
                raise ValueError(
                    "pathway supervision loss requested, but training.pathway_supervision_file is not set"
                )
            pathway_supervision = build_pathway_supervision_data(
                gene_names=[str(gene) for gene in train_dataset.gene_list.tolist()],
                pathway_file=PATHWAY_SUPERVISION_FILE,
                conditions=list(adata.obs['condition'].astype(str).unique()),
            )
            with open(os.path.join(OUTPUT_DIR, 'pathway_supervision_stats.json'), 'w') as f:
                json.dump(pathway_supervision['stats'], f, indent=2)
            print(
                "Pathway supervision stats: "
                f"covered perturbed genes={pathway_supervision['stats']['num_covered_perturbed_genes']}/"
                f"{pathway_supervision['stats']['num_unique_perturbed_genes']} "
                f"({pathway_supervision['stats']['pert_coverage_pct']:.2f}%), "
                f"supervised genes={pathway_supervision['stats']['num_supervised_genes']}/"
                f"{pathway_supervision['stats']['num_dataset_genes']}"
            )

    pathway_gene_expert_assignments = None
    if USE_MOE_DECODER and MOE_USE_PATHWAY_CLUSTERS:
        if not MOE_PATHWAY_FILE:
            raise ValueError("moe_use_pathway_clusters=True requires model.moe_pathway_file")
        pathway_gene_expert_assignments, pathway_gene_stats = build_pathway_cluster_assignments(
            gene_names=[str(g) for g in train_dataset.gene_list.tolist()],
            pathway_file=MOE_PATHWAY_FILE,
            num_buckets=MOE_PATHWAY_NUM_BUCKETS,
            seed=MOE_PATHWAY_CLUSTER_SEED,
        )
        MOE_NUM_EXPERTS = int(pathway_gene_stats['num_buckets_used'])
        pert_bucket_stats = summarize_perturbation_bucket_coverage(
            conditions=list(adata.obs['condition'].astype(str).unique()),
            gene2num=train_dataset.gene2num,
            expert_assignments=pathway_gene_expert_assignments,
        )
        routing_stats = {
            'gene_bucket_stats': pathway_gene_stats,
            'perturbation_bucket_stats': pert_bucket_stats,
        }
        with open(os.path.join(OUTPUT_DIR, 'pathway_moe_routing_stats.json'), 'w') as f:
            json.dump(routing_stats, f, indent=2)
        print(
            "Pathway-cluster MoE stats: "
            f"covered perturbed genes={pert_bucket_stats['num_covered_perturbed_genes']}/"
            f"{pert_bucket_stats['num_unique_perturbed_genes']} "
            f"({pert_bucket_stats['coverage_pct']:.2f}%), "
            f"gene buckets={pathway_gene_stats['num_buckets_used']}, "
            f"largest bucket={pathway_gene_stats['largest_bucket']}"
        )

    global_control_mean = torch.tensor(
        np.asarray(adata[adata.obs["condition"] == "ctrl"].X.mean(axis=0)).reshape(-1),
        dtype=torch.float32,
        device=DEVICE,
    )
    projection_generator = torch.Generator(device=DEVICE)
    projection_generator.manual_seed(SEED)

    def pseudo_bulk_direction_loss(pred_batch, true_batch, ctrl_batch):
        if pred_batch.ndim == 3:
            mu_pred = pred_batch.mean(dim=(0, 1))
        else:
            mu_pred = pred_batch.mean(dim=0)
        mu_true = true_batch.mean(dim=0)
        mu_pred = mu_pred.reshape(-1)
        mu_true = mu_true.reshape(-1)
        delta_pred = mu_pred - global_control_mean
        delta_true = mu_true - global_control_mean
        cos_sim = F.cosine_similarity(
            delta_pred.unsqueeze(0),
            delta_true.unsqueeze(0),
            dim=1,
            eps=1e-8,
        )
        return (1 - cos_sim).mean()

    def projected_covariance_matching_loss(
        pred_samples: torch.Tensor,
        true_samples: torch.Tensor,
        n_projections: int = 64,
    ):
        pred_centered = pred_samples - pred_samples.mean(dim=0, keepdim=True)
        true_centered = true_samples - true_samples.mean(dim=0, keepdim=True)

        pred_var = pred_centered.pow(2).mean(dim=0)
        true_var = true_centered.pow(2).mean(dim=0)
        loss_var = F.mse_loss(torch.sqrt(pred_var + 1e-6), torch.sqrt(true_var + 1e-6))

        feature_dim = pred_samples.shape[1]
        proj_dim = min(n_projections, feature_dim)
        projections = torch.randn(
            feature_dim,
            proj_dim,
            device=pred_samples.device,
            generator=projection_generator,
        )
        projections = F.normalize(projections, dim=0)

        pred_proj = pred_centered @ projections
        true_proj = true_centered @ projections

        pred_cov = pred_proj.T @ pred_proj / max(pred_proj.shape[0] - 1, 1)
        true_cov = true_proj.T @ true_proj / max(true_proj.shape[0] - 1, 1)
        loss_cov = F.mse_loss(pred_cov, true_cov)
        return loss_var, loss_cov

    def _to_dense_numpy(matrix):
        if hasattr(matrix, "toarray"):
            return matrix.toarray()
        return np.asarray(matrix)

    def pretrain_foundation_backbone(
        model: AIDOCellPotentialNetwork,
        train_adata_object,
    ) -> None:
        if FOUNDATION_EMB_KEY not in train_adata_object.obsm:
            raise KeyError(
                f"Requested use_aido_potential=True but `{FOUNDATION_EMB_KEY}` "
                "was not found in adata.obsm."
            )

        target_embeddings = np.asarray(train_adata_object.obsm[FOUNDATION_EMB_KEY], dtype=np.float32)
        indices = np.arange(train_adata_object.n_obs)
        optimizer = AdamW(
            list(model.backbone.parameters()) + list(model.backbone_norm.parameters()),
            lr=FOUNDATION_PRETRAIN_LR,
            weight_decay=1e-5,
        )

        model.unfreeze_backbone()
        for foundation_epoch in range(FOUNDATION_PRETRAIN_EPOCHS):
            np.random.shuffle(indices)
            running_loss = 0.0
            num_batches = 0
            for start in range(0, len(indices), FOUNDATION_PRETRAIN_BATCH_SIZE):
                batch_idx = indices[start : start + FOUNDATION_PRETRAIN_BATCH_SIZE]
                expr_np = _to_dense_numpy(train_adata_object.X[batch_idx]).astype(np.float32, copy=False)
                target_np = target_embeddings[batch_idx]

                expr_batch = torch.from_numpy(expr_np).to(DEVICE)
                target_batch = torch.from_numpy(target_np).to(DEVICE)

                optimizer.zero_grad(set_to_none=True)
                pred_embedding = model.encode_expression(expr_batch)
                loss_embed = F.mse_loss(pred_embedding, target_batch)
                loss_align = 1.0 - F.cosine_similarity(pred_embedding, target_batch, dim=1).mean()
                foundation_loss = loss_embed + (0.1 * loss_align)
                foundation_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.backbone.parameters(), 1.0)
                optimizer.step()

                running_loss += float(foundation_loss.item())
                num_batches += 1

            avg_foundation_loss = running_loss / max(num_batches, 1)
            print(
                f"Foundation pretrain epoch {foundation_epoch + 1}/{FOUNDATION_PRETRAIN_EPOCHS} "
                f"loss={avg_foundation_loss:.4f}"
            )
            wandb_run.log(
                {
                    "foundation/pretrain_loss": avg_foundation_loss,
                    "foundation/pretrain_epoch": foundation_epoch,
                }
            )

        model.freeze_backbone()

    # --------------------
    # Basic dims
    # --------------------
    embedding_shape:int = 0 ## this is supposed to be the shape of the embedding.
    NGENES = train_dataset.adata.shape[1]
    ZDIM = max(16, NGENES // 64)

    if USE_EMBEDDINGS:
        INPUT_DIM = (LATENT_DIM if USE_LATENT else NGENES) + EMBEDDING_DIM + ZDIM
    else:
        INPUT_DIM = (LATENT_DIM if USE_LATENT else NGENES) + ZDIM

    # --------------------
    # Optional GRN graph
    # --------------------
    edge_index = None
    if USE_GRAPH:
        G = load_nw_from_tsv(GRN_TSV_PATH)
        edge_index = return_edge_index_from_nx(G, train_dataset.gene2num).to(DEVICE)

    # --------------------
    # Models
    # --------------------
    Thash = None
    if USE_GRAPH:
        T = TransportMapGRN(
            input_dim=INPUT_DIM,
            hidden_dim=HIDDEN_DIM,
            nhead=NHEAD,
            output_dim=(LATENT_DIM if USE_LATENT else NGENES),
            return_attn=False,
            max_num_perts=NGENES,
        ).to(DEVICE)
    else:
        ## these will be the embeddings file we're using for conditional potential
        if pert_embeddings_file is not None:
            if pert_embeddings_file.endswith(".pickle"):
                with open(pert_embeddings_file, "rb") as fp:
                    pert_embeddings = pickle.load(fp)
            elif pert_embeddings_file.endswith(".pth"):
                with open(pert_embeddings_file, "rb") as fp:
                    ems = torch.load(fp)
                emstensor = ems["embeddings"]
                pert_embeddings = {}
                for i, name in enumerate(ems["objects"]):
                    pert_embeddings[name] = emstensor[i]

            embs = list(pert_embeddings.values())
            embedding_shape = embs[0].shape[0]
            pert_embeddings_tensor = torch.zeros(train_dataset.adata.n_vars, embedding_shape, dtype=torch.float32)
            for gene_name, num in train_dataset.gene2num.items():
                if gene_name in pert_embeddings:
                    embedding = pert_embeddings[gene_name]
                    pert_embeddings_tensor[num] = torch.tensor(embedding, dtype=torch.float32)
            
            if USE_HYPERNETWORK:
                T = TransportMapHyperNet(
                    input_dim=INPUT_DIM,
                    hidden_dim=HIDDEN_DIM,
                    nhead=NHEAD,
                    output_dim=(LATENT_DIM if USE_LATENT else NGENES),
                    return_attn=False,
                    max_num_perts=NGENES,
                    perturbation_embeddings=pert_embeddings_tensor.to(DEVICE),
                    freeze_pert_gradients=freeze_pert_gradients,
                ).to(DEVICE)
            elif USE_PCNET:
                pcnet_graph = load_pcnet_edge_index(train_dataset.gene2num)
                T = TransportMapPCNet(
                    input_dim=INPUT_DIM,
                    hidden_dim=HIDDEN_DIM,
                    output_dim=(LATENT_DIM if USE_LATENT else NGENES),
                    n_heads=NHEAD,
                    lora_dim=0.8,
                    hidden_channels=16,
                    pcnet_graph=pcnet_graph,
                    perturbation_embeddings=pert_embeddings_tensor.to(DEVICE),
                    freeze_pert_gradients=freeze_pert_gradients,
                ).to(DEVICE)
            elif USE_MOE_DECODER:
                T = TransportMapMoE(
                    input_dim=INPUT_DIM,
                    hidden_dim=HIDDEN_DIM,
                    nhead=NHEAD,
                    output_dim=(LATENT_DIM if USE_LATENT else NGENES),
                    return_attn=False,
                    max_num_perts=NGENES,
                    perturbation_embeddings=pert_embeddings_tensor.to(DEVICE),
                    freeze_pert_gradients=freeze_pert_gradients,
                    moe_num_experts=MOE_NUM_EXPERTS,
                    moe_top_k=MOE_TOP_K,
                    moe_prior_weight=MOE_PRIOR_WEIGHT,
                    moe_router_hidden_dim=MOE_ROUTER_HIDDEN_DIM,
                    gene_expert_assignments=(
                        pathway_gene_expert_assignments.to(DEVICE)
                        if pathway_gene_expert_assignments is not None
                        else None
                    ),
                ).to(DEVICE)
            else:
                T = TransportMapAttnv2(
                    input_dim=INPUT_DIM,
                    hidden_dim=HIDDEN_DIM,
                    nhead=NHEAD,
                    output_dim=(LATENT_DIM if USE_LATENT else NGENES),
                    return_attn=False,
                    max_num_perts=NGENES,
                    perturbation_embeddings=pert_embeddings_tensor.to(DEVICE),
                    freeze_pert_gradients=freeze_pert_gradients,
                ).to(DEVICE)

            if ENFORCE_CYCLE_CONSISTENCY:
                Thash = SimpleCycleNetwork(
                    input_dim=NGENES,
                    output_dim=INPUT_DIM,
                    num_perts=NGENES,
                    hidden_dim=HIDDEN_DIM,
                ).to(DEVICE)
        else:
            if USE_GENE_ONTOLOGY:
                data, meta = build_heterodata_from_root_dummy(
                    root=GO_ROOT_PATH,
                    total_gene_id=train_adata.var["ensembl_id"].values,
                )
                T = TransportMapWithGeneOntology(
                    input_dim=INPUT_DIM,
                    n_genes=NGENES,
                    hidden_dim=HIDDEN_DIM,
                    gene_ontology_graph=data,
                    output_dim=(LATENT_DIM if USE_LATENT else NGENES),
                    return_attn=False,
                    max_num_perts=NGENES,
                ).to(DEVICE)
           
            else:
                T = TransportMapAttn(
                    input_dim=INPUT_DIM,
                    hidden_dim=HIDDEN_DIM,
                    nhead=NHEAD,
                    output_dim=(LATENT_DIM if USE_LATENT else NGENES),
                    return_attn=False,
                    max_num_perts=NGENES,
                ).to(DEVICE)

    if USE_MOE_DECODER and pert_embeddings_file is None:
        raise ValueError("use_moe_decoder=True requires pert_embeddings_file so routing can use perturbation embeddings at inference time.")

    conditional_potential_enabled = (
        CONDITIONAL_POTENTIAL
        and embedding_shape > 0
        and hasattr(T, "get_perturbation_embeddings")
    )
    if CONDITIONAL_POTENTIAL and not conditional_potential_enabled:
        print("Conditional potential requested, but transport model has no perturbation embedding interface. Falling back to unconditional potential.")

    ## for potential network set, conditional potential network.
    ## im having it simply change the input dim of potential networks 
    PRETRAIN_LR = 1e-3
    f: Union[None, PotentialNetwork, PotentialNetworkv2] = None
    if not ABLATE_POTENTIAL_NETWORK:
        if USE_LATENT:
            POTENTIAL_INPUT_DIM = LATENT_DIM
        else:
            POTENTIAL_INPUT_DIM = NGENES if not conditional_potential_enabled else NGENES + embedding_shape
        if USE_CHEAPER_POTENTIAL:
            f = PotentialNetworkv2(
                input_dim=POTENTIAL_INPUT_DIM,
                hidden_dim=HIDDEN_DIM,
                nhead=NHEAD,
                return_attn=False,
            ).to(DEVICE)
        else:
            if CONTRASTIVE_PRETRAINING:
                f = PotentialNetworkv3(
                    input_dim=POTENTIAL_INPUT_DIM,
                    hidden_dim=HIDDEN_DIM,
                    nhead=NHEAD,
                    dropout=True,
                    return_attn=False,
                ).to(DEVICE)
            else:
                if USE_AIDO_POTENTIAL:
                    f = AIDOCellPotentialNetwork(
                        input_dim=POTENTIAL_INPUT_DIM,
                        foundation_dim=int(train_adata.obsm[FOUNDATION_EMB_KEY].shape[1]),
                        head_hidden_dim=256,
                        dropout=0.1,
                    ).to(DEVICE)
                    pretrain_foundation_backbone(f, train_adata)
                elif USE_FILM_POTENTIAL:
                    f = FiLMPotentialNetwork(
                        input_dim =POTENTIAL_INPUT_DIM,
                        hidden_dim = HIDDEN_DIM,
                        nhead = NHEAD,
                    ).to(DEVICE)

                else:
                    f = PotentialNetwork(
                        input_dim=POTENTIAL_INPUT_DIM,
                        hidden_dim=HIDDEN_DIM,
                        nhead=NHEAD,
                        return_attn=False,
                    ).to(DEVICE)

    print_model_params(T)
    if f is not None:
        print_model_params(f)

    if Thash is not None:
        transport_optimizer = AdamW(list(T.parameters()) + list(Thash.parameters()), lr=LR_TRANSPORT, weight_decay=WEIGHT_DECAY)
    else:
        transport_optimizer = AdamW(T.parameters(), lr=LR_TRANSPORT, weight_decay=WEIGHT_DECAY)

    if f is not None:
        potential_optimizer = AdamW(f.parameters(), lr=LR_POTENTIAL, weight_decay=WEIGHT_DECAY)
        if CONTRASTIVE_PRETRAINING:
            pretraining_optimizer = AdamW(f.parameters(), lr=LR_POTENTIAL, weight_decay=WEIGHT_DECAY)

    all_epoch_pvalues = []
    best_val_mse = float("inf")
    best_val_w2 = float("inf")
    best_model = None

    # --------------------
    # Optional latent decoder
    # --------------------
    decoder = None
    if USE_LATENT:
        decoder = load_frozen_decoder(
            input_dim=NGENES,
            latent_dim=LATENT_DIM,
            weights_path=AE_WEIGHTS_PATH,
            device=DEVICE,
        )
    expression_metrics_enabled = (not USE_LATENT) or (decoder is not None)

    sinkhorn_loss = SamplesLoss(
        "sinkhorn",
        p=2,
        blur=0.05,
        scaling=0.5,
        debias=True,
        backend="tensorized",
    )
    idx2gene = {idx: gene for gene, idx in train_dataset.gene2num.items()}

    print("Starting Training...")
    if USE_LATENT:
        if decoder is not None:
            print(
                "NOTE: latent training is used, and validation/test metrics are computed "
                "in expression space via the provided decoder."
            )
        else:
            print(
                "NOTE: latent training is used without an external decoder, so validation/test "
                "metrics will remain in latent space."
            )

    ## TODO: HANDLE CONTRASTIVE AND CONDITIONAL CASE. 
    # ---------------- PRETRAIN LOOP ----------------
    if CONTRASTIVE_PRETRAINING and f is not None:
        f.pretraining_phase = True
        bce = torch.nn.BCEWithLogitsLoss()
        xce = torch.nn.CrossEntropyLoss()

        def info_nce_from_triplets(z_a, z_p, z_negs, tau=0.1):
            z_a = F.normalize(z_a, dim=-1)
            z_p = F.normalize(z_p, dim=-1)
            z_negs = F.normalize(z_negs, dim=-1)
            sim_pos = (z_a * z_p).sum(dim=-1, keepdim=True)
            sim_neg = (z_a.unsqueeze(1) * z_negs).sum(dim=-1)
            logits = torch.cat([sim_pos, sim_neg], dim=1) / tau
            targets = torch.zeros(z_a.size(0), dtype=torch.long, device=z_a.device)
            return xce(logits, targets)

        pretraining_dataset = PerturbationContrastiveDataset(
            adata_object=train_adata,
            subset_percent=None,
            use_latents=USE_LATENT,
            n_pos=1,
            n_neg=8,
            balanced_perts=True,
            include_ctrl=True,
        )
        val_pdataset = PerturbationContrastiveDataset(
            adata_object=val_adata,
            subset_percent=None,
            use_latents=USE_LATENT,
            n_pos=1,
            n_neg=8,
            balanced_perts=True,
            include_ctrl=True,
        )

        opt_f = torch.optim.AdamW(f.parameters(), lr=PRETRAIN_LR, weight_decay=1e-4)
        w_cls = 1.0
        w_con = 1.0
        tau = 0.1

        f.train()
        for pepoch in range(PRETRAIN_EPOCHS):
            step_loop = tqdm(range(PRETRAIN_STEPS), desc=f"Pretrain Epoch {pepoch+1}/{PRETRAIN_EPOCHS}")
            epoch_loss = 0.0
            epoch_acc = 0.0

            for stepnum in step_loop:
                batch = pretraining_dataset.sample_batch(PRETRAIN_BSZ)
                opt_f.zero_grad(set_to_none=True)

                if USE_LATENT:
                    Xc, Xc_enc, y_ctrl, Xa, Xa_enc, y_pert, Xpos, Xpos_enc, Xnegs, Xnegs_enc, pertnum, de_idx = batch
                    Xc_in = Xc_enc.to(DEVICE, non_blocking=True)
                    Xa_in = Xa_enc.to(DEVICE, non_blocking=True)
                    Xpos_in = Xpos_enc.to(DEVICE, non_blocking=True)
                    Xnegs_in = Xnegs_enc.to(DEVICE, non_blocking=True)
                else:
                    Xc, y_ctrl, Xa, y_pert, Xpos, Xnegs, pertnum, de_idx = batch
                    Xc_in = Xc.to(DEVICE, non_blocking=True) ##  these correspond to control
                    Xa_in = Xa.to(DEVICE, non_blocking=True) ## these correspond to perturbed 
                    Xpos_in = Xpos.to(DEVICE, non_blocking=True) 
                    Xnegs_in = Xnegs.to(DEVICE, non_blocking=True)

                y_ctrl = y_ctrl.to(DEVICE).float()
                y_pert = y_pert.to(DEVICE).float()

                z_c, logit_c = f(Xc_in)
                z_a, logit_a = f(Xa_in)

                logits = torch.cat([logit_c, logit_a], dim=0)
                labels = torch.cat([y_ctrl, y_pert], dim=0)
                loss_cls = bce(logits, labels)

                with torch.no_grad():
                    preds = (torch.sigmoid(logits) > 0.5).float()
                    acc = (preds == labels).float().mean()

                z_p, _ = f(Xpos_in)
                B, K = Xnegs_in.shape[0], Xnegs_in.shape[1]
                z_n_flat, _ = f(Xnegs_in.view(B * K, -1))
                z_negs = z_n_flat.view(B, K, -1)

                loss_con = info_nce_from_triplets(z_a, z_p, z_negs, tau=tau)
                loss = w_cls * loss_cls + w_con * loss_con
                loss.backward()
                torch.nn.utils.clip_grad_norm_(f.parameters(), 1.0)
                opt_f.step()

                epoch_loss += loss.item()
                epoch_acc += acc.item()
                step_loop.set_postfix({
                    "loss": f"{loss.item():.4f}",
                    "cls": f"{loss_cls.item():.4f}",
                    "con": f"{loss_con.item():.4f}",
                    "acc": f"{acc.item():.3f}",
                })

            n = float(PRETRAIN_STEPS)
            print(f"[Pretrain epoch {pepoch+1}] loss={epoch_loss/n:.4f} acc={epoch_acc/n:.3f}")

            # Validation
            f.eval()
            with torch.no_grad():
                val_steps = 50
                val_loss = 0.0
                val_acc = 0.0
                per_pert_stats = {}

                for vstep in range(val_steps):
                    try:
                        vb = val_pdataset.sample_same_type(PRETRAIN_BSZ)
                    except ValueError:
                        try:
                            vb = val_pdataset.sample_same_type(max(4, PRETRAIN_BSZ // 4))
                        except ValueError:
                            continue

                    if USE_LATENT:
                        Xc_in = vb.x_enc.to(DEVICE, non_blocking=True)
                        Xp_in = vb.y_enc.to(DEVICE, non_blocking=True)
                    else:
                        Xc_in = vb.x.to(DEVICE, non_blocking=True)
                        Xp_in = vb.y.to(DEVICE, non_blocking=True)

                    _, logit_c = f(Xc_in)
                    _, logit_p = f(Xp_in)

                    logits = torch.cat([logit_c, logit_p], dim=0)
                    labels = torch.cat([
                        torch.zeros_like(logit_c, device=DEVICE),
                        torch.ones_like(logit_p, device=DEVICE),
                    ], dim=0)

                    loss_v = bce(logits, labels)
                    probs = torch.sigmoid(logits)
                    preds = (probs > 0.5).float()
                    acc_v = (preds == labels).float().mean()

                    val_loss += loss_v.item()
                    val_acc += acc_v.item()

                    pn = int(vb.pertnum[0].item()) if hasattr(vb, "pertnum") else -999
                    p_ctrl_mean = torch.sigmoid(logit_c).mean().item()
                    p_pert_mean = torch.sigmoid(logit_p).mean().item()

                    if pn not in per_pert_stats:
                        per_pert_stats[pn] = {"n": 0, "loss": 0.0, "acc": 0.0, "p_ctrl": 0.0, "p_pert": 0.0}
                    s = per_pert_stats[pn]
                    s["n"] += 1
                    s["loss"] += loss_v.item()
                    s["acc"] += acc_v.item()
                    s["p_ctrl"] += p_ctrl_mean
                    s["p_pert"] += p_pert_mean

                denom = max(1, val_steps)
                print(f"[Val epoch {pepoch+1}] loss={val_loss/denom:.4f} acc={val_acc/denom:.3f}")

                items = sorted(per_pert_stats.items(), key=lambda kv: kv[1]["n"], reverse=True)
                print("OOD perturbation prediction summary (per perturbation type):")
                for pn, s in items[:10]:
                    n = max(1, s["n"])
                    if hasattr(val_pdataset, "gene_list") and 0 <= pn < len(val_pdataset.gene_list):
                        pname = str(val_pdataset.gene_list[pn])
                    else:
                        pname = str(pn)
                    print(
                        f"  pert={pname:>12} | "
                        f"p(ctrl)->1={s['p_ctrl']/n:.3f} | "
                        f"p(pert)->1={s['p_pert']/n:.3f} | "
                        f"acc={s['acc']/n:.3f} | "
                        f"loss={s['loss']/n:.4f} | "
                        f"samples={s['n']}"
                    )
            f.train()

    if f is not None:
        f.pretraining_phase = False

    # --------------------
    # TRAIN LOOP
    # --------------------
    for epoch in range(NUM_EPOCHS):
        T.train()
        if f is not None:
            f.train()

        pbar = tqdm(total=NUM_STEPS, desc=f"Epoch {epoch+1}")

        for step in range(NUM_STEPS):
            # === 1) Train Transport (T) ===
            if f is not None:
                freeze(f)
            unfreeze(T)

            for _ in range(T_ITER):
                torch.cuda.empty_cache()
                gc.collect()

                batch = train_dataset.sample_same_type(BATCH_SIZE)

                if USE_LATENT:
                    Xs = batch.x_enc.to(DEVICE)
                    Ys = batch.y_enc.to(DEVICE)
                else:
                    Xs = batch.x.to(DEVICE)
                    Ys = batch.y.to(DEVICE)

                pertnums = batch.pertnum.to(DEVICE)
                de_idxs = batch.de_idx.to(DEVICE)
                curr_batch_size = Xs.shape[0]

                transport_optimizer.zero_grad(set_to_none=True)

                X_expanded = Xs.unsqueeze(1).repeat(1, Z_SIZE, 1)
                pertnums_expanded = pertnums.repeat_interleave(Z_SIZE)
                Z = torch.randn(curr_batch_size, Z_SIZE, ZDIM, device=DEVICE)

                XZ = torch.cat([X_expanded, Z], dim=2)
                XZ_flat = XZ.view(-1, INPUT_DIM)

                if USE_GRAPH:
                    T_out_flat = T(XZ_flat, pertnums_expanded, edge_index)
                else:
                    T_out_flat = T(XZ_flat, pertnums_expanded)

                out_dim = LATENT_DIM if USE_LATENT else NGENES
                T_out = T_out_flat.view(curr_batch_size, Z_SIZE, out_dim)

                t_dist = T_out.mean(1)
                y_dist = Ys
                generated_samples = T_out.reshape(-1, out_dim)
                sinkhorn_targets = Ys

                if USE_SINKHORN_PSUEDOBULK:
                    loss_transport = sinkhorn_transport_loss(
                        sinkhorn_loss,
                        pred_samples=generated_samples,
                        true_samples=sinkhorn_targets,
                        de_idxs=de_idxs[0] if de_idxs.ndim > 1 else de_idxs,
                    ) + pseudobulk_mse(predicted_perturbed=t_dist, true_perturbed=y_dist)
                elif USE_SINKHORN:
                    loss_transport = sinkhorn_transport_loss(
                        sinkhorn_loss,
                        pred_samples=generated_samples,
                        true_samples=sinkhorn_targets,
                        de_idxs=de_idxs[0] if de_idxs.ndim > 1 else de_idxs,
                    )
                elif USE_PSEUDOBULK_MSE:
                    loss_transport = pseudobulk_mse(predicted_perturbed=t_dist, true_perturbed=y_dist)
                    if USE_HYBRID_DISTRIBUTION_LOSS:
                        hybrid_sinkhorn_loss = sinkhorn_transport_loss(
                            sinkhorn_loss,
                            pred_samples=generated_samples,
                            true_samples=sinkhorn_targets,
                            de_idxs=de_idxs[0] if de_idxs.ndim > 1 else de_idxs,
                        )
                        hybrid_pointwise_loss = F.mse_loss(
                            generated_samples,
                            Ys.repeat_interleave(Z_SIZE, dim=0),
                        )
                        loss_transport = (
                            loss_transport
                            + (HYBRID_SINKHORN_WEIGHT * hybrid_sinkhorn_loss)
                            + (HYBRID_POINTWISE_WEIGHT * hybrid_pointwise_loss)
                        )
                else:
                    loss_transport = F.mse_loss(t_dist, y_dist)

                if not USE_PSEUDOBULK_MSE or not USE_HYBRID_DISTRIBUTION_LOSS:
                    hybrid_sinkhorn_loss = generated_samples.new_tensor(0.0)
                    hybrid_pointwise_loss = generated_samples.new_tensor(0.0)

                pathway_local_loss = generated_samples.new_tensor(0.0)
                pathway_delta_loss = generated_samples.new_tensor(0.0)
                if pathway_supervision is not None:
                    pathway_local_loss = compute_pathway_local_loss(
                        pred=t_dist,
                        target=y_dist,
                        pertnums=pertnums,
                        pertnum_to_gene_weights=pathway_supervision['pertnum_to_gene_weights'],
                        device=DEVICE,
                    )
                    pathway_delta_loss = compute_pathway_delta_loss(
                        pred=t_dist,
                        target=y_dist,
                        ctrl=Xs,
                        pertnums=pertnums,
                        pathway_gene_indices=pathway_supervision['pathway_gene_indices'],
                        pathway_specificity_weights=pathway_supervision['pathway_specificity_weights'],
                        pertnum_to_pathway_ids=pathway_supervision['pertnum_to_pathway_ids'],
                        device=DEVICE,
                    )

                if Thash is not None:
                    Xhat = Thash(T_out_flat.view(-1, out_dim), pertnums_expanded)

                loss_potential = 0
                if f is not None:
                    if conditional_potential_enabled:
                        pertnum_embeddings = T.get_perturbation_embeddings(pertnums_expanded)
                        generated_samples_appended = torch.cat([generated_samples,pertnum_embeddings],dim=1)
                        loss_potential = -f(generated_samples_appended).mean()
                    else:
                        loss_potential = -f(generated_samples).mean()
                loss_directionality = pseudo_bulk_direction_loss(t_dist, y_dist, Xs)
                loss_var_matching, loss_cov_matching = projected_covariance_matching_loss(
                    pred_samples=generated_samples,
                    true_samples=y_dist,
                )

                cycle_loss = 0
                if ENFORCE_CYCLE_CONSISTENCY:
                    cycle_loss = F.mse_loss(Xhat, XZ_flat)

                routing_aux_loss = generated_samples.new_tensor(0.0)
                routing_stats = {}
                if hasattr(T, "get_aux_loss"):
                    routing_aux_loss = T.get_aux_loss()
                    if hasattr(T, "get_last_routing_stats"):
                        routing_stats = T.get_last_routing_stats()

                loss_T = (
                    loss_transport
                    + (LAMBDA_DIRECTIONALITY * loss_directionality)
                    + (LAMBDA_VAR_MATCHING * loss_var_matching)
                    + (LAMBDA_COV_MATCHING * loss_cov_matching)
                    + (PATHWAY_LOCAL_LOSS_WEIGHT * pathway_local_loss)
                    + (PATHWAY_DELTA_LOSS_WEIGHT * pathway_delta_loss)
                    + (MOE_AUX_LOSS_WEIGHT * routing_aux_loss)
                    + 0.4 * cycle_loss
                )
                if epoch >= WARMUP_EPOCHS:
                    loss_T = loss_T + (GAMMA * loss_potential)

                loss_T.backward()
                torch.nn.utils.clip_grad_norm_(T.parameters(), 1.0)
                transport_optimizer.step()

            # === 2) Train Potential (f) ===
            loss_f = torch.tensor(0.0, device=DEVICE)
            if f is not None:
                freeze(T)
                unfreeze(f)
                for _ in range(F_ITER):
                    potential_optimizer.zero_grad(set_to_none=True)
                    batch = train_dataset.sample_same_type(BATCH_SIZE)
                    if USE_LATENT:
                        Xs = batch.x_enc.to(DEVICE)
                        Ys = batch.y_enc.to(DEVICE)
                    else:
                        Xs = batch.x.to(DEVICE)
                        Ys = batch.y.to(DEVICE)

                    pertnums = batch.pertnum.to(DEVICE)
                    curr_batch_size = Xs.shape[0]

                    X_expanded = Xs.unsqueeze(1).repeat(1, Z_SIZE, 1)
                    Z_multi = torch.randn(curr_batch_size, Z_SIZE, ZDIM, device=DEVICE)
                    XZ_single = torch.cat([X_expanded, Z_multi], dim=2).view(-1, INPUT_DIM)
                    pertnums_expanded = pertnums.repeat_interleave(Z_SIZE)

                    with torch.no_grad():
                        if USE_GRAPH:
                            fake_Ys = T(XZ_single, pertnums_expanded, edge_index)
                        else:
                            fake_Ys = T(XZ_single, pertnums_expanded)

                    if conditional_potential_enabled:
                        expanded_embeddings = T.get_perturbation_embeddings(pertnums_expanded)
                        pertnum_embeddings = T.get_perturbation_embeddings(pertnums)
                        Ys = torch.cat([Ys,pertnum_embeddings],dim=1)
                        fake_Ys = torch.cat([fake_Ys,expanded_embeddings],dim=1)

                    real_scores = f(Ys)
                    fake_scores = f(fake_Ys)
                    loss_drift = 0.5 * (real_scores.pow(2).mean() + fake_scores.pow(2).mean())
                    loss_f = fake_scores.mean() - real_scores.mean() + (CRITIC_DRIFT * loss_drift)
                    loss_f.backward()
                    torch.nn.utils.clip_grad_norm_(f.parameters(), 1.0)
                    potential_optimizer.step()

            pbar.set_postfix({"L_T": float(loss_T.item()), "L_f": float(loss_f.item())})
            pbar.update(1)
            train_log = {
                "train/loss_T": loss_T.item(),
                "train/loss_f": loss_f.item(),
                "train/loss_transport": loss_transport.item(),
                "train/loss_hybrid_sinkhorn": hybrid_sinkhorn_loss.item(),
                "train/loss_hybrid_pointwise": hybrid_pointwise_loss.item(),
                "train/loss_pathway_local": pathway_local_loss.item(),
                "train/loss_pathway_delta": pathway_delta_loss.item(),
                "train/loss_directionality": loss_directionality.item(),
                "train/loss_var_matching": loss_var_matching.item(),
                "train/loss_cov_matching": loss_cov_matching.item(),
                "train/loss_critic_drift": float(loss_drift.item()) if f is not None else 0.0,
                "train/moe_aux_loss": float(routing_aux_loss.item()) if hasattr(T, "get_aux_loss") else 0.0,
                "epoch": epoch,
            }
            if routing_stats:
                train_log.update({f"train/moe_{k}": v for k, v in routing_stats.items()})
            wandb_run.log(train_log)

        pbar.close()

        # --------------------
        # VALIDATION
        # --------------------
        print("Testing Validation ...")
        T.eval()

        val_mse_list = []
        val_demse_list = []
        PertPredictions = defaultdict(list)
        DePertPredictions = defaultdict(list)
        val_eval_adata = val_dataset.adata

        current_validation_steps = VALIDATION_STEPS if VALIDATION_STEPS is not None else NUM_STEPS
        for _ in range(current_validation_steps):
            batch = val_dataset.sample_same_type(BATCH_SIZE)
            Xs_val, Ys_val = batch.x, batch.y
            pertnums = batch.pertnum
            de_idxs = batch.de_idx

            if USE_LATENT:
                Xs_val_enc = batch.x_enc.to(DEVICE)
                Ys_val = (batch.y.to(DEVICE) if decoder is not None else batch.y_enc.to(DEVICE))
            else:
                Xs_val_enc = Xs_val.to(DEVICE)
                Ys_val = Ys_val.to(DEVICE)

            pertnums = pertnums.to(DEVICE)
            de_idxs = de_idxs.to(DEVICE)

            z = torch.randn(Xs_val_enc.shape[0], ZDIM, device=DEVICE)
            xz = torch.cat([Xs_val_enc, z], dim=1)

            with torch.no_grad():
                if USE_GRAPH:
                    pred_emb = T(xz, pertnums, edge_index)
                else:
                    pred_emb = T(xz, pertnums)
                pred = decode_predictions(pred_emb, decoder)

            mse = F.mse_loss(pred, Ys_val)
            val_mse_list.append(float(mse.item()))

            de_mse = deg_mse(pred, Ys_val, de_idxs)
            val_demse_list.append(float(de_mse.item()))
            preds_de = gather_de_predictions(pred, de_idxs)

            for pertnum_i, pred_sample in zip(pertnums.cpu().numpy(), pred.detach().cpu().numpy()):
                PertPredictions[pertnum_i].append(torch.from_numpy(pred_sample))
            for pertnum_i, depred_sample in zip(pertnums.cpu().numpy(), preds_de):
                DePertPredictions[pertnum_i].append(depred_sample)

        print("Performing fillup ...")
        eval_pertnums = sorted(int(pn) for pn in np.unique(val_dataset.pertnums) if int(pn) >= 0)
        for perturbation_type in eval_pertnums:
            gene_name = idx2gene[perturbation_type]
            cond = f"{gene_name}+ctrl"
            numgt = val_eval_adata[val_eval_adata.obs["condition"] == cond].n_obs
            numpred = len(PertPredictions[perturbation_type])
            num_left = numgt - numpred
            if num_left > 0:
                for J in range(num_left // BATCH_SIZE + 1):
                    fillup_batch = val_dataset.sample_certain_type(BATCH_SIZE, perturbation_type)
                    Xs_val, Ys_val = fillup_batch.x, fillup_batch.y
                    pertnums = fillup_batch.pertnum
                    de_idxs = fillup_batch.de_idx

                    if USE_LATENT:
                        Xs_val_enc = fillup_batch.x_enc.to(DEVICE)
                        Ys_val = (fillup_batch.y.to(DEVICE) if decoder is not None else fillup_batch.y_enc.to(DEVICE))
                    else:
                        Xs_val_enc = Xs_val.to(DEVICE)
                        Ys_val = Ys_val.to(DEVICE)

                    pertnums = pertnums.to(DEVICE)
                    de_idxs = de_idxs.to(DEVICE)
                    z = torch.randn(Xs_val_enc.shape[0], ZDIM, device=DEVICE)
                    xz = torch.cat([Xs_val_enc, z], dim=1)
                    with torch.no_grad():
                        if USE_GRAPH:
                            pred_emb = T(xz, pertnums, edge_index)
                        else:
                            pred_emb = T(xz, pertnums)
                        pred = decode_predictions(pred_emb, decoder)
                    preds_de = gather_de_predictions(pred, de_idxs)
                    for pertnum_i, pred_sample in zip(pertnums.cpu().numpy(), pred.detach().cpu().numpy()):
                        PertPredictions[pertnum_i].append(torch.from_numpy(pred_sample))
                    for pertnum_i, depred_sample in zip(pertnums.cpu().numpy(), preds_de):
                        DePertPredictions[pertnum_i].append(depred_sample)

        distribution_metrics = compute_distribution_metrics(
            PertPredictions=PertPredictions,
            eval_adata=val_eval_adata,
            idx2pert=idx2gene,
            use_latent=USE_LATENT and decoder is None,
            seed=SEED,
        )

        if expression_metrics_enabled:
            pdict = CollectPValues(PertPredictions, val_dataset)
            average_pvalue = float(np.mean([np.mean(v) for v in pdict.values()]))
        else:
            pdict = {}
            average_pvalue = float("nan")
        if expression_metrics_enabled:
            ma_pseudo_bulked_mse = MeanAggregatedPseduoBulkMSE(
                PertPredictions=PertPredictions,
                adata=val_eval_adata,
                Pert2De=val_dataset.pert2de,
                idx2pert=idx2gene,
            )
            pseduo_bulked_flip_percentage = PseudoBulkSignFlipPercentage(
                PertPredictions=PertPredictions,
                adata=val_eval_adata,
                Pert2De=val_dataset.pert2de,
                idx2pert=idx2gene,
            )
            pseduo_bulked_pearson_correlation_coefficient = PseudoBulkPearson(
                PertPredictions=PertPredictions,
                adata=val_eval_adata,
                idx2pert=idx2gene,
                Pert2De=val_dataset.pert2de,
            )
            psuedo_bulked_detlapearson_correlation_coefficient = PseudoBulkDeltaPearson(
                PertPredictions=PertPredictions,
                adata=val_eval_adata,
                idx2pert=idx2gene,
                Pert2De=val_dataset.pert2de,
            )
            mean_wass2 = distribution_metrics["wass2_mean"]
            val_pcc = float(pseduo_bulked_pearson_correlation_coefficient["pcc_mean_gears"])
            val_pcc_de = float(pseduo_bulked_pearson_correlation_coefficient["pcc_mean_gears_de"])
            val_delta_pcc = float(psuedo_bulked_detlapearson_correlation_coefficient["pcc_delta_mean"])
            val_delta_pcc_de = float(psuedo_bulked_detlapearson_correlation_coefficient["pcc_delta_mean_de"])
            curr_mse = float(ma_pseudo_bulked_mse["pertwide_mse"])
            curr_demse = float(ma_pseudo_bulked_mse["pertwide_demse"])

            if mean_wass2 < best_val_w2:
                best_val_w2 = mean_wass2
                best_val_mse = curr_mse
                best_model = [T.state_dict(), f.state_dict() if f is not None else None]
            elif curr_mse < best_val_mse and best_model is None:
                best_val_mse = curr_mse
                best_model = [T.state_dict(), f.state_dict() if f is not None else None]
        else:
            mean_wass2 = distribution_metrics["wass2_mean"]
            val_pcc = float("nan")
            val_pcc_de = float("nan")
            val_delta_pcc = float("nan")
            val_delta_pcc_de = float("nan")
            curr_mse = float(np.mean(val_mse_list)) if val_mse_list else float("inf")
            curr_demse = float(np.mean(val_demse_list)) if val_demse_list else float("inf")
            if curr_mse < best_val_mse:
                best_val_mse = curr_mse
                best_model = [T.state_dict(), f.state_dict() if f is not None else None]

        print(f"Epoch {epoch+1} Val MSE: {curr_mse:.4f}")
        wandb_run.log({
            "val/mse": curr_mse,
            "val/de_mse": curr_demse,
            "val/avg_pvalue": average_pvalue,
            "val/wass2_dist": mean_wass2,
            "val/emd_dist": distribution_metrics["emd_mean"],
            "val/sinkhorn_dist": distribution_metrics["sinkhorn_mean"],
            "val/sliced_wasserstein_dist": distribution_metrics["sliced_wasserstein_mean"],
            "val/mmd": distribution_metrics["mmd_mean"],
            "val/pseudo_bulked_pcc": val_pcc,
            "val/pseudo_bulked_pcc_de": val_pcc_de,
            "val/pseudo_bulked_delta_pcc": val_delta_pcc,
            "val/pseudo_bulked_delta_pcc_de": val_delta_pcc_de,
            "best_val_w2": best_val_w2,
        })

        torch.save(T.state_dict(), os.path.join(OUTPUT_DIR, f"transport_map_model_{epoch}_.pth"))

    # --------------------
    # TEST LOOP
    # --------------------
    if not RUN_TEST:
        print("Skipping test loop.")
        print("Done.")
        final_metrics = {
            "best_val_mse": float(best_val_mse),
            "best_val_w2": float(best_val_w2),
        }
        with open(os.path.join(OUTPUT_DIR, "metrics.json"), "w") as fp:
            json.dump(final_metrics, fp, indent=2)
        wandb_run.finish()
        return final_metrics

    print("Running TestLoop")
    T.eval()

    PertPredictions = defaultdict(list)
    DePertPredictions = defaultdict(list)
    val_mse_list = []
    val_demse_list = []
    test_eval_adata = test_dataset.adata

    current_test_steps = TEST_STEPS if TEST_STEPS is not None else 2400
    for _ in range(current_test_steps):
        batch = test_dataset.sample_same_type(BATCH_SIZE)
        Xs_val, Ys_val = batch.x, batch.y
        pertnums = batch.pertnum
        de_idxs = batch.de_idx

        if USE_LATENT:
            Xs_val_enc = batch.x_enc.to(DEVICE)
            Ys_val = (batch.y.to(DEVICE) if decoder is not None else batch.y_enc.to(DEVICE))
        else:
            Xs_val_enc = Xs_val.to(DEVICE)
            Ys_val = Ys_val.to(DEVICE)

        pertnums = pertnums.to(DEVICE)
        de_idxs = de_idxs.to(DEVICE)

        z = torch.randn(Xs_val_enc.shape[0], ZDIM, device=DEVICE)
        xz = torch.cat([Xs_val_enc, z], dim=1)

        with torch.no_grad():
            if USE_GRAPH:
                pred_emb = T(xz, pertnums, edge_index)
            else:
                pred_emb = T(xz, pertnums)
            pred = decode_predictions(pred_emb, decoder)

        mse = F.mse_loss(pred, Ys_val)
        val_mse_list.append(float(mse.item()))

        de_mse = deg_mse(pred, Ys_val, de_idxs)
        val_demse_list.append(float(de_mse.item()))
        preds_de = gather_de_predictions(pred, de_idxs)

        for pertnum_i, pred_sample in zip(pertnums.cpu().numpy(), pred.detach().cpu().numpy()):
            PertPredictions[pertnum_i].append(torch.from_numpy(pred_sample))
        for pertnum_i, depred_sample in zip(pertnums.cpu().numpy(), preds_de):
            DePertPredictions[pertnum_i].append(depred_sample)

    print("Performing fillup on test phase ...")
    eval_pertnums = sorted(int(pn) for pn in np.unique(test_dataset.pertnums) if int(pn) >= 0)
    for perturbation_type in eval_pertnums:
        gene_name = idx2gene[perturbation_type]
        cond = f"{gene_name}+ctrl"
        numgt = test_eval_adata[test_eval_adata.obs["condition"] == cond].n_obs
        numpred = len(PertPredictions[perturbation_type])
        num_left = numgt - numpred
        if num_left > 0:
            for J in range(num_left // BATCH_SIZE + 1):
                fillup_batch = test_dataset.sample_certain_type(BATCH_SIZE, perturbation_type)
                Xs_val, Ys_val = fillup_batch.x, fillup_batch.y
                pertnums = fillup_batch.pertnum
                de_idxs = fillup_batch.de_idx

                if USE_LATENT:
                    Xs_val_enc = fillup_batch.x_enc.to(DEVICE)
                    Ys_val = (fillup_batch.y.to(DEVICE) if decoder is not None else fillup_batch.y_enc.to(DEVICE))
                else:
                    Xs_val_enc = Xs_val.to(DEVICE)
                    Ys_val = Ys_val.to(DEVICE)

                pertnums = pertnums.to(DEVICE)
                de_idxs = de_idxs.to(DEVICE)
                z = torch.randn(Xs_val_enc.shape[0], ZDIM, device=DEVICE)
                xz = torch.cat([Xs_val_enc, z], dim=1)
                with torch.no_grad():
                    if USE_GRAPH:
                        pred_emb = T(xz, pertnums, edge_index)
                    else:
                        pred_emb = T(xz, pertnums)
                    pred = decode_predictions(pred_emb, decoder)
                preds_de = gather_de_predictions(pred, de_idxs)
                for pertnum_i, pred_sample in zip(pertnums.cpu().numpy(), pred.detach().cpu().numpy()):
                    PertPredictions[pertnum_i].append(torch.from_numpy(pred_sample))
                for pertnum_i, depred_sample in zip(pertnums.cpu().numpy(), preds_de):
                    DePertPredictions[pertnum_i].append(depred_sample)

    distribution_metrics = compute_distribution_metrics(
        PertPredictions=PertPredictions,
        eval_adata=test_eval_adata,
        idx2pert=idx2gene,
        use_latent=USE_LATENT and decoder is None,
        seed=SEED,
    )

    if expression_metrics_enabled:
        pdict = CollectPValues(PertPredictions, test_dataset)
        average_pvalue = float(np.mean([np.mean(v) for v in pdict.values()]))
    else:
        pdict = {}
        average_pvalue = float("nan")
    all_epoch_pvalues.append(pdict)
    if expression_metrics_enabled:
        ma_pseudo_bulked_mse = MeanAggregatedPseduoBulkMSE(
            PertPredictions=PertPredictions,
            adata=test_eval_adata,
            Pert2De=test_dataset.pert2de,
            idx2pert=idx2gene,
        )
        pseduo_bulked_flip_percentage = PseudoBulkSignFlipPercentage(
            PertPredictions=PertPredictions,
            adata=test_eval_adata,
            Pert2De=test_dataset.pert2de,
            idx2pert=idx2gene,
        )
        pseduo_bulked_pearson_correlation_coefficient = PseudoBulkPearson(
            PertPredictions=PertPredictions,
            adata=test_eval_adata,
            idx2pert=idx2gene,
            Pert2De=test_dataset.pert2de,
        )
        psuedo_bulked_detlapearson_correlation_coefficient = PseudoBulkDeltaPearson(
            PertPredictions=PertPredictions,
            adata=test_eval_adata,
            idx2pert=idx2gene,
            Pert2De=test_dataset.pert2de,
        )
        mean_wass2 = distribution_metrics["wass2_mean"]
        curr_mse = float(ma_pseudo_bulked_mse["pertwide_mse"])
        curr_demse = float(ma_pseudo_bulked_mse["pertwide_demse"])
        test_pcc = pseduo_bulked_pearson_correlation_coefficient["pcc_mean_gears"]
        test_pcc_de = pseduo_bulked_pearson_correlation_coefficient["pcc_mean_gears_de"]
        test_delta_pcc = psuedo_bulked_detlapearson_correlation_coefficient["pcc_delta_mean"]
        test_delta_pcc_de = psuedo_bulked_detlapearson_correlation_coefficient["pcc_delta_mean_de"]
        test_signflip = pseduo_bulked_flip_percentage["pertwide_flip_all"]
        test_signflip_de = pseduo_bulked_flip_percentage["pertwide_flip_de"]
    else:
        mean_wass2 = distribution_metrics["wass2_mean"]
        curr_mse = float(np.mean(val_mse_list)) if val_mse_list else float("inf")
        curr_demse = float(np.mean(val_demse_list)) if val_demse_list else float("inf")
        test_pcc = float("nan")
        test_pcc_de = float("nan")
        test_delta_pcc = float("nan")
        test_delta_pcc_de = float("nan")
        test_signflip = float("nan")
        test_signflip_de = float("nan")

    final_metrics = {
        "test/mse": curr_mse,
        "test/de_mse": curr_demse,
        "test/avg_pvalue": average_pvalue,
        "best_val_mse": best_val_mse,
        "best_val_w2": best_val_w2,
        "test/pseudo_bulked_pcc": test_pcc,
        "test/pseudo_bulked_pcc_de": test_pcc_de,
        "test/pseudo_bulked_delta_pcc": test_delta_pcc,
        "test/pseudo_bulked_delta_pcc_de": test_delta_pcc_de,
        "test/signflip_percentage": test_signflip,
        "test/singflip_percentage_de": test_signflip_de,
        "test/wass2_dist": mean_wass2,
        "test/emd_dist": distribution_metrics["emd_mean"],
        "test/sinkhorn_dist": distribution_metrics["sinkhorn_mean"],
        "test/sliced_wasserstein_dist": distribution_metrics["sliced_wasserstein_mean"],
        "test/mmd": distribution_metrics["mmd_mean"],
        "test/wass2_distance": mean_wass2,
    }
    wandb_run.log(final_metrics)
    wandb_run.finish()

    torch.save(T.state_dict(), os.path.join(OUTPUT_DIR, "final_transport_map_model.pth"))
    if f is not None:
        torch.save(f.state_dict(), os.path.join(OUTPUT_DIR, "final_potential_network_model.pth"))

    if best_model is not None:
        torch.save(best_model[0], os.path.join(OUTPUT_DIR, "best_model_transport_map.pth"))
        if best_model[1] is not None:
            torch.save(best_model[1], os.path.join(OUTPUT_DIR, "best_model_potential_network.pth"))

    with open(os.path.join(OUTPUT_DIR, "val_perturbation_pvalues_epochwise.json"), "w") as fjson:
        json.dump(
            [{str(k): [float(vv) for vv in v] for k, v in ep.items()} for ep in all_epoch_pvalues],
            fjson,
        )

    with open(os.path.join(OUTPUT_DIR, "metrics.json"), "w") as fp:
        json.dump(final_metrics, fp, indent=2)

    print("Done.")
    return final_metrics


############################
# CLI
############################

if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--config_path", type=str, required=True, help="Path to the YAML config file.")
    parsed_args = args.parse_args()

    with open(parsed_args.config_path, "r") as f:
        config_dict = yaml.safe_load(f)

    config = FullConfig(**config_dict)
    main(
        BATCH_SIZE=config.training.batch_size,
        HIDDEN_DIM=config.model.hidden_dim,
        NHEAD=config.model.nhead,
        T_ITER=config.training.t_iter,
        F_ITER=config.training.f_iter,
        Z_SIZE=config.model.z_size,
        GAMMA=config.training.gamma,
        NUM_STEPS=config.training.num_steps,
        NUM_EPOCHS=config.training.num_epochs,
        USE_EMBEDDINGS=False,
        EMBEDDING_DIM=0,
        USE_LATENT=config.model.use_latent,
        LATENT_DIM=config.model.latent_dim,
        USE_GRAPH=config.model.use_graph,
        USE_SINKHORN=config.training.use_sinkhorn,
        USE_PSEUDOBULK_MSE=config.training.use_pseudobulk_mse,
        USE_GENE_ONTOLOGY=config.training.use_gene_ontology,
        H5AD_PATH=config.data.h5ad_path,
        GO_ROOT_PATH=config.data.go_root_path,
        SPLIT_JSON_PATH=config.data.split_json_path,
        AE_WEIGHTS_PATH=config.data.ae_weights_path or "",
        SUBSET_PERCENT=config.data.subset_percent,
        GRN_TSV_PATH=config.data.grn_tsv_path if config.model.use_graph else "",
        EMBEDDINGS_JSON_PATH="",
        TRAIN_SPLIT=config.data.splits.get("train", 0.8),
        TEST_SPLIT=config.data.splits.get("test", 0.1),
        VAL_SPLIT=config.data.splits.get("val", 0.1),
        LR_TRANSPORT=config.training.lr_transport,
        LR_POTENTIAL=config.training.lr_potential,
        LAMBDA_DIRECTIONALITY=config.training.lambda_directionality,
        CRITIC_DRIFT=config.training.critic_drift,
        LAMBDA_VAR_MATCHING=config.training.lambda_var_matching,
        LAMBDA_COV_MATCHING=config.training.lambda_cov_matching,
        SEED=config.seed,
        WEIGHT_DECAY=config.training.weight_decay,
        pert_embeddings_file=config.model.pert_embeddings_file,
        WANDB_RUN_NAME=config.training.wandb_run_name,
        ABLATE_POTENTIAL_NETWORK=config.training.ablate_potential_network,
        USE_CHEAPER_POTENTIAL=config.model.use_cheaper_potential,
        CONTRASTIVE_PRETRAINING=config.training.contrastive_pretraining,
        ENFORCE_CYCLE_CONSISTENCY=config.training.enforce_cycle_consistency,
        WARMUP_EPOCHS=config.training.warmup_epochs,
        VALIDATION_STEPS=config.training.validation_steps,
        TEST_STEPS=config.training.test_steps,
        RUN_TEST=config.training.run_test,
        OUTPUT_DIR=config.training.output_dir,
        FOUNDATION_EMB_KEY=config.training.foundation_emb_key,
        FOUNDATION_PRETRAIN_EPOCHS=config.training.foundation_pretrain_epochs,
        FOUNDATION_PRETRAIN_BATCH_SIZE=config.training.foundation_pretrain_batch_size,
        FOUNDATION_PRETRAIN_LR=config.training.foundation_pretrain_lr,
        USE_AIDO_POTENTIAL=config.training.use_aido_potential,
        PATHWAY_SUPERVISION_FILE=config.training.pathway_supervision_file,
        PATHWAY_LOCAL_LOSS_WEIGHT=config.training.pathway_local_loss_weight,
        PATHWAY_DELTA_LOSS_WEIGHT=config.training.pathway_delta_loss_weight,
        USE_HYBRID_DISTRIBUTION_LOSS=config.training.use_hybrid_distribution_loss,
        HYBRID_SINKHORN_WEIGHT=config.training.hybrid_sinkhorn_weight,
        HYBRID_POINTWISE_WEIGHT=config.training.hybrid_pointwise_weight,
        CONDITIONAL_POTENTIAL=config.model.conditional_potential,
        USE_FILM_POTENTIAL=config.model.use_film_potential,
        USE_HYPERNETWORK =config.model.use_hypernetwork,
        USE_PCNET=config.model.use_pcnet,
        USE_MOE_DECODER=config.model.use_moe_decoder,
        MOE_NUM_EXPERTS=config.model.moe_num_experts,
        MOE_TOP_K=config.model.moe_top_k,
        MOE_PRIOR_WEIGHT=config.model.moe_prior_weight,
        MOE_ROUTER_HIDDEN_DIM=config.model.moe_router_hidden_dim,
        MOE_USE_PATHWAY_CLUSTERS=config.model.moe_use_pathway_clusters,
        MOE_PATHWAY_FILE=config.model.moe_pathway_file,
        MOE_PATHWAY_NUM_BUCKETS=config.model.moe_pathway_num_buckets,
        MOE_PATHWAY_CLUSTER_SEED=config.model.moe_pathway_cluster_seed,
        USE_OT_GENE_PERT_MODEL=config.model.use_ot_gene_pert_model,
        OT_GENE_PERT_ROOT=config.model.ot_gene_pert_root,
        OT_GENE_PERT_DATASET_NAME=config.model.ot_gene_pert_dataset_name,
        OT_GENE_PERT_ABLATION=config.model.ot_gene_pert_ablation,
        OT_GENE_PERT_MODEL_TYPE=config.model.ot_gene_pert_model_type,
        OT_GENE_PERT_USE_GO=config.model.ot_gene_pert_use_go,
        OT_GENE_PERT_USE_STRING=config.model.ot_gene_pert_use_string,
        OT_GENE_PERT_FILTER_SINGLE_GENE_ONLY=config.model.ot_gene_pert_filter_single_gene_only,
        OT_GENE_PERT_USE_HIG2VEC=config.model.ot_gene_pert_use_hig2vec,
        OT_GENE_PERT_HIG2VEC_PATH=config.model.ot_gene_pert_hig2vec_path,
        OT_GENE_PERT_USE_PCNET_RW=config.model.ot_gene_pert_use_pcnet_rw,
        OT_GENE_PERT_PCNET_GRAPH_PATH=config.model.ot_gene_pert_pcnet_graph_path,
        OT_GENE_PERT_PCNET_WALK_STEPS=config.model.ot_gene_pert_pcnet_walk_steps,
        OT_GENE_PERT_PCNET_RESTART_PROB=config.model.ot_gene_pert_pcnet_restart_prob,
        OT_GENE_PERT_ICNN_HIDDEN=config.model.ot_gene_pert_icnn_hidden,
        OT_GENE_PERT_STRONG_CONVEXITY=config.model.ot_gene_pert_strong_convexity,
        OT_GENE_PERT_HIDDEN_DIM=config.model.ot_gene_pert_hidden_dim,
        OT_GENE_PERT_LATENT_DIM=config.model.ot_gene_pert_latent_dim,
        OT_GENE_PERT_NOISE_DIM=config.model.ot_gene_pert_noise_dim,
        OT_GENE_PERT_LOW_RANK=config.model.ot_gene_pert_low_rank,
        OT_GENE_PERT_LORA_RANK=config.model.ot_gene_pert_lora_rank,
        OT_GENE_PERT_DROPOUT=config.model.ot_gene_pert_dropout,
        OT_GENE_PERT_RETRIEVAL_TOPK=config.model.ot_gene_pert_retrieval_topk,
        OT_GENE_PERT_RETRIEVAL_TEMPERATURE=config.model.ot_gene_pert_retrieval_temperature,
        OT_GENE_PERT_RETRIEVAL_MODE=config.model.ot_gene_pert_retrieval_mode,
        OT_GENE_PERT_RETRIEVAL_ALPHA=config.model.ot_gene_pert_retrieval_alpha,
        OT_GENE_PERT_LEARN_RETRIEVAL_ALPHA=config.model.ot_gene_pert_learn_retrieval_alpha,
        OT_GENE_PERT_RETRIEVAL_ALPHA_MIN=config.model.ot_gene_pert_retrieval_alpha_min,
        OT_GENE_PERT_RETRIEVAL_ALPHA_MAX=config.model.ot_gene_pert_retrieval_alpha_max,
        OT_GENE_PERT_ENTMAX_BISECTION_ITERATIONS=config.model.ot_gene_pert_entmax_bisection_iterations,
        OT_GENE_PERT_SIGNED_RETRIEVAL_MODE=config.model.ot_gene_pert_signed_retrieval_mode,
        OT_GENE_PERT_SIGNED_NEGATIVE_RATIO_MAX=config.model.ot_gene_pert_signed_negative_ratio_max,
        OT_GENE_PERT_SIGNED_NEGATIVE_RATIO_INIT=config.model.ot_gene_pert_signed_negative_ratio_init,
        OT_GENE_PERT_SIGNED_HEAD_DIM=config.model.ot_gene_pert_signed_head_dim,
        OT_GENE_PERT_INIT_CHECKPOINT_PATH=config.model.ot_gene_pert_init_checkpoint_path,
        OT_GENE_PERT_SIGNED_RESPONSE_DIM=config.model.ot_gene_pert_signed_response_dim,
        OT_GENE_PERT_FREEZE_POSITIVE_RETRIEVAL=config.model.ot_gene_pert_freeze_positive_retrieval,
        OT_GENE_PERT_SIGNED_CORRECTION_ENABLED=config.model.ot_gene_pert_signed_correction_enabled,
        OT_GENE_PERT_SIGNED_NEGATIVE_RETRIEVAL_ALPHA=config.model.ot_gene_pert_signed_negative_retrieval_alpha,
        OT_GENE_PERT_SIGNED_NEGATIVE_RETRIEVAL_TEMPERATURE=config.model.ot_gene_pert_signed_negative_retrieval_temperature,
        OT_GENE_PERT_RETRIEVAL_CONFIDENCE_GAIN_ENABLED=config.model.ot_gene_pert_retrieval_confidence_gain_enabled,
        OT_GENE_PERT_RETRIEVAL_CONFIDENCE_GAIN_MIN=config.model.ot_gene_pert_retrieval_confidence_gain_min,
        OT_GENE_PERT_RETRIEVAL_CONFIDENCE_GAIN_MAX=config.model.ot_gene_pert_retrieval_confidence_gain_max,
        OT_GENE_PERT_USE_RESPONSE_PROGRAM_DECOMPOSITION=config.model.ot_gene_pert_use_response_program_decomposition,
        OT_GENE_PERT_TARGET_ALIGNED_BANK=config.model.ot_gene_pert_target_aligned_bank,
        OT_GENE_PERT_TARGET_SELF_KNOCKDOWN=config.model.ot_gene_pert_target_self_knockdown,
        OT_GENE_PERT_COMPUTE_DEG_INFERENCE_METRICS=config.model.ot_gene_pert_compute_deg_inference_metrics,
        OT_GENE_PERT_DEG_INFERENCE_TOP_K=config.model.ot_gene_pert_deg_inference_top_k,
        OT_GENE_PERT_GRAPH_MIX_LAYERS=config.model.ot_gene_pert_graph_mix_layers,
        OT_GENE_PERT_GRAPH_MIX_TOPK=config.model.ot_gene_pert_graph_mix_topk,
        OT_GENE_PERT_GRAPH_MIX_TEMPERATURE=config.model.ot_gene_pert_graph_mix_temperature,
        OT_GENE_PERT_OD_RSR_CANDIDATE_TOPK_PER_SOURCE=config.model.ot_gene_pert_od_rsr_candidate_topk_per_source,
        OT_GENE_PERT_OD_RSR_CANDIDATE_POOL_SIZE=config.model.ot_gene_pert_od_rsr_candidate_pool_size,
        OT_GENE_PERT_OD_RSR_MAX_SELECTED=config.model.ot_gene_pert_od_rsr_max_selected,
        OT_GENE_PERT_OD_RSR_KEY_DIM=config.model.ot_gene_pert_od_rsr_key_dim,
        OT_GENE_PERT_OD_RSR_RESPONSE_DIM=config.model.ot_gene_pert_od_rsr_response_dim,
        USE_HVG=config.data.use_hvg,
        MOE_AUX_LOSS_WEIGHT=config.training.moe_aux_loss_weight,
        OT_GENE_PERT_N_CRITIC_STEPS=config.training.ot_gene_pert_n_critic_steps,
        OT_GENE_PERT_PRETRAIN_EPOCHS=config.training.ot_gene_pert_pretrain_epochs,
        OT_GENE_PERT_EARLY_STOP_PATIENCE=config.training.ot_gene_pert_early_stop_patience,
        OT_GENE_PERT_PRETRAIN_LR=config.training.ot_gene_pert_pretrain_lr,
        OT_GENE_PERT_RECON_COEFF=config.training.ot_gene_pert_recon_coeff,
        OT_GENE_PERT_USE_SINKHORN_LOSS=config.training.ot_gene_pert_use_sinkhorn_loss,
        OT_GENE_PERT_ONLY_SINKHORN_VAL=config.training.ot_gene_pert_only_sinkhorn_val,
        OT_GENE_PERT_SEPARATE_DEG_LOSS=config.training.ot_gene_pert_separate_deg_loss,
        OT_GENE_PERT_DE_GENES_COEFF=config.training.ot_gene_pert_de_genes_coeff,
        OT_GENE_PERT_MEAN_MSE_COEFF=config.training.ot_gene_pert_mean_mse_coeff,
        OT_GENE_PERT_POINTWISE_COEFF=config.training.ot_gene_pert_pointwise_coeff,
        OT_GENE_PERT_DELTA_COSINE_COEFF=config.training.ot_gene_pert_delta_cosine_coeff,
        OT_GENE_PERT_DELTA_COSINE_DE_COEFF=config.training.ot_gene_pert_delta_cosine_de_coeff,
        OT_GENE_PERT_RETRIEVED_PRIOR_COEFF=config.training.ot_gene_pert_retrieved_prior_coeff,
        OT_GENE_PERT_DE_GATE_SUPERVISION_COEFF=config.training.ot_gene_pert_de_gate_supervision_coeff,
        OT_GENE_PERT_RETRIEVAL_PRETRAIN_EPOCHS=config.training.ot_gene_pert_retrieval_pretrain_epochs,
        OT_GENE_PERT_RETRIEVAL_PRETRAIN_LR=config.training.ot_gene_pert_retrieval_pretrain_lr,
        OT_GENE_PERT_RETRIEVAL_PRETRAIN_MSE_COEFF=config.training.ot_gene_pert_retrieval_pretrain_mse_coeff,
        OT_GENE_PERT_RETRIEVAL_PRETRAIN_COSINE_COEFF=config.training.ot_gene_pert_retrieval_pretrain_cosine_coeff,
        OT_GENE_PERT_RETRIEVAL_PRETRAIN_MAGNITUDE_COEFF=config.training.ot_gene_pert_retrieval_pretrain_magnitude_coeff,
        OT_GENE_PERT_RETRIEVAL_PRETRAIN_DE_RECONSTRUCTION_COEFF=config.training.ot_gene_pert_retrieval_pretrain_de_reconstruction_coeff,
        OT_GENE_PERT_RETRIEVAL_PRETRAIN_DE_DELTA_PEARSON_COEFF=config.training.ot_gene_pert_retrieval_pretrain_de_delta_pearson_coeff,
        OT_GENE_PERT_RETRIEVAL_PRETRAIN_RANK_CONSISTENCY_COEFF=config.training.ot_gene_pert_retrieval_pretrain_rank_consistency_coeff,
        OT_GENE_PERT_RETRIEVAL_PRETRAIN_RANK_CONSISTENCY_NUM_PAIRS=config.training.ot_gene_pert_retrieval_pretrain_rank_consistency_num_pairs,
        OT_GENE_PERT_RETRIEVAL_PRETRAIN_ONLY_EVAL=config.training.ot_gene_pert_retrieval_pretrain_only_eval,
        OT_GENE_PERT_SIGNED_OVERLAP_COEFF=config.training.ot_gene_pert_signed_overlap_coeff,
        OT_GENE_PERT_SIGNED_ORACLE_DISTRIBUTION_COEFF=config.training.ot_gene_pert_signed_oracle_distribution_coeff,
        OT_GENE_PERT_SIGNED_ORACLE_RATIO_COEFF=config.training.ot_gene_pert_signed_oracle_ratio_coeff,
        OT_GENE_PERT_SIGNED_NEGATIVE_PRETRAIN_EPOCHS=config.training.ot_gene_pert_signed_negative_pretrain_epochs,
        OT_GENE_PERT_SIGNED_NEGATIVE_PRETRAIN_LR=config.training.ot_gene_pert_signed_negative_pretrain_lr,
        OT_GENE_PERT_SIGNED_NEGATIVE_PRETRAIN_RANK_CONSISTENCY_COEFF=config.training.ot_gene_pert_signed_negative_pretrain_rank_consistency_coeff,
        OT_GENE_PERT_SIGNED_NEGATIVE_PRETRAIN_RANK_CONSISTENCY_NUM_PAIRS=config.training.ot_gene_pert_signed_negative_pretrain_rank_consistency_num_pairs,
        OT_GENE_PERT_SIGNED_NEGATIVE_ENTROPY_COEFF=config.training.ot_gene_pert_signed_negative_entropy_coeff,
        OT_GENE_PERT_SIGNED_NEGATIVE_DIAGNOSTIC_DUMP_PATH=config.training.ot_gene_pert_signed_negative_diagnostic_dump_path,
        OT_GENE_PERT_SIGNED_NEGATIVE_DIAGNOSTIC_ONLY=config.training.ot_gene_pert_signed_negative_diagnostic_only,
        OT_GENE_PERT_FINAL_DE_RECONSTRUCTION_COEFF=config.training.ot_gene_pert_final_de_reconstruction_coeff,
        OT_GENE_PERT_FINAL_DE_DELTA_PEARSON_COEFF=config.training.ot_gene_pert_final_de_delta_pearson_coeff,
        OT_GENE_PERT_METRIC_PRETRAIN_EPOCHS=config.training.ot_gene_pert_metric_pretrain_epochs,
        OT_GENE_PERT_METRIC_PRETRAIN_LR=config.training.ot_gene_pert_metric_pretrain_lr,
        OT_GENE_PERT_METRIC_PRETRAIN_RANKING_COEFF=config.training.ot_gene_pert_metric_pretrain_ranking_coeff,
        OT_GENE_PERT_METRIC_PRETRAIN_RANKING_MARGIN=config.training.ot_gene_pert_metric_pretrain_ranking_margin,
        OT_GENE_PERT_METRIC_PRETRAIN_RANKING_TOPK=config.training.ot_gene_pert_metric_pretrain_ranking_topk,
        OT_GENE_PERT_FREEZE_METRIC_AFTER_PRETRAIN=config.training.ot_gene_pert_freeze_metric_after_pretrain,
        OT_GENE_PERT_OD_RSR_PRETRAIN_EPOCHS=config.training.ot_gene_pert_od_rsr_pretrain_epochs,
        OT_GENE_PERT_OD_RSR_PRETRAIN_LR=config.training.ot_gene_pert_od_rsr_pretrain_lr,
        OT_GENE_PERT_OD_RSR_PRETRAIN_TEMPERATURE=config.training.ot_gene_pert_od_rsr_pretrain_temperature,
        OT_GENE_PERT_OD_RSR_FINAL_LOSS_COEFF=config.training.ot_gene_pert_od_rsr_final_loss_coeff,
        OT_GENE_PERT_OD_RSR_ORACLE_LAMBDA_K=config.training.ot_gene_pert_od_rsr_oracle_lambda_k,
        OT_GENE_PERT_OD_RSR_ORACLE_HUBER_WEIGHT=config.training.ot_gene_pert_od_rsr_oracle_huber_weight,
        OT_GENE_PERT_OD_RSR_ORACLE_CORRELATION_WEIGHT=config.training.ot_gene_pert_od_rsr_oracle_correlation_weight,
        OT_GENE_PERT_OD_RSR_ORACLE_MAGNITUDE_WEIGHT=config.training.ot_gene_pert_od_rsr_oracle_magnitude_weight,
        OT_GENE_PERT_OD_RSR_ORACLE_FIT_ITERATIONS=config.training.ot_gene_pert_od_rsr_oracle_fit_iterations,
        config_dict=config_dict,
    )
