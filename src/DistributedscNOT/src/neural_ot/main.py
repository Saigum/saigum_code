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
from typing import Any, Optional, Union

os.environ.setdefault("NUMBA_CACHE_DIR", "./numba_cache")
os.environ.setdefault("MPLCONFIGDIR", "./matplotlib")

import pickle
import numpy as np
import numba

_original_numba_njit = numba.njit


def _non_caching_njit(*args, **kwargs):
    kwargs["cache"] = False
    return _original_numba_njit(*args, **kwargs)


numba.njit = _non_caching_njit

import scanpy as sc
import torch
from ignite.engine import Engine
from ignite.metrics import MaximumMeanDiscrepancy
from geomloss import SamplesLoss
from torch.nn import functional as F
from torch.optim import Adam, AdamW
from tqdm import tqdm

from sklearn.model_selection import train_test_split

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


def parse_any_pert(p):
    return p.split('+')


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
    use_budgeted_pcnet: bool = False
    pcnet_edge_budget: Optional[int] = 32463

class DataConfig(BaseModel):
    h5ad_path: str
    grn_tsv_path: Optional[str] = None
    splits: dict = Field(default_factory=lambda: {"train": 0.8, "val": 0.1, "test": 0.1})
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
    USE_HVG:bool=False,
    # === data paths ===
    H5AD_PATH: str = H5AD_PATH,
    AE_WEIGHTS_PATH: str = AE_WEIGHTS_PATH,
    GRN_TSV_PATH: str = GRN_TSV_PATH,
    EMBEDDINGS_JSON_PATH: str = EMBEDDINGS_JSON_PATH,
    GO_ROOT_PATH: str = GO_ROOT_PATH,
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
    CONDITIONAL_POTENTIAL:bool=True,
    # === misc ===
    SEED: int = 0,
    WEIGHT_DECAY: float = 0.0,
    pert_embeddings_file: Optional[str] = None,
    freeze_pert_gradients: Optional[bool] = False,
    config_dict:Optional[dict]=None,
):
    """Train + validate + test your Weak OT transport model (single GPU)."""

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wandb_run = init_wandb_safely(
        project="weak-ot-genomics",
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
                pcnet_graph = load_pcnet_edge_index(
                    train_dataset.gene2num,
                    max_edges=(
                        config.model.pcnet_edge_budget
                        if config.model.use_budgeted_pcnet
                        else None
                    ),
                )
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
                else:
                    loss_transport = F.mse_loss(t_dist, y_dist)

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

                loss_T = (
                    loss_transport
                    + (LAMBDA_DIRECTIONALITY * loss_directionality)
                    + (LAMBDA_VAR_MATCHING * loss_var_matching)
                    + (LAMBDA_COV_MATCHING * loss_cov_matching)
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
            wandb_run.log({
                "train/loss_T": loss_T.item(),
                "train/loss_f": loss_f.item(),
                "train/loss_transport": loss_transport.item(),
                "train/loss_directionality": loss_directionality.item(),
                "train/loss_var_matching": loss_var_matching.item(),
                "train/loss_cov_matching": loss_cov_matching.item(),
                "train/loss_critic_drift": float(loss_drift.item()) if f is not None else 0.0,
                "epoch": epoch,
            })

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
        for perturbation_type in PertPredictions.keys():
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
            )
            psuedo_bulked_detlapearson_correlation_coefficient = PseudoBulkDeltaPearson(
                PertPredictions=PertPredictions,
                adata=val_eval_adata,
                idx2pert=idx2gene,
            )
            mean_wass2 = distribution_metrics["wass2_mean"]
            val_pcc = float(pseduo_bulked_pearson_correlation_coefficient["pcc_mean_gears"])
            val_delta_pcc = float(psuedo_bulked_detlapearson_correlation_coefficient["pcc_delta_mean"])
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
            val_delta_pcc = float("nan")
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
            "val/pseudo_bulked_delta_pcc": val_delta_pcc,
            "best_val_w2": best_val_w2,
        })

        torch.save(T.state_dict(), os.path.join(OUTPUT_DIR, f"transport_map_model_{epoch}_.pth"))

    # --------------------
    # TEST LOOP
    # --------------------
    if not RUN_TEST:
        print("Skipping test loop.")
        print("Done.")
        return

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
    for perturbation_type in PertPredictions.keys():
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
        )
        psuedo_bulked_detlapearson_correlation_coefficient = PseudoBulkDeltaPearson(
            PertPredictions=PertPredictions,
            adata=test_eval_adata,
            idx2pert=idx2gene,
        )
        mean_wass2 = distribution_metrics["wass2_mean"]
        curr_mse = float(ma_pseudo_bulked_mse["pertwide_mse"])
        curr_demse = float(ma_pseudo_bulked_mse["pertwide_demse"])
        test_pcc = pseduo_bulked_pearson_correlation_coefficient["pcc_mean_gears"]
        test_delta_pcc = psuedo_bulked_detlapearson_correlation_coefficient["pcc_delta_mean"]
        test_signflip = pseduo_bulked_flip_percentage["pertwide_flip_all"]
        test_signflip_de = pseduo_bulked_flip_percentage["pertwide_flip_de"]
    else:
        mean_wass2 = distribution_metrics["wass2_mean"]
        curr_mse = float(np.mean(val_mse_list)) if val_mse_list else float("inf")
        curr_demse = float(np.mean(val_demse_list)) if val_demse_list else float("inf")
        test_pcc = float("nan")
        test_delta_pcc = float("nan")
        test_signflip = float("nan")
        test_signflip_de = float("nan")

    wandb_run.log({
        "test/mse": curr_mse,
        "test/de_mse": curr_demse,
        "test/avg_pvalue": average_pvalue,
        "best_val_mse": best_val_mse,
        "test/pseudo_bulked_pcc": test_pcc,
        "test/pseudo_bulked_delta_pcc": test_delta_pcc,
        "test/signflip_percentage": test_signflip,
        "test/singflip_percentage_de": test_signflip_de,
        "test/wass2_dist": mean_wass2,
        "test/emd_dist": distribution_metrics["emd_mean"],
        "test/sinkhorn_dist": distribution_metrics["sinkhorn_mean"],
        "test/sliced_wasserstein_dist": distribution_metrics["sliced_wasserstein_mean"],
        "test/mmd": distribution_metrics["mmd_mean"],
        "test/wass2_distance": mean_wass2,
    })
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

    print("Done.")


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
        CONDITIONAL_POTENTIAL=config.model.conditional_potential,
        USE_FILM_POTENTIAL=config.model.use_film_potential,
        USE_HYPERNETWORK =config.model.use_hypernetwork,
        USE_PCNET=config.model.use_pcnet,
        USE_HVG=config.data.use_hvg,
        config_dict=config_dict,
    )
