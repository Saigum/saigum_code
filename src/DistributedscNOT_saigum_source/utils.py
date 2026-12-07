from ndex2 import cx2
import torch
import scanpy as sc
import numpy as np
import pandas as pd
from typing import Union, Optional
from torch_geometric.data import Data
from scipy.stats import median_abs_deviation
from sklearn.model_selection import train_test_split
from torch.optim import Adam
from torch import nn
from torch.utils.data import DataLoader 
from torch.nn import functional as F
from tqdm import tqdm
import numpy as np
from collections import Counter, defaultdict
from sklearn.neighbors import NearestNeighbors
from torch import Tensor
from collections import defaultdict
import json
from typing import Optional,Sequence
from geomloss import SamplesLoss
from sklearn.metrics.pairwise import pairwise_distances
import scipy
from ignite.engine import Engine
from ignite.metrics import MaximumMeanDiscrepancy
import matplotlib.pyplot as plt
import anndata as ad
import json
import ndex2
from ndex2.cx2 import RawCX2NetworkFactory
from torch_geometric.utils import to_undirected

## we will be using DnaBert2base model from HuggingFace
## https://huggingface.co/zhihan1996/DNABERT-2-117M
from transformers import AutoTokenizer, AutoModel
from scipy.stats import pearsonr
from datasets import PerturbationDataset
import networkx as nx
import ot as pot


# --- 1. Helper Functions & Dataset ---
def freeze(model):
    for parameters in model.parameters():
        parameters.requires_grad_(False)
def unfreeze(model):
    for parameters in model.parameters():
        parameters.requires_grad_(True)


## printing how huggingfac does it
def print_model_params(model):
    paramsize_dict = {}
    for name, param in model.named_parameters():
        paramsize_dict[name] = param.numel()
    total_params = sum(paramsize_dict.values())
    print("---------------- Model Parameters ----------------")
    print(f"Total Parameters: {total_params}")
    for name, size in paramsize_dict.items():
        print(f"{name}: {size}")
    print("--------------------------------------------------")

def perturbation_sign_flip(
        PredExpr:torch.Tensor,
        TrueExpr:torch.Tensor,
        ControlExpr:torch.Tensor):
    """ Computes the sign flip loss between predicted and true expression changes."""
    delta_pred = PredExpr - ControlExpr
    delta_true = TrueExpr - ControlExpr
    sign_flip = torch.sign(delta_pred) != torch.sign(delta_true)
    return sign_flip.float().mean()

## compute p-values for a batch of predicted samples against a reference sample set
def get_p_values_batch(sample_set, batch_samples):
    N = len(sample_set)
    
    nbrs = NearestNeighbors(n_neighbors=2).fit(sample_set)
    ref_distances, _ = nbrs.kneighbors(sample_set)
    ref_scores = ref_distances[:, 1]  # Take 2nd column (nearest non-self neighbor)
    batch_distances, _ = nbrs.kneighbors(batch_samples, n_neighbors=1)
    batch_scores = batch_distances.flatten()
    ## we find out the frequency of which a test sample is farther from its nearest neighbor
    ## than the reference samples are from theirs.

    is_stranger = ref_scores[None, :] >= batch_scores[:, None]
    n_stranger = np.sum(is_stranger, axis=1)
    p_values = (n_stranger + 1) / (N + 1)
    return p_values

def pValueSampleSet(sample_set: np.ndarray) -> np.ndarray:
    """Compute the conformal scores for each sample in the sample set via holdout. compares each sample to the rest of the set."""
    pvalues = np.zeros(shape=(len(sample_set),), dtype=np.float32)
    for i in range(len(sample_set)):
        test_sample = sample_set[i:i+1]
        rest_samples = np.concatenate([sample_set[:i], sample_set[i+1:]], axis=0)
        p_value = get_p_values_batch(rest_samples, test_sample)
        pvalues[i] = p_value[0]
    return pvalues

def logFoldChangeLoss(
        ControlSamples: torch.Tensor,
        PredSamples: torch.Tensor,
        TrueSamples: torch.Tensor,
        epsilon: float = 1e-6) -> torch.Tensor:
    pass


def perform_qc_log_data(adata, min_cells=3, min_genes=200):
    """
    QC filtering for data that is already log-transformed.
    We filter based on detection (non-zero values).
    """
    print(f"Original shape: {adata.shape}")
    
    # Filter Genes: Keep genes detected (non-zero) in at least 'min_cells'
    sc.pp.filter_genes(adata, min_cells=min_cells)
    
    # Filter Cells: Keep cells with at least 'min_genes' detected
    sc.pp.filter_cells(adata, min_genes=min_genes)
    
    print(f"Shape after filtering: {adata.shape}")
    return adata


def CollectPValues(
        PredDict:defaultdict,
        dataset:PerturbationDataset
        ) -> dict:
    pvalue_dict = {}
    for pertnum, preds in PredDict.items():
        sample_set = dataset.adata.X[dataset.pertnums != pertnum]
        if hasattr(sample_set, "toarray"):
            sample_set = sample_set.toarray()
        else:
            sample_set = sample_set.copy()
        pred_array = np.array([pred.numpy() for pred in preds])
        p_values = get_p_values_batch(sample_set, pred_array)
        pvalue_dict[pertnum] = p_values
    return pvalue_dict


def valid_de_gene_indices(de_idx, upper_bound: int) -> np.ndarray:
    indices = np.asarray(de_idx, dtype=np.int64).reshape(-1)
    return indices[(indices >= 0) & (indices < upper_bound)]


def dense_1d(x) -> np.ndarray:
    if hasattr(x, "toarray"):
        x = x.toarray()
    return np.asarray(x, dtype=np.float32).reshape(-1)


def dense_2d(x) -> np.ndarray:
    if hasattr(x, "toarray"):
        x = x.toarray()
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = x.reshape(1, -1)
    return x


def safe_pearsonr(x, y) -> float:
    x = dense_1d(x)
    y = dense_1d(y)
    if x.shape != y.shape or x.size == 0:
        return 0.0
    x = x - x.mean()
    y = y - y.mean()
    denom = np.linalg.norm(x) * np.linalg.norm(y)
    if not np.isfinite(denom) or denom <= 1e-12:
        return 0.0
    value = float(np.dot(x, y) / denom)
    if not np.isfinite(value):
        return 0.0
    return value


def single_gene_condition_label(adata: ad.AnnData, pert: str) -> str:
    """Return the obs label used for a single-gene perturbation.

    Norman's labels were normalized from ``GENE+ctrl`` to ``ctrl+GENE``, while
    other datasets keep ``GENE+ctrl``.  Evaluation must accept either spelling;
    otherwise every held-out condition is silently skipped.
    """
    conditions = adata.obs["condition"].astype(str)
    for candidate in (f"{pert}+ctrl", f"ctrl+{pert}"):
        if (conditions == candidate).any():
            return candidate
    return f"{pert}+ctrl"


def _ground_truth_matrix(
    adata: ad.AnnData,
    condition: str,
    *,
    use_latent: bool = False,
    latent_key: str = "X_enc",
) -> Optional[np.ndarray]:
    condition_mask = np.asarray(adata.obs["condition"] == condition)
    if not np.any(condition_mask):
        return None

    if use_latent:
        if latent_key not in adata.obsm:
            return None
        return dense_2d(adata.obsm[latent_key][condition_mask])

    return dense_2d(adata[condition_mask].X)


def _prediction_matrix(pred_pert_samples) -> np.ndarray:
    if isinstance(pred_pert_samples, torch.Tensor):
        pred_matrix = pred_pert_samples.detach().cpu().numpy()
    else:
        pred_matrix = torch.stack(pred_pert_samples).detach().cpu().numpy()
    return dense_2d(pred_matrix)


def _iter_prediction_targets(
    PertPredictions: dict,
    adata: ad.AnnData,
    idx2pert: dict,
    *,
    use_latent: bool = False,
    latent_key: str = "X_enc",
):
    for pertnum, pred_pert_samples in PertPredictions.items():
        pert = idx2pert[pertnum]
        condition = single_gene_condition_label(adata, pert)
        gt_matrix = _ground_truth_matrix(
            adata,
            condition,
            use_latent=use_latent,
            latent_key=latent_key,
        )
        if gt_matrix is None:
            continue

        pred_matrix = _prediction_matrix(pred_pert_samples)
        if pred_matrix.ndim != 2 or gt_matrix.ndim != 2:
            continue
        if pred_matrix.shape[0] == 0 or gt_matrix.shape[0] == 0:
            continue
        if pred_matrix.shape[1] != gt_matrix.shape[1]:
            continue

        yield pert, pred_matrix, gt_matrix


def _standardize_ot_matrices(
    pred_matrix: np.ndarray,
    gt_matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    pred_matrix = np.nan_to_num(pred_matrix.astype(np.float32), nan=0.0, posinf=1e4, neginf=-1e4)
    gt_matrix = np.nan_to_num(gt_matrix.astype(np.float32), nan=0.0, posinf=1e4, neginf=-1e4)
    pooled = np.concatenate([pred_matrix, gt_matrix], axis=0)
    center = pooled.mean(axis=0, keepdims=True)
    scale = pooled.std(axis=0, keepdims=True)
    scale = np.clip(scale, 1e-4, None)
    pred_matrix = np.clip((pred_matrix - center) / scale, -20.0, 20.0)
    gt_matrix = np.clip((gt_matrix - center) / scale, -20.0, 20.0)
    return pred_matrix, gt_matrix




def PseudoBulkMSELoss(
    PertPredictions: dict,
    adata: ad.AnnData,
    Pert2De: dict,
    idx2pert:dict,
    log_space: bool = False,
    
):
    """
    Computes Pseudo-bulk MSE between predicted and ground truth cells.
    Handles N_pred != N_real by normalizing to probability distributions.
    """
    
    pseduo_bulked = {}
    metrics = []      # changed to list for easier averaging
    deg_metrics = [] 
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for pertnum, pred_pert_samples in PertPredictions.items():
        pert  = idx2pert[pertnum]
        condition = single_gene_condition_label(adata, pert)        
        if condition not in adata.obs["condition"].values:
            print(f"Warning: Condition {condition} not found in adata.")
            continue            
        gt_matrix = adata[adata.obs["condition"] == condition].X
        gt_sum_np = np.array(gt_matrix.sum(axis=0)).flatten() # Flatten to 1D        
        pseudo_bulk_true = torch.tensor(gt_sum_np, device=device, dtype=torch.float32)
        # print(pred_pert_samples) 
        if not isinstance(pred_pert_samples, torch.Tensor):
            pred_pert_samples = torch.stack(pred_pert_samples).to(device)
        pseudo_bulk_pred = torch.sum(pred_pert_samples, dim=0)
        prob_true = pseudo_bulk_true / (torch.sum(pseudo_bulk_true) + 1e-8)
        prob_pred = pseudo_bulk_pred / (torch.sum(pseudo_bulk_pred) + 1e-8)
        if log_space:
            # MSE in Log space handles the high dynamic range of gene expression better
            loss_all = F.mse_loss(torch.log1p(prob_pred * 1e4), torch.log1p(prob_true * 1e4))
        else:
            loss_all = F.mse_loss(prob_pred, prob_true)
        metrics.append(loss_all.item())

        if pertnum in Pert2De:
            de_idx = valid_de_gene_indices(Pert2De[pertnum], prob_pred.shape[0])
            if len(de_idx) > 0:
                if log_space:
                    loss_deg = F.mse_loss(
                        torch.log1p(prob_pred[de_idx] * 1e4), 
                        torch.log1p(prob_true[de_idx] * 1e4)
                    )
                else:
                    loss_deg = F.mse_loss(prob_pred[de_idx], prob_true[de_idx])
                
                deg_metrics.append(loss_deg.item())
        pseduo_bulked[pert] = {
            "pred": pseudo_bulk_pred.detach().cpu().numpy(), 
            "true": pseudo_bulk_true.detach().cpu().numpy()
        }
    pertwide_mse = np.mean(metrics) if metrics else 0.0
    pertwide_demse = np.mean(deg_metrics) if deg_metrics else 0.0

    print(f"Average PseudoBulked MSE: {pertwide_mse:.6f}")
    print(f"Average PseudoBulked MSE on DE genes: {pertwide_demse:.6f}")

    output = {
        "pseudo_bulked": pseduo_bulked,
        "metrics": metrics,
        "deg_metrics": deg_metrics,
        "pertwide_mse": pertwide_mse,
        "pertwide_demse": pertwide_demse,
    }
    return output

def MeanAggregatedPseduoBulkMSE(
    PertPredictions: dict,
    adata: ad.AnnData,
    Pert2De: dict,
    idx2pert: dict
):
    """
    Computes Mean-based Pseudo-bulk MSE to match GEARS/CPA benchmarks.
    ASSUMPTION: adata.X and PertPredictions are already Log-Normalized!
    """
    
    pseduo_bulked = {}
    metrics = []
    deg_metrics = [] 
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for pertnum, pred_pert_samples in PertPredictions.items():
        pert = idx2pert[pertnum]
        condition = single_gene_condition_label(adata, pert)
        if condition not in adata.obs["condition"].values:
            continue
            
        # 1. Get Ground Truth
        # GEARS takes the MEAN across cells (axis=0), not the SUM
        gt_matrix = adata[adata.obs["condition"] == condition].X
        
        # Note: If your adata.X is sparse, .mean() works but returns a matrix
        gt_mean_np = np.array(gt_matrix.mean(axis=0)).flatten()
        pseudo_bulk_true = torch.tensor(gt_mean_np, device=device, dtype=torch.float32)

        # 2. Process Predictions
        if not isinstance(pred_pert_samples, torch.Tensor):
            pred_pert_samples = torch.stack(pred_pert_samples).to(device)
        
        # Take MEAN across cells (dim=0)
        pseudo_bulk_pred = torch.mean(pred_pert_samples, dim=0)

        # 3. Calculate MSE directly on these means
        # No probability normalization needed if inputs are Log-Normed counts
        loss_all = F.mse_loss(pseudo_bulk_pred, pseudo_bulk_true)
        metrics.append(loss_all.item())

        # 4. DE Genes Metric
        if pertnum in Pert2De:
            de_idx = valid_de_gene_indices(Pert2De[pertnum], pseudo_bulk_pred.shape[0])
            if len(de_idx) > 0:
                loss_deg = F.mse_loss(pseudo_bulk_pred[de_idx], pseudo_bulk_true[de_idx])
                deg_metrics.append(loss_deg.item())

        pseduo_bulked[pert] = {
            "pred": pseudo_bulk_pred.detach().cpu().numpy(), 
            "true": pseudo_bulk_true.detach().cpu().numpy()
        }

    pertwide_mse = np.mean(metrics) if metrics else 0.0
    pertwide_demse = np.mean(deg_metrics) if deg_metrics else 0.0

    print(f"Average PseudoBulked MSE: {pertwide_mse:.4f}")
    print(f"Average PseudoBulked MSE on DE genes: {pertwide_demse:.4f}")

    return {
        "pertwide_mse": pertwide_mse,
        "pertwide_demse": pertwide_demse,
        "pseudo_bulked": pseduo_bulked
    }
def PseudoBulkSignFlipPercentage(
    PertPredictions: dict,
    adata: ad.AnnData,
    Pert2De: dict,
    idx2pert: dict
):
    """
    Computes the percentage of genes where the Predicted LFC direction 
    (relative to Control) disagrees with the True LFC direction.
    
    Returns:
        float: Fraction of sign flips (0.0 to 1.0). Lower is better.
    """
    
    metrics_flip_all = []
    metrics_flip_de = []
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Get Control Baseline Mean
    # Ensure we use the control condition strictly
    if "ctrl" not in adata.obs["condition"].values:
         print("Error: 'ctrl' condition not found in adata.obs['condition']")
         return {}
         
    ctrl_matrix = adata[adata.obs["condition"] == "ctrl"].X
    ctrl_mean_np = np.array(ctrl_matrix.mean(axis=0)).flatten()
    ctrl_tensor = torch.tensor(ctrl_mean_np, device=device, dtype=torch.float32)

    for pertnum, pred_pert_samples in PertPredictions.items():
        pert = idx2pert[pertnum]
        condition = single_gene_condition_label(adata, pert)
        
        if condition not in adata.obs["condition"].values:
            continue

        # 2. Get Ground Truth Mean
        gt_matrix = adata[adata.obs["condition"] == condition].X
        gt_mean_np = np.array(gt_matrix.mean(axis=0)).flatten()
        pseudo_bulk_true = torch.tensor(gt_mean_np, device=device, dtype=torch.float32)

        # 3. Get Prediction Mean
        if not isinstance(pred_pert_samples, torch.Tensor):
            pred_pert_samples = torch.stack(pred_pert_samples).to(device)
        pseudo_bulk_pred = torch.mean(pred_pert_samples, dim=0)

        # 4. Calculate Deltas (Pseudo-LogFoldChange)
        true_diff = pseudo_bulk_true - ctrl_tensor
        pred_diff = pseudo_bulk_pred - ctrl_tensor

        # 5. Calculate Sign Flips
        # torch.sign returns -1, 0, or 1.
        # A flip is when the signs are NOT equal.
        # (e.g. True=+1, Pred=-1) -> Flip
        # (e.g. True=+1, Pred=0)  -> Flip (Failed to capture direction)
        
        sign_flip_mask = (torch.sign(true_diff) != torch.sign(pred_diff)).float()
        
        # Global Flip Rate for this perturbation
        metrics_flip_all.append(torch.mean(sign_flip_mask).item())

        # DE Gene Flip Rate
        if pertnum in Pert2De:
            de_idx = valid_de_gene_indices(Pert2De[pertnum], sign_flip_mask.shape[0])
            if len(de_idx) > 0:
                de_flip_mask = sign_flip_mask[de_idx]
                metrics_flip_de.append(torch.mean(de_flip_mask).item())

    pertwide_flip_all = np.mean(metrics_flip_all) if metrics_flip_all else 0.0
    pertwide_flip_de = np.mean(metrics_flip_de) if metrics_flip_de else 0.0

    print(f"Average Sign Flip % (All Genes): {pertwide_flip_all * 100:.2f}%")
    print(f"Average Sign Flip % (DE Genes):  {pertwide_flip_de * 100:.2f}%")

    return {
        "pertwide_flip_all": pertwide_flip_all,
        "pertwide_flip_de": pertwide_flip_de,
        "metrics_flip_all": metrics_flip_all,
        "metrics_flip_de": metrics_flip_de
    }

def PseudoBulkDeltaPearson(
    PertPredictions: dict,
    adata: ad.AnnData,
    idx2pert: dict,
    Pert2De: Optional[dict] = None,
):
    """
    Computes Pearson Correlation on the DELTAS (Log Fold Changes) relative to Control.
    Delta = Perturbed_PseudoBulk - Control_PseudoBulk
    This isolates the 'effect' of the perturbation from the baseline expression.
    
    Provides two metrics:
    1. Mean-based (GEARS): LFC calculated from averaged Log-normalized expression.
    2. Sum-based (Trad): LFC calculated from Log(Probabilities) of summed counts.
    """
    metrics_delta_mean = []
    metrics_delta_sum = []
    metrics_delta_mean_de = []
    metrics_delta_sum_de = []
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Get Control Baselines
    if "ctrl" not in adata.obs["condition"].values:
         print("Error: 'ctrl' condition not found in adata.obs['condition']")
         return {}
    
    # --- Control Baseline: Mean-based (GEARS) ---
    ctrl_matrix = adata[adata.obs["condition"] == "ctrl"].X
    ctrl_mean_np = np.array(ctrl_matrix.mean(axis=0)).flatten()
    ctrl_mean_t = torch.tensor(ctrl_mean_np, device=device, dtype=torch.float32)

    # --- Control Baseline: Sum-based (Trad) ---
    ctrl_sum_np = np.array(ctrl_matrix.sum(axis=0)).flatten()
    ctrl_sum_t = torch.tensor(ctrl_sum_np, device=device, dtype=torch.float32)
    ctrl_prob = ctrl_sum_t / (torch.sum(ctrl_sum_t) + 1e-8)
    ctrl_log_prob = torch.log1p(ctrl_prob * 1e4)

    for pertnum, pred_pert_samples in PertPredictions.items():
        pert = idx2pert[pertnum]
        condition = single_gene_condition_label(adata, pert)
        
        if condition not in adata.obs["condition"].values:
            continue

        # --- Helper: Pearson 1D ---
        # ===============================================
        # METHOD A: Mean-Based Delta (GEARS Style)
        # ===============================================
        gt_matrix = adata[adata.obs["condition"] == condition].X
        
        # Ground Truth Mean
        gt_mean_np = np.array(gt_matrix.mean(axis=0)).flatten()
        gt_mean_t = torch.tensor(gt_mean_np, device=device, dtype=torch.float32)

        # Prediction Mean
        if not isinstance(pred_pert_samples, torch.Tensor):
            pred_pert_samples = torch.stack(pred_pert_samples).to(device)
        pred_mean_t = torch.mean(pred_pert_samples, dim=0)
        
        # Deltas
        gt_delta_mean = gt_mean_t - ctrl_mean_t
        pred_delta_mean = pred_mean_t - ctrl_mean_t

        metrics_delta_mean.append(safe_pearsonr(gt_delta_mean.cpu().numpy(), pred_delta_mean.cpu().numpy()))
        if Pert2De is not None and pertnum in Pert2De:
            de_idx = valid_de_gene_indices(Pert2De[pertnum], gt_delta_mean.shape[0])
            if len(de_idx) > 0:
                metrics_delta_mean_de.append(
                    safe_pearsonr(
                        gt_delta_mean[de_idx].cpu().numpy(),
                        pred_delta_mean[de_idx].cpu().numpy(),
                    )
                )

        # ===============================================
        # METHOD B: Sum-Based Delta (Trad Style)
        # ===============================================
        # Ground Truth Sum
        gt_sum_np = np.array(gt_matrix.sum(axis=0)).flatten()
        gt_sum_t = torch.tensor(gt_sum_np, device=device, dtype=torch.float32)
        
        # Prediction Sum
        pred_sum_t = torch.sum(pred_pert_samples, dim=0)

        # Normalize to Probability -> Log
        gt_prob = gt_sum_t / (torch.sum(gt_sum_t) + 1e-8)
        gt_log_prob = torch.log1p(gt_prob * 1e4)

        pred_prob = pred_sum_t / (torch.sum(pred_sum_t) + 1e-8)
        pred_log_prob = torch.log1p(pred_prob * 1e4)

        # Deltas
        gt_delta_sum = gt_log_prob - ctrl_log_prob
        pred_delta_sum = pred_log_prob - ctrl_log_prob
        
        metrics_delta_sum.append(safe_pearsonr(gt_delta_sum.cpu().numpy(), pred_delta_sum.cpu().numpy()))
        if Pert2De is not None and pertnum in Pert2De:
            de_idx = valid_de_gene_indices(Pert2De[pertnum], gt_delta_sum.shape[0])
            if len(de_idx) > 0:
                metrics_delta_sum_de.append(
                    safe_pearsonr(
                        gt_delta_sum[de_idx].cpu().numpy(),
                        pred_delta_sum[de_idx].cpu().numpy(),
                    )
                )

    avg_delta_mean = np.mean(metrics_delta_mean) if metrics_delta_mean else 0.0
    avg_delta_sum = np.mean(metrics_delta_sum) if metrics_delta_sum else 0.0
    avg_delta_mean_de = np.mean(metrics_delta_mean_de) if metrics_delta_mean_de else 0.0
    avg_delta_sum_de = np.mean(metrics_delta_sum_de) if metrics_delta_sum_de else 0.0
    
    print(f"Avg Delta PCC (Mean-based / GEARS): {avg_delta_mean:.4f}")
    print(f"Avg Delta PCC (Sum-based / Trad):   {avg_delta_sum:.4f}")
    if Pert2De is not None:
        print(f"Avg Delta PCC (Mean-based / DE):    {avg_delta_mean_de:.4f}")
        print(f"Avg Delta PCC (Sum-based / DE):     {avg_delta_sum_de:.4f}")
    
    return {
        "pcc_delta_mean": avg_delta_mean,
        "pcc_delta_sum": avg_delta_sum,
        "pcc_delta_mean_de": avg_delta_mean_de,
        "pcc_delta_sum_de": avg_delta_sum_de,
        "metrics_delta_mean": metrics_delta_mean,
        "metrics_delta_sum": metrics_delta_sum
    }

def PseudoBulkPearson(
    PertPredictions: dict,
    adata: ad.AnnData,
    idx2pert: dict,
    Pert2De: Optional[dict] = None,
):
    """
    Computes Pearson Correlation using two distinct Pseudo-bulk methods:
    1. Sum/Prob (Trad): Sum cells -> Normalize to Prob -> Log -> Pearson
    2. Mean (GEARS): Mean of Log-normalized cells -> Pearson
    """
    metrics_sum_prob = []
    metrics_mean_gears = []
    metrics_sum_prob_de = []
    metrics_mean_gears_de = []
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    for pertnum, pred_pert_samples in PertPredictions.items():
        pert = idx2pert[pertnum]
        condition = single_gene_condition_label(adata, pert)
        
        if condition not in adata.obs["condition"].values:
            continue

        # # --- Helper: Pearson 1D ---
        # def pearson_1d(x, y):
        #     vx = x - torch.mean(x)
        #     vy = y - torch.mean(y)
        #     cost = torch.sum(vx * vy) / (torch.sqrt(torch.sum(vx ** 2)) * torch.sqrt(torch.sum(vy ** 2)) + 1e-8)
        #     return cost.item()

        # ---------------------------------------------------
        # METHOD A: Mean-Based (GEARS Style)
        # ---------------------------------------------------
        # Ground Truth
        gt_matrix = adata[adata.obs["condition"] == condition].X
        gt_mean_np = np.array(gt_matrix.mean(axis=0)).flatten()
        gt_mean_t = torch.tensor(gt_mean_np, device=device, dtype=torch.float32)
        
        # Prediction
        if not isinstance(pred_pert_samples, torch.Tensor):
            pred_pert_samples = torch.stack(pred_pert_samples).to(device)
        pred_mean_t = torch.mean(pred_pert_samples, dim=0)
        metrics_mean_gears.append(safe_pearsonr(gt_mean_t.cpu().numpy(), pred_mean_t.cpu().numpy()))
        if Pert2De is not None and pertnum in Pert2De:
            de_idx = valid_de_gene_indices(Pert2De[pertnum], gt_mean_t.shape[0])
            if len(de_idx) > 0:
                metrics_mean_gears_de.append(
                    safe_pearsonr(
                        gt_mean_t[de_idx].cpu().numpy(),
                        pred_mean_t[de_idx].cpu().numpy(),
                    )
                )
        # ---------------------------------------------------
        # METHOD B: Sum/Prob Based (Traditional)
        # ---------------------------------------------------
        # Ground Truth (Sum)
        gt_sum_np = np.array(gt_matrix.sum(axis=0)).flatten()
        gt_sum_t = torch.tensor(gt_sum_np, device=device, dtype=torch.float32)
        
        # Prediction (Sum)
        pred_sum_t = torch.sum(pred_pert_samples, dim=0)
        
        # Normalize to Probability
        gt_prob = gt_sum_t / (torch.sum(gt_sum_t) + 1e-8)
        pred_prob = pred_sum_t / (torch.sum(pred_sum_t) + 1e-8)
        
        # Log Transform (Critical for Pearson on probabilities)
        # We multiply by 1e4 (CPM-like) to give the log function decent magnitude
        gt_log_prob = torch.log1p(gt_prob * 1e4)
        pred_log_prob = torch.log1p(pred_prob * 1e4)
        
        # metrics_sum_prob.append(pearson_1d(gt_log_prob, pred_log_prob))
        metrics_sum_prob.append(safe_pearsonr(gt_log_prob.cpu().numpy(), pred_log_prob.cpu().numpy()))
        if Pert2De is not None and pertnum in Pert2De:
            de_idx = valid_de_gene_indices(Pert2De[pertnum], gt_log_prob.shape[0])
            if len(de_idx) > 0:
                metrics_sum_prob_de.append(
                    safe_pearsonr(
                        gt_log_prob[de_idx].cpu().numpy(),
                        pred_log_prob[de_idx].cpu().numpy(),
                    )
                )


    avg_mean = np.mean(metrics_mean_gears) if metrics_mean_gears else 0.0
    avg_sum = np.mean(metrics_sum_prob) if metrics_sum_prob else 0.0
    avg_mean_de = np.mean(metrics_mean_gears_de) if metrics_mean_gears_de else 0.0
    avg_sum_de = np.mean(metrics_sum_prob_de) if metrics_sum_prob_de else 0.0

    print(f"Avg PCC (Mean-based / GEARS): {avg_mean:.4f}")
    print(f"Avg PCC (Sum-based / Trad):   {avg_sum:.4f}")
    if Pert2De is not None:
        print(f"Avg PCC (Mean-based / DE):    {avg_mean_de:.4f}")
        print(f"Avg PCC (Sum-based / DE):     {avg_sum_de:.4f}")
    
    return {
        "pcc_mean_gears": avg_mean,
        "pcc_sum_prob": avg_sum,
        "pcc_mean_gears_de": avg_mean_de,
        "pcc_sum_prob_de": avg_sum_de,
        "metrics_mean_gears": metrics_mean_gears,
        "metrics_sum_prob": metrics_sum_prob
    }
    
## returns 
def load_nw_from_tsv(file_path,threshold=0.0):
    df = pd.read_csv(file_path, sep='\t', header=None, names=['source', 'target', 'weight'])
    if threshold > 0.0:
        df = df[df['weight'] >= threshold]
    G = nx.from_pandas_edgelist(df, 'source', 'target', ['weight'], create_using=nx.DiGraph())
    return G

def return_edge_index_from_nx(G:nx.DiGraph, gene2num:dict) -> torch.Tensor:
    edges = list(G.edges())
    edge_index = []
    for src, tgt in edges:
        if src in gene2num and tgt in gene2num:
            edge_index.append([gene2num[src], gene2num[tgt]])
    edge_index_tensor = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
    return edge_index_tensor
    
## Wasserstein-2 distance
def wass2(
    p,
    q,
    eigenvals=None,
    weights1=None,
    weights2=None,
    return_matrix=False,
    metric="sqeuclidean",
):
    p = p.toarray() if scipy.sparse.isspmatrix(p) else p
    q = q.toarray() if scipy.sparse.isspmatrix(q) else q
    if eigenvals is not None:
        p = p.dot(eigenvals)
        q = q.dot(eigenvals)
    if weights1 is None:
        p_weights = np.ones(len(p)) / len(p)
    else:
        weights1 = weights1.astype("float64")
        p_weights = weights1 / weights1.sum()

    if weights2 is None:
        q_weights = np.ones(len(q)) / len(q)


    else:
        weights2 = weights2.astype("float64")
        q_weights = weights2 / weights2.sum()
    
    ## the samples in both distributions are used to compute the distance matrix
    ## its all pairs distances though
    ## the initial amounts and capacities are the vectors [1/N] N-long, 
    pairwise_dist = np.ascontiguousarray(
        pairwise_distances(p, Y=q, metric=metric, n_jobs=-1)
    )

    ## emd2
    result = pot.emd2(
        p_weights, q_weights, pairwise_dist, numItermax=1e7, return_matrix=return_matrix
    )
    if return_matrix:
        square_emd, log_dict = result
        return np.sqrt(square_emd), log_dict
    else:
        return np.sqrt(result)
    


def Wass2AllPredictions(
    PertPredictions: dict,
    adata: ad.AnnData,
    idx2pert: dict,
    eigenvals: np.ndarray = None,
    metric: str = "sqeuclidean",
    use_latent: bool = False,
    latent_key: str = "X_enc",
):
    """
    Computes the Wasserstein-2 distance between predicted and ground truth cell distributions
    for each perturbation in PertPredictions.
    """
    wass2_metrics = []
    
    for _, pred_matrix, gt_matrix in _iter_prediction_targets(
        PertPredictions,
        adata,
        idx2pert,
        use_latent=use_latent,
        latent_key=latent_key,
    ):

        if eigenvals is not None:
            gt_matrix = gt_matrix.dot(eigenvals)
            pred_matrix = pred_matrix.dot(eigenvals)

        M = pairwise_distances(pred_matrix, gt_matrix, metric=metric, n_jobs=-1)

        n_pred = pred_matrix.shape[0]
        n_gt = gt_matrix.shape[0]
        if n_pred == 0 or n_gt == 0:
            continue
        w_pred = np.ones(n_pred) / n_pred
        w_gt = np.ones(n_gt) / n_gt

        try:
            square_emd = pot.emd2(w_pred, w_gt, M, numItermax=1000000)
            dist = np.sqrt(square_emd)
            wass2_metrics.append(dist)
        except Exception as e:
            print(f"Convergence failed for {condition}: {e}")
            continue

    avg_wass2 = np.mean(wass2_metrics) if wass2_metrics else 0.0
    print(f"Avg Wasserstein-2 Distance: {avg_wass2:.4f}")

    return {
        "wass2_mean": avg_wass2,
        "wass2_per_pert": wass2_metrics
    }


xWass2AllPredictions = Wass2AllPredictions


def ExactEarthMoversDistanceAllPredictions(
    PertPredictions: dict,
    adata: ad.AnnData,
    idx2pert: dict,
    metric: str = "euclidean",
    use_latent: bool = False,
    latent_key: str = "X_enc",
):
    emd_metrics = []

    for _, pred_matrix, gt_matrix in _iter_prediction_targets(
        PertPredictions,
        adata,
        idx2pert,
        use_latent=use_latent,
        latent_key=latent_key,
    ):
        M = pairwise_distances(pred_matrix, gt_matrix, metric=metric, n_jobs=-1)
        n_pred = pred_matrix.shape[0]
        n_gt = gt_matrix.shape[0]
        w_pred = np.ones(n_pred, dtype=np.float64) / max(1, n_pred)
        w_gt = np.ones(n_gt, dtype=np.float64) / max(1, n_gt)

        try:
            emd_cost = pot.emd2(w_pred, w_gt, M, numItermax=1000000)
            if np.isfinite(emd_cost):
                emd_metrics.append(float(emd_cost))
        except Exception as exc:
            print(f"Exact EMD failed: {exc}")
            continue

    mean_emd = float(np.mean(emd_metrics)) if emd_metrics else 0.0
    print(f"Avg Exact EMD ({metric}): {mean_emd:.4f}")
    return {
        "emd_mean": mean_emd,
        "emd_per_pert": emd_metrics,
    }


def SinkhornAllPredictions(
    PertPredictions: dict,
    adata: ad.AnnData,
    idx2pert: dict,
    reg: float = 1.0,
    metric: str = "sqeuclidean",
    use_latent: bool = False,
    latent_key: str = "X_enc",
):
    sinkhorn_metrics = []

    for _, pred_matrix, gt_matrix in _iter_prediction_targets(
        PertPredictions,
        adata,
        idx2pert,
        use_latent=use_latent,
        latent_key=latent_key,
    ):
        pred_matrix, gt_matrix = _standardize_ot_matrices(pred_matrix, gt_matrix)
        M = pairwise_distances(pred_matrix, gt_matrix, metric=metric, n_jobs=-1)
        n_pred = pred_matrix.shape[0]
        n_gt = gt_matrix.shape[0]
        w_pred = np.ones(n_pred, dtype=np.float64) / max(1, n_pred)
        w_gt = np.ones(n_gt, dtype=np.float64) / max(1, n_gt)
        try:
            sinkhorn_cost = pot.sinkhorn2(
                w_pred,
                w_gt,
                M,
                reg=reg,
                numIterMax=5000,
                stopThr=1e-7,
                method="sinkhorn_log",
                warn=False,
            )
            sinkhorn_value = float(sinkhorn_cost)
            if np.isfinite(sinkhorn_value):
                sinkhorn_metrics.append(sinkhorn_value)
        except Exception as exc:
            print(f"Sinkhorn evaluation failed: {exc}")
            continue

    mean_sinkhorn = float(np.mean(sinkhorn_metrics)) if sinkhorn_metrics else 0.0
    print(f"Avg Sinkhorn OT: {mean_sinkhorn:.4f}")
    return {
        "sinkhorn_mean": mean_sinkhorn,
        "sinkhorn_per_pert": sinkhorn_metrics,
    }


def SlicedWassersteinAllPredictions(
    PertPredictions: dict,
    adata: ad.AnnData,
    idx2pert: dict,
    n_projections: int = 50,
    seed: int = 0,
    use_latent: bool = False,
    latent_key: str = "X_enc",
):
    sw_metrics = []

    for _, pred_matrix, gt_matrix in _iter_prediction_targets(
        PertPredictions,
        adata,
        idx2pert,
        use_latent=use_latent,
        latent_key=latent_key,
    ):
        pred_t = torch.from_numpy(pred_matrix)
        gt_t = torch.from_numpy(gt_matrix)
        try:
            sw_cost = pot.sliced_wasserstein_distance(
                pred_t,
                gt_t,
                n_projections=n_projections,
                seed=seed,
            )
            sw_value = float(sw_cost.detach().cpu().item())
            if np.isfinite(sw_value):
                sw_metrics.append(sw_value)
        except Exception as exc:
            print(f"Sliced Wasserstein evaluation failed: {exc}")
            continue

    mean_sw = float(np.mean(sw_metrics)) if sw_metrics else 0.0
    print(f"Avg Sliced Wasserstein: {mean_sw:.4f}")
    return {
        "sliced_wasserstein_mean": mean_sw,
        "sliced_wasserstein_per_pert": sw_metrics,
    }


def MMDAllPredictions(
    PertPredictions: dict,
    adata: ad.AnnData,
    idx2pert: dict,
    var: float = 1.0,
    seed: int = 0,
    use_latent: bool = False,
    latent_key: str = "X_enc",
):
    mmd_metrics = []
    rng = np.random.default_rng(seed)

    for _, pred_matrix, gt_matrix in _iter_prediction_targets(
        PertPredictions,
        adata,
        idx2pert,
        use_latent=use_latent,
        latent_key=latent_key,
    ):
        min_n = min(pred_matrix.shape[0], gt_matrix.shape[0])
        if min_n < 2:
            continue

        pred_idx = np.arange(pred_matrix.shape[0]) if pred_matrix.shape[0] == min_n else rng.choice(pred_matrix.shape[0], size=min_n, replace=False)
        gt_idx = np.arange(gt_matrix.shape[0]) if gt_matrix.shape[0] == min_n else rng.choice(gt_matrix.shape[0], size=min_n, replace=False)
        pred_t = torch.from_numpy(pred_matrix[pred_idx]).float()
        gt_t = torch.from_numpy(gt_matrix[gt_idx]).float()

        engine = Engine(lambda engine, batch: batch)
        metric = MaximumMeanDiscrepancy(var=var)
        metric.attach(engine, "mmd")
        try:
            state = engine.run([(pred_t, gt_t)], max_epochs=1)
            mmd_value = float(state.metrics["mmd"])
            if np.isfinite(mmd_value):
                mmd_metrics.append(mmd_value)
        except Exception as exc:
            print(f"MMD evaluation failed: {exc}")
            continue

    mean_mmd = float(np.mean(mmd_metrics)) if mmd_metrics else 0.0
    print(f"Avg MMD: {mean_mmd:.4f}")
    return {
        "mmd_mean": mean_mmd,
        "mmd_per_pert": mmd_metrics,
    }

def pseudobulk_mse(
    predicted_perturbed:torch.Tensor,
    true_perturbed:torch.Tensor,
    deg_indices:Optional[list]=None)->torch.float32:
    ## x and y need not be the same number, but need to be of the same perturbation.
    ## assuming NSamples,Ngenes
    return F.mse_loss(predicted_perturbed.mean(dim = 0).view(-1,1), true_perturbed.mean(dim=0).view(-1,1))    

def entropic_pseudobulkmse(
    predicted_perturbed:torch.Tensor,
    true_perturbed:torch.Tensor,
    deg_indices:Optional[list]=None)->torch.float32:
    
    mean_matching = pseudobulk_mse(predicted_perturbed,true_perturbed,deg_indices)
    
    pass


def _budget_pcnet_edges(
    src_list: list[int],
    dst_list: list[int],
    max_edges: int | None,
) -> tuple[list[int], list[int]]:
    if max_edges is None or len(src_list) <= max_edges:
        return src_list, dst_list

    unique_edges = []
    seen = set()
    for src, dst in zip(src_list, dst_list):
        edge = (src, dst) if src < dst else (dst, src)
        if edge[0] == edge[1] or edge in seen:
            continue
        seen.add(edge)
        unique_edges.append(edge)

    if len(unique_edges) <= max_edges:
        return [s for s, _ in unique_edges], [d for _, d in unique_edges]

    degrees = Counter()
    for src, dst in unique_edges:
        degrees[src] += 1
        degrees[dst] += 1

    ranked_edges = sorted(
        unique_edges,
        key=lambda edge: (
            -(degrees[edge[0]] + degrees[edge[1]]),
            -max(degrees[edge[0]], degrees[edge[1]]),
            edge[0],
            edge[1],
        ),
    )

    selected = []
    selected_set = set()
    covered_nodes = set()

    for edge in ranked_edges:
        src, dst = edge
        if src not in covered_nodes or dst not in covered_nodes:
            selected.append(edge)
            selected_set.add(edge)
            covered_nodes.add(src)
            covered_nodes.add(dst)
            if len(selected) >= max_edges:
                break

    if len(selected) < max_edges:
        for edge in ranked_edges:
            if edge in selected_set:
                continue
            selected.append(edge)
            if len(selected) >= max_edges:
                break

    budgeted_src = [src for src, _ in selected]
    budgeted_dst = [dst for _, dst in selected]
    return budgeted_src, budgeted_dst


def load_pcnet_edge_index(gene_to_idx: dict, max_edges: int | None = 32463) -> torch.Tensor:
    """
    Downloads PCNet 2.2 from NDEx and builds a fixed edge_index.

    - Only keeps edges where BOTH endpoints are in gene_to_idx (the dataset genes).
    - Genes in gene_to_idx but absent from PCNet become isolated nodes —
      they still get GNN output (just their own features, no message passing).
    - Returns undirected edge_index (2, E), node IDs matching gene_to_idx ordering.
    """
    print("Downloading PCNet 2.2 from NDEx...", flush=True)
    client =    ndex2.client.Ndex2()    
    factory = RawCX2NetworkFactory()
    resp = client.get_network_as_cx2_stream('e9c574f4-e87a-11ee-9621-005056ae23aa')
    net_cx = factory.get_cx2network(json.loads(resp.content))

    # Build node_id → gene_symbol map from the CX2 network
    # CX2 nodes have attributes dict; 'n' or 'name' holds the gene symbol
    nodeid_to_gene = {}
    for node_id, node_data in net_cx.get_nodes().items():
        attrs = node_data.get('v', {})
        # PCNet uses 'name' as the gene symbol attribute
        symbol = attrs.get('name') or attrs.get('n') or attrs.get('represents')
        if symbol is not None:
            nodeid_to_gene[node_id] = str(symbol)

    # Build edge list — only edges where both genes are in our dataset
    src_list, dst_list = [], []
    n_skipped = 0
    for _, edge_data in net_cx.get_edges().items():
        src_node = edge_data.get('s')
        dst_node = edge_data.get('t')
        gene_a = nodeid_to_gene.get(src_node)
        gene_b = nodeid_to_gene.get(dst_node)
        idx_a = gene_to_idx.get(gene_a)
        idx_b = gene_to_idx.get(gene_b)
        if idx_a is not None and idx_b is not None and idx_a != idx_b:
            src_list.append(idx_a)
            dst_list.append(idx_b)
        else:
            n_skipped += 1

    n_edges = len(src_list)
    n_isolated = sum(
        1 for g in gene_to_idx
        if g not in {nodeid_to_gene[nid] for nid in nodeid_to_gene}
    )
    print(f"PCNet: {n_edges} edges retained, {n_skipped} skipped (genes not in dataset), "
          f"~{n_isolated} isolated (dataset genes absent from PCNet)", flush=True)

    if n_edges == 0:
        # Fallback: empty graph — model degrades gracefully to no message passing
        return torch.zeros((2, 0), dtype=torch.long)

    src_list, dst_list = _budget_pcnet_edges(src_list, dst_list, max_edges=max_edges)
    print(
        f"PCNet budgeted to {len(src_list)} unique undirected edges"
        + (f" (cap={max_edges})" if max_edges is not None else ""),
        flush=True,
    )

    edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
    return to_undirected(edge_index)  # symmetrise: A→B and B→A
