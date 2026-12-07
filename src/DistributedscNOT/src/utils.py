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
from collections import defaultdict
from sklearn.neighbors import NearestNeighbors
from torch import Tensor
from collections import defaultdict
import json
from typing import Optional,Sequence
from geomloss import SamplesLoss
from sklearn.metrics.pairwise import pairwise_distances
import scipy
import matplotlib.pyplot as plt
import anndata as ad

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
        condition = f"{pert}+ctrl"        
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
            de_idx = Pert2De[pertnum]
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
        condition = f"{pert}+ctrl"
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
            de_idx = Pert2De[pertnum]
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
        condition = f"{pert}+ctrl"
        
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
            de_idx = Pert2De[pertnum]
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
    idx2pert: dict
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
        condition = f"{pert}+ctrl"
        
        if condition not in adata.obs["condition"].values:
            continue

        # --- Helper: Pearson 1D ---
        def pearson_1d(x, y):
            vx = x - torch.mean(x)
            vy = y - torch.mean(y)
            cost = torch.sum(vx * vy) / (torch.sqrt(torch.sum(vx ** 2)) * torch.sqrt(torch.sum(vy ** 2)) + 1e-8)
            return cost.item()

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

        metrics_delta_mean.append(pearson_1d(gt_delta_mean, pred_delta_mean))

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
        
        metrics_delta_sum.append(pearson_1d(gt_delta_sum, pred_delta_sum))

    avg_delta_mean = np.mean(metrics_delta_mean) if metrics_delta_mean else 0.0
    avg_delta_sum = np.mean(metrics_delta_sum) if metrics_delta_sum else 0.0
    
    print(f"Avg Delta PCC (Mean-based / GEARS): {avg_delta_mean:.4f}")
    print(f"Avg Delta PCC (Sum-based / Trad):   {avg_delta_sum:.4f}")
    
    return {
        "pcc_delta_mean": avg_delta_mean,
        "pcc_delta_sum": avg_delta_sum,
        "metrics_delta_mean": metrics_delta_mean,
        "metrics_delta_sum": metrics_delta_sum
    }

def PseudoBulkPearson(
    PertPredictions: dict,
    adata: ad.AnnData,
    idx2pert: dict
):
    """
    Computes Pearson Correlation using two distinct Pseudo-bulk methods:
    1. Sum/Prob (Trad): Sum cells -> Normalize to Prob -> Log -> Pearson
    2. Mean (GEARS): Mean of Log-normalized cells -> Pearson
    """
    metrics_sum_prob = []
    metrics_mean_gears = []
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    for pertnum, pred_pert_samples in PertPredictions.items():
        pert = idx2pert[pertnum]
        condition = f"{pert}+ctrl"
        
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
        mean_pcc, _ = pearsonr(gt_mean_t.cpu().numpy(), pred_mean_t.cpu().numpy())        
        # metrics_mean_gears.append(pearson_1d(gt_mean_t, pred_mean_t))
        metrics_mean_gears.append(mean_pcc)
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
        prob_mean_pcc,_ = pearsonr(gt_log_prob.cpu().numpy(),pred_log_prob.cpu().numpy())
        metrics_sum_prob.append(prob_mean_pcc)


    avg_mean = np.mean(metrics_mean_gears) if metrics_mean_gears else 0.0
    avg_sum = np.mean(metrics_sum_prob) if metrics_sum_prob else 0.0

    print(f"Avg PCC (Mean-based / GEARS): {avg_mean:.4f}")
    print(f"Avg PCC (Sum-based / Trad):   {avg_sum:.4f}")
    
    return {
        "pcc_mean_gears": avg_mean,
        "pcc_sum_prob": avg_sum,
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
    metric: str = "sqeuclidean"
):
    """
    Computes the Wasserstein-2 distance between predicted and ground truth cell distributions
    for each perturbation in PertPredictions.
    """
    wass2_metrics = []
    
    for pertnum, pred_pert_samples in PertPredictions.items():
        pert = idx2pert[pertnum]
        condition = f"{pert}+ctrl"        
        if condition not in adata.obs["condition"].values:
            continue
            
        gt_matrix = adata[adata.obs["condition"] == condition].X
        if hasattr(gt_matrix, "toarray"):
            gt_matrix = gt_matrix.toarray()
            
        if isinstance(pred_pert_samples, torch.Tensor):
            pred_matrix = pred_pert_samples.detach().cpu().numpy()
        else:
            # Handle list of tensors
            pred_matrix = torch.stack(pred_pert_samples).detach().cpu().numpy()

        if eigenvals is not None:
            gt_matrix = gt_matrix.dot(eigenvals)
            pred_matrix = pred_matrix.dot(eigenvals)
        
        print("Size of pred_matrix: ", pred_matrix.shape)
        print("Size of ground truth: ", gt_matrix.shape)
        ## square euclidean distance 
        M = pairwise_distances(pred_matrix, gt_matrix, metric=metric, n_jobs=-1)
        
        row_mins = M.min(axis=1)  # shape: (n_pred,)
        # High values = predicted cells are "far" from any GT cell (out-of-distribution predictions)

        # 2. Column minimums — how well is each GT cell "covered" by predictions?
        col_mins = M.min(axis=0)  # shape: (n_gt,)
        # High values = GT cells not covered by any prediction (missing modes)

        # 3. Overall statistics
        print(M.mean(), M.max(), M.min())
        print(row_mins.mean(), col_mins.mean())

        # 4. Distribution of row/col mins

        plt.hist(row_mins, bins=50, alpha=0.5, label='pred→GT')
        plt.hist(col_mins, bins=50, alpha=0.5, label='GT→pred')
        plt.legend()
        plt.savefig(f"{condition}_row_col_min_distribution.png")

        n_pred = pred_matrix.shape[0]
        n_gt = gt_matrix.shape[0]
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
