"""Weak OT training script (DDP / multi-GPU compatible)

What changed vs your single-GPU version:
- Uses PyTorch DistributedDataParallel (DDP) via `torchrun`.
- Wraps BOTH models (T and f) in DDP.
- Each rank samples its own batches (your dataset uses `._sample_same_typesample()`), gradients sync across GPUs.
- Validation + test + checkpoint saving happen on rank 0 only.

How to run (single node, multi-GPU):
    torchrun --standalone --nproc_per_node=4 train_ddp.py

Or with explicit params:
    torchrun --standalone --nproc_per_node=2 train_ddp.py \
        --H5AD_PATH /path/to/file.h5ad --USE_GRAPH 1

Notes:
- Because sampling is per-rank, your *effective* batch size is: BATCH_SIZE * WORLD_SIZE.
- If you want to keep the effective batch size fixed, divide BATCH_SIZE by WORLD_SIZE.

"""

####### imports ###########################
import argparse
import gc
import json
import os
from collections import defaultdict
from typing import Any, Optional

import pickle
import numpy as np
import scanpy as sc
import torch
import torch.distributed as dist
from ignite.engine import Engine
from ignite.metrics import MaximumMeanDiscrepancy
from torch.nn import functional as F
from torch.optim import Adam,AdamW
from tqdm import tqdm

from geomloss import SamplesLoss
from sklearn.model_selection import train_test_split

from torch_geometric.data import Data

from datasets import (
    PerturbationDataset,
    PerturbationDatasetExperiment,
    build_heterodata_from_root,
    build_heterodata_from_root_dummy
)

from models import (
    TransportMapAttn,
    TransportMapGRN,
    PotentialNetwork,
    GeneExpressionAE,
    TransportMapAttnv2,
    TransportMapWithGeneOntology,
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
    Wass2AllPredictions
)
import wandb

### gears
from gears.pertdata import (
    PertData
)
from gears import GEARS
from gears.data_utils import (
    DataSplitter
)
from gears.utils import print_sys
import numpy as np
from gears.inference import evaluate

from pydantic import BaseModel,Field
from typing import Optional,Dict
from torch.optim.lr_scheduler import StepLR
import yaml



# Ensure helper function exists if not imported elsewhere
def parse_any_pert(p):
    return p.split('+')



############################
# Defaults (ALL-CAPS style)
############################
BATCH_SIZE = 4
HIDDEN_DIM = 256
NHEAD = 4
T_ITER = 5
Z_SIZE = 4
GAMMA = 0.1
NUM_STEPS = 200
NUM_EPOCHS = 6
USE_EMBEDDINGS: bool = False
EMBEDDING_DIM = 768
USE_LATENT: bool = False
LATENT_DIM = 50
USE_GRAPH: bool = False
USE_SINKHORN: bool = False
USE_GEARS:bool = False

H5AD_PATH = "/kaggle/input/adamsonautoencoderrepresentations/perturb_processed_latents.h5ad"
AE_WEIGHTS_PATH = "/kaggle/input/adamsonautoencoderrepresentations/autoencoder.pt"
GRN_TSV_PATH = "/kaggle/input/adamsongrns/arbreto_networks/adamson_ctrl_network.tsv"
EMBEDDINGS_JSON_PATH = "/kaggle/input/adamsonbertembedding/gene2embed_dnabert.json"
GO_ROOT_PATH = "godata/adamson"

TRAIN_SPLIT = 0.8
TEST_SPLIT = 0.2
VAL_SPLIT = 0.1

LAMBDA_DIRECTIONALITY = 0.2
LR_TRANSPORT = 1e-4
LR_POTENTIAL = 1e-4



############################
# Helpers
############################

def _eval_step(engine: Engine, batch):
    return batch




class ModelConfig(BaseModel):
    hidden_dim: int = 256
    nhead: int = 8
    z_size: int = 128
    use_latent: bool = True
    use_graph: bool = False
    external_pert_embeddings_path: Optional[str] = None
    latent_dim: int = 64,
    pert_embeddings_file: Optional[str] = None,
    freeze_pert_gradients: Optional[bool]= False,

class DataConfig(BaseModel):
    h5ad_path: str
    grn_tsv_path: Optional[str] = None
    splits:dict = Field(default_factory=lambda: {"train": 0.8, "val": 0.1, "test": 0.1})
    ae_weights_path:Optional[str] = None
    go_root_path:Optional[str] = None

class TrainingConfig(BaseModel):
    batch_size: int = 32
    num_epochs: int = 10
    num_steps: int = 200
    t_iter: int = 5
    gamma: float = 0.1
    lr_transport: float = 1e-4
    lr_potential: float = 1e-4
    lambda_directionality: float = 0.2
    use_sinkhorn: bool = False
    use_gene_ontology:bool = True
    weight_decay: float = 0.0
    lr_scheduler_step_size: Optional[int] = None
    lr_scheduler_gamma: Optional[float] = None  
      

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
    Z_SIZE: int = Z_SIZE,
    GAMMA: float = GAMMA,
    NUM_STEPS: int = NUM_STEPS,
    NUM_EPOCHS: int = NUM_EPOCHS,
    USE_EMBEDDINGS: bool = USE_EMBEDDINGS,
    EMBEDDING_DIM: int = EMBEDDING_DIM,
    USE_LATENT: bool = USE_LATENT,
    LATENT_DIM: int = LATENT_DIM,
    USE_GRAPH: bool = USE_GRAPH,
    USE_SINKHORN: bool = USE_SINKHORN,
    USE_GEARS:bool = USE_GEARS,
    USE_GENE_ONTOLOGY:bool=False,
    # === data paths ===
    H5AD_PATH: str = H5AD_PATH,
    AE_WEIGHTS_PATH: str = AE_WEIGHTS_PATH,
    GRN_TSV_PATH: str = GRN_TSV_PATH,
    EMBEDDINGS_JSON_PATH: str = EMBEDDINGS_JSON_PATH,
    GO_ROOT_PATH:str = GO_ROOT_PATH,
    # === splits ===
    TRAIN_SPLIT: float = TRAIN_SPLIT,
    TEST_SPLIT: float = TEST_SPLIT,
    VAL_SPLIT: float = VAL_SPLIT,
    # === optim ===
    LR_TRANSPORT: float = LR_TRANSPORT,
    LR_POTENTIAL: float = LR_POTENTIAL,
    LAMBDA_DIRECTIONALITY: float = LAMBDA_DIRECTIONALITY,
    # === misc ===
    SEED: int = 0,
    WEIGHT_DECAY: float = 0.0,
    pert_embeddings_file: Optional[str] = None,
    freeze_pert_gradients:Optional[bool]=False,
    ):
    """Train + validate + test your Weak OT transport model (DDP compatible)."""

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    wandb.init(
        project="weak-ot-genomics", # Change this to your project name
        config={
            "batch_size": BATCH_SIZE * world_size,
            "learning_rate_T": LR_TRANSPORT,
            "learning_rate_f": LR_POTENTIAL,
            "epochs": NUM_EPOCHS,
            "gamma": GAMMA,
            "use_latent": USE_LATENT,
            "use_graph": USE_GRAPH,
        }
    )
        
    # --------------------
    # Repro (rank-specific)
    # --------------------
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    # --------------------
    # Load data
    # --------------------
    # Each rank can load independently (simpler than broadcasting huge AnnData)
    adata = sc.read_h5ad(H5AD_PATH)
    adata = perform_qc_log_data(adata)

    conds = list(adata.obs["condition"].unique())
    train_conds, test_conds = train_test_split(conds, test_size=TEST_SPLIT, random_state=SEED)
    train_conds, val_conds = train_test_split(train_conds, test_size=VAL_SPLIT, random_state=SEED)

    # Always include ctrl in every split
    train_conds = list(set(train_conds) | {"ctrl"})
    test_conds = list(set(test_conds) | {"ctrl"})
    val_conds = list(set(val_conds) | {"ctrl"})
    ## logging the train-test-val splits
    with open('split.json', 'w') as f:
        json.dump({
            "train_conds": train_conds,
            "test_conds": test_conds,
            "val_conds": val_conds
        }, f, indent=4)
        
    train_adata = adata[adata.obs["condition"].isin(train_conds)]
    test_adata = adata[adata.obs["condition"].isin(test_conds)]
    val_adata = adata[adata.obs["condition"].isin(val_conds)]


    if USE_EMBEDDINGS:
        train_dataset = PerturbationDatasetExperiment(adata_object=train_adata, subset_percent=None, use_latents=USE_LATENT)
        test_dataset = PerturbationDatasetExperiment(adata_object=test_adata, subset_percent=None, use_latents=USE_LATENT)
        val_dataset = PerturbationDatasetExperiment(adata_object=val_adata, subset_percent=None, use_latents=USE_LATENT)    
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
        train_dataset = PerturbationDataset(adata_object=train_adata, subset_percent=None, use_latents=USE_LATENT)
        test_dataset = PerturbationDataset(adata_object=test_adata, subset_percent=None, use_latents=USE_LATENT)
        val_dataset = PerturbationDataset(adata_object=val_adata, subset_percent=None, use_latents=USE_LATENT)

    
    global_control_mean = torch.tensor(adata[adata.obs["condition"]=="ctrl"].X.mean(axis=0)).float().to(DEVICE)
    ## the reason ive defined a function in main is because i want the control_mean to be in-scope for it without it being a variable
    ## im quirky 
    def pseudo_bulk_direction_loss(pred_batch, true_batch, ctrl_batch):
        if pred_batch.ndim == 3:
            mu_pred = pred_batch.mean(dim=(0, 1))  # (out_dim,)
        else:
            mu_pred = pred_batch.mean(dim=0)
        # mu_pred = pred_batch.mean(dim=(0, 1)) 
        
        mu_true = true_batch.mean(dim=0)
        
        delta_pred = mu_pred - global_control_mean  
        delta_true = mu_true - global_control_mean
        #both delta_pred and delta_true are (out_dim,)   
        ##   thereby direct loss is 1 - cosine sim
        cos_sim  = F.cosine_similarity(delta_pred, delta_true, dim=1)
        # cos_sim = F.cosine_similarity(delta_pred.unsqueeze(0), delta_true.unsqueeze(0), dim=1)
        
        return 1 - cos_sim.squeeze()
    
    # --------------------
    # Embeddings mapping
    # --------------------

    # --------------------
    # Basic dims
    # --------------------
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
        if pert_embeddings_file is not None:
            if pert_embeddings_file.endswith(".pickle"):
            ## force the embeddings loaded to be in dict{gene_name:embedding} format
                with open(pert_embeddings_file,"rb") as fp:
                    pert_embeddings = pickle.load(fp)
            elif pert_embeddings_file.endswith(".pth"):
                ## hig2vec style embeddings
                with open(pert_embeddings_file,"rb") as fp:
                    ems = torch.load(fp)
                ## ems 
                emstensor = ems["embeddings"]
                pert_embeddings= {} 
                for i,name in enumerate(ems["objects"]):
                    pert_embeddings[name] = emstensor[i]
                
            ## by this point in the control flow pert_embeddings is a pickled dict, with 
            embs =  list(pert_embeddings.values())
            embedding_shape = embs[0].shape[0]
            ## common gene name to tensor. 
            ## ordering it the same way it needs to be ordered
            ## its gene2 num, so i need to do it the opposite way
            
            ## this part should go smoothly ^_^
            pert_embeddings_tensor = torch.zeros(train_dataset.adata.n_vars,embedding_shape,dtype=torch.float32)
            for gene_name,num in train_dataset.gene2num.items():
                if gene_name in pert_embeddings:
                    embedding = pert_embeddings[gene_name]
                    pert_embeddings_tensor[num] = torch.tensor(embedding,dtype=torch.float32) 
                
            

            T = TransportMapAttnv2(
                input_dim=INPUT_DIM,
                hidden_dim=HIDDEN_DIM,
                nhead=NHEAD,
                output_dim=(LATENT_DIM if USE_LATENT else NGENES),
                return_attn=False,
                max_num_perts=NGENES,
                perturbation_embeddings=pert_embeddings_tensor.to(DEVICE),
                freeze_pert_gradients = freeze_pert_gradients
            ).to(DEVICE)
        else:
            if USE_GENE_ONTOLOGY:
                data,meta = build_heterodata_from_root_dummy(root=GO_ROOT_PATH,
                total_gene_id=train_adata.var["ensembl_id"].values,
                )
                T  = TransportMapWithGeneOntology(
                    input_dim=INPUT_DIM,
                    n_genes = NGENES,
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
            

    f = PotentialNetwork(
        input_dim=(LATENT_DIM if USE_LATENT else NGENES),
        hidden_dim=HIDDEN_DIM,
        nhead=NHEAD,
        return_attn=False,
    ).to(DEVICE)


    print_model_params(T.module if hasattr(T, "module") else T)
    print_model_params(f.module if hasattr(f, "module") else f)

    # transport_optimizer = Adam(T.parameters(), lr=LR_TRANSPORT)
    # potential_optimizer = Adam(f.parameters(), lr=LR_POTENTIAL)

    transport_optimizer = AdamW(T.parameters(), lr=LR_TRANSPORT, weight_decay=WEIGHT_DECAY)
    potential_optimizer = AdamW(f.parameters(), lr=LR_POTENTIAL, weight_decay=WEIGHT_DECAY)
    
    # --------------------
    # Metrics / evaluator (rank0 only)
    # --------------------
    default_evaluator = None
    default_evaluator = Engine(_eval_step)
    metric_mmd = MaximumMeanDiscrepancy()
    metric_mmd.attach(default_evaluator, "mmd")

    all_epoch_pvalues = []
    best_val_mse = float("inf")
    best_model = None

    # --------------------
    # Optional AE decoder (latent->expression)
    # --------------------
    decoder = None
    if USE_LATENT:
        gene_expression_ae = GeneExpressionAE(input_dim=NGENES, latent_dim=LATENT_DIM).to(DEVICE)
        gene_expression_ae.load_state_dict(torch.load(AE_WEIGHTS_PATH, map_location=DEVICE))
        decoder = gene_expression_ae.decoder
        for _, p in decoder.named_parameters():
            p.requires_grad = False

    sinkhorn_loss = SamplesLoss(loss="sinkhorn", p=2, blur=0.05)
    idx2gene = {idx: gene for gene, idx in train_dataset.gene2num.items()}

    print("Starting Training...")
    if USE_LATENT:
        print(
            "NOTE: IF USE_LATENTS IS TRUE, THEN TRAINING LOSS IS IN LATENT SPACE "
            "WHILE VALIDATION METRICS ARE IN EXPRESSION SPACE (after decoding)."
        )
    # --------------------
    # TRAIN LOOP
    # --------------------
    for epoch in range(NUM_EPOCHS):
        T.train(); f.train()
        pbar = tqdm(total=NUM_STEPS, desc=f"Epoch {epoch+1}")
        for step in range(NUM_STEPS):
            # === 1) Train Transport (T) ===
            freeze(f); unfreeze(T)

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
                curr_batch_size = Xs.shape[0]

                transport_optimizer.zero_grad(set_to_none=True)

                # Expand for Z samples
                X_expanded = Xs.unsqueeze(1).repeat(1, Z_SIZE, 1)                      # (B, Z, D)
                pertnums_expanded = pertnums.repeat(Z_SIZE)                             # (B*Z,)
                Z = torch.randn(curr_batch_size, Z_SIZE, ZDIM, device=DEVICE)           # (B, Z, ZDIM)

                XZ = torch.cat([X_expanded, Z], dim=2)                                   # (B, Z, D+ZDIM)
                XZ_flat = XZ.view(-1, INPUT_DIM)                                         # (B*Z, INPUT_DIM)

                # Forward T
                if USE_GRAPH:
                    T_out_flat = T(XZ_flat, pertnums_expanded, edge_index)
                else:
                    T_out_flat = T(XZ_flat, pertnums_expanded)

                out_dim = LATENT_DIM if USE_LATENT else NGENES
                T_out = T_out_flat.view(curr_batch_size, Z_SIZE, out_dim)                # (B, Z, out_dim)

                t_dist = T_out.mean(1)  # (B, out_dim)
                y_dist = Ys

                if USE_SINKHORN:
                    loss_transport = sinkhorn_loss(t_dist, y_dist)
                else:   
                    loss_transport = F.mse_loss(t_dist, y_dist)

                loss_potential = -f(T_out_flat).mean()
                loss_variance = T_out.var(dim=1).mean()
                loss_directionality = pseudo_bulk_direction_loss(t_dist, y_dist, Xs)

                loss_T = (
                    loss_transport
                    + loss_potential
                    + (loss_variance * (1 - GAMMA))
                    + (LAMBDA_DIRECTIONALITY * loss_directionality)
                )

                loss_T.backward()
                transport_optimizer.step()

            # === 2) Train Potential (f) ===
            freeze(T); unfreeze(f)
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

            Z_single = torch.randn(curr_batch_size, 1, ZDIM, device=DEVICE)
            XZ_single = torch.cat([Xs.unsqueeze(1), Z_single], dim=2).view(-1, INPUT_DIM)

            with torch.no_grad():
                if USE_GRAPH:
                    fake_Ys = T(XZ_single, pertnums, edge_index)
                else:
                    fake_Ys = T(XZ_single, pertnums)

            real_score = f(Ys).mean()
            fake_score = f(fake_Ys).mean()
            loss_f = fake_score - real_score

            loss_f.backward()
            potential_optimizer.step()
            pbar.set_postfix({"L_T": float(loss_T.item()), "L_f": float(loss_f.item())})
            pbar.update(1)
            # Log to wandb
            wandb.log({
                "train/loss_T": loss_T.item(),
                "train/loss_f": loss_f.item(),
                "train/loss_transport": loss_transport.item(),
                "train/loss_directionality": loss_directionality.item(),
                "epoch": epoch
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

        for _ in range(NUM_STEPS):
            batch = val_dataset.sample_same_type(BATCH_SIZE)

            Xs_val, Ys_val = batch.x, batch.y
            pertnums = batch.pertnum
            de_idxs = batch.de_idx

            if USE_LATENT:
                Xs_val_enc = batch.x_enc.to(DEVICE)
                Ys_val = Ys_val.to(DEVICE)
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

                if USE_LATENT:
                    pred = decoder(pred_emb)
                else:
                    pred = pred_emb

            mse = F.mse_loss(pred, Ys_val)
            val_mse_list.append(float(mse.item()))

            preds_de = pred[torch.arange(BATCH_SIZE, device=DEVICE)[:, None], de_idxs]
            Ys_de = Ys_val[torch.arange(BATCH_SIZE, device=DEVICE)[:, None], de_idxs]
            de_mse = F.mse_loss(preds_de, Ys_de)
            val_demse_list.append(float(de_mse.item()))

            for pertnum_i, pred_sample in zip(pertnums.cpu().numpy(), pred.detach().cpu().numpy()):
                PertPredictions[pertnum_i].append(torch.from_numpy(pred_sample))

            for pertnum_i, depred_sample in zip(pertnums.cpu().numpy(), preds_de.detach().cpu().numpy()):
                DePertPredictions[pertnum_i].append(torch.from_numpy(depred_sample))

        print("Aggregating results on Rank 0...")
        # Merge dictionaries from all ranks
        final_PertPredictions = PertPredictions

        # Now run your existing metric functions on final_PertPredictions
        pdict = CollectPValues(final_PertPredictions, val_dataset)
        average_pvalue = float(np.mean([np.mean(v) for v in pdict.values()]))
        
        ma_pseudo_bulked_mse = MeanAggregatedPseduoBulkMSE(
            PertPredictions=final_PertPredictions,
            adata=adata,
            Pert2De=val_dataset.pert2de,
            idx2pert=idx2gene,
        )
        pseduo_bulked_flip_percentage = PseudoBulkSignFlipPercentage(
            PertPredictions=PertPredictions,
            adata=adata,
            Pert2De=val_dataset.pert2de,
            idx2pert=idx2gene,
        )
        pseduo_bulked_pearson_correlation_coefficient = PseudoBulkPearson(
            PertPredictions=PertPredictions,
            adata=adata,
            idx2pert=idx2gene,
        )
        psuedo_bulked_detlapearson_correlation_coefficient = PseudoBulkDeltaPearson(
            PertPredictions=PertPredictions,
            adata=adata,
            idx2pert=idx2gene,
        )
        wass2distance = Wass2AllPredictions(
            PertPredictions=PertPredictions,
            adata=adata,
            idx2pert=idx2gene,
        )
        
        mean_wass2 = wass2distance["wass2_mean"]

        # ... (Repeat for PCC, Delta PCC, Sign Flip as in your original code) ...

        curr_mse = float(ma_pseudo_bulked_mse["pertwide_mse"])
        curr_demse = float(ma_pseudo_bulked_mse["pertwide_demse"])

        if curr_mse < best_val_mse:
            best_val_mse = curr_mse
            T_state = (T.module if hasattr(T, "module") else T).state_dict()
            f_state = (f.module if hasattr(f, "module") else f).state_dict()
            best_model = [T_state, f_state]

        print(f"Epoch {epoch+1} Val MSE: {curr_mse:.4f} (Aggregated)")
        
        # Log to WandB
        wandb.log({
            "val/mse": curr_mse,
            "val/de_mse": curr_demse,
            "val/avg_pvalue": average_pvalue,
            "val/wass2_dist":mean_wass2
        })

        ### calculating 
        torch.save((T.module if hasattr(T, "module") else T).state_dict(), f"transport_map_model_{epoch}_.pth")

    print("Running TestLoop")
    T.eval()

    PertPredictions = defaultdict(list)
    DePertPredictions = defaultdict(list)

    for _ in range(NUM_STEPS):
        batch = test_dataset.sample_same_type(BATCH_SIZE)

        Xs_val, Ys_val = batch.x, batch.y
        pertnums = batch.pertnum
        de_idxs = batch.de_idx

        if USE_LATENT:
            Xs_val_enc = batch.x_enc.to(DEVICE)
            Ys_val = Ys_val.to(DEVICE)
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

            if USE_LATENT:
                pred = decoder(pred_emb)
            else:
                pred = pred_emb

        mse = F.mse_loss(pred, Ys_val)
        val_mse_list.append(float(mse.item()))

        preds_de = pred[torch.arange(BATCH_SIZE, device=DEVICE)[:, None], de_idxs]
        Ys_de = Ys_val[torch.arange(BATCH_SIZE, device=DEVICE)[:, None], de_idxs]
        de_mse = F.mse_loss(preds_de, Ys_de)
        val_demse_list.append(float(de_mse.item()))

        for pertnum_i, pred_sample in zip(pertnums.cpu().numpy(), pred.detach().cpu().numpy()):
            PertPredictions[pertnum_i].append(torch.from_numpy(pred_sample))

        for pertnum_i, depred_sample in zip(pertnums.cpu().numpy(), preds_de.detach().cpu().numpy()):
            DePertPredictions[pertnum_i].append(torch.from_numpy(depred_sample))
    
  
    
    print("Aggregating results on Rank 0...")
    # Merge dictionaries from all ranks
    final_PertPredictions = defaultdict(list)
    for rank_dict in gathered_predictions:
        for pert_idx, samples in rank_dict.items():
            final_PertPredictions[pert_idx].extend(samples)
    pdict = CollectPValues(final_PertPredictions, test_dataset)
    average_pvalue = float(np.mean([np.mean(v) for v in pdict.values()]))
    # print(f"Epoch {epoch+1} Average P-Value: {average_pvalue:.4f}")
    all_epoch_pvalues.append(pdict)

    ma_pseudo_bulked_mse = MeanAggregatedPseduoBulkMSE(
        PertPredictions=PertPredictions,
        adata=adata,
        Pert2De=test_dataset.pert2de,
        idx2pert=idx2gene,
    )
    pseduo_bulked_flip_percentage = PseudoBulkSignFlipPercentage(
        PertPredictions=PertPredictions,
        adata=adata,
        Pert2De=test_dataset.pert2de,
        idx2pert=idx2gene,
    )
    pseduo_bulked_pearson_correlation_coefficient = PseudoBulkPearson(
        PertPredictions=PertPredictions,
        adata=adata,
        idx2pert=idx2gene,
    )
    psuedo_bulked_detlapearson_correlation_coefficient = PseudoBulkDeltaPearson(
        PertPredictions=PertPredictions,
        adata=adata,
        idx2pert=idx2gene,
    )
    wass2distance = Wass2AllPredictions(
            PertPredictions=PertPredictions,
            adata=adata,
            idx2pert=idx2gene,
    )
        
    mean_wass2 = wass2distance["wass2_mean"]
    curr_mse = float(ma_pseudo_bulked_mse["pertwide_mse"])
    curr_demse = float(ma_pseudo_bulked_mse["pertwide_demse"])
    # print(f"Epoch {epoch+1} Val MSE: {curr_mse:.4f}")
    # print(f"Epoch {epoch+1} Val DE MSE: {curr_demse:.4f}")
    # ... inside if is_rank0() validation block ...
    wandb.log({
        "test/mse": curr_mse,
        "test/de_mse": curr_demse,
        "test/avg_pvalue": average_pvalue,
        "best_val_mse": best_val_mse,
        "test/pseudo_bulked_pcc": pseduo_bulked_pearson_correlation_coefficient["pcc_mean_gears"],
        "test/pseudo_bulked_delta_pcc":psuedo_bulked_detlapearson_correlation_coefficient["pcc_delta_mean"],
        "test/signflip_percentage": pseduo_bulked_flip_percentage["pertwide_flip_all"],
        "test/singflip_percentage_de":pseduo_bulked_flip_percentage["pertwide_flip_de"],
        "test/wass2_distance":mean_wass2,
    })


    ## comparing with Gears trained on the same data split


    torch.save((T.module if hasattr(T, "module") else T).state_dict(), "final_transport_map_model.pth")
    torch.save((f.module if hasattr(f, "module") else f).state_dict(), "final_potential_network_model.pth")

    if best_model is not None:
        torch.save(best_model[0], "best_model_transport_map.pth")
        torch.save(best_model[1], "best_model_potential_network.pth")

    # Save epoch-wise p-values
    with open("val_perturbation_pvalues_epochwise.json", "w") as fjson:
        json.dump([{str(k): [float(vv) for vv in v] for k, v in epoch.items()} for epoch in all_epoch_pvalues], fjson)

    print("Done.")


############################
# CLI
############################

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()

    # Hyperparams
    p.add_argument("--BATCH_SIZE", type=int, default=BATCH_SIZE)
    p.add_argument("--HIDDEN_DIM", type=int, default=HIDDEN_DIM)
    p.add_argument("--NHEAD", type=int, default=NHEAD)
    p.add_argument("--T_ITER", type=int, default=T_ITER)
    p.add_argument("--Z_SIZE", type=int, default=Z_SIZE)
    p.add_argument("--GAMMA", type=float, default=GAMMA)
    p.add_argument("--NUM_STEPS", type=int, default=NUM_STEPS)
    p.add_argument("--NUM_EPOCHS", type=int, default=NUM_EPOCHS)

    # Flags
    p.add_argument("--USE_EMBEDDINGS", type=int, default=int(USE_EMBEDDINGS))
    p.add_argument("--USE_LATENT", type=int, default=int(USE_LATENT))
    p.add_argument("--USE_GRAPH", type=int, default=int(USE_GRAPH))
    p.add_argument("--USE_SINKHORN", type=int, default=int(USE_SINKHORN))

    p.add_argument("--EMBEDDING_DIM", type=int, default=EMBEDDING_DIM)
    p.add_argument("--LATENT_DIM", type=int, default=LATENT_DIM)

    # Paths
    p.add_argument("--H5AD_PATH", type=str, default=H5AD_PATH)
    p.add_argument("--AE_WEIGHTS_PATH", type=str, default=AE_WEIGHTS_PATH)
    p.add_argument("--GRN_TSV_PATH", type=str, default=GRN_TSV_PATH)
    p.add_argument("--EMBEDDINGS_JSON_PATH", type=str, default=EMBEDDINGS_JSON_PATH)

    # Splits
    p.add_argument("--TRAIN_SPLIT", type=float, default=TRAIN_SPLIT)
    p.add_argument("--TEST_SPLIT", type=float, default=TEST_SPLIT)
    p.add_argument("--VAL_SPLIT", type=float, default=VAL_SPLIT)

    # Opt
    p.add_argument("--LR_TRANSPORT", type=float, default=LR_TRANSPORT)
    p.add_argument("--LR_POTENTIAL", type=float, default=LR_POTENTIAL)
    p.add_argument("--LAMBDA_DIRECTIONALITY", type=float, default=LAMBDA_DIRECTIONALITY)

    # Misc
    p.add_argument("--SEED", type=int, default=0)

    return p.parse_args()

################## OLD CLI MAIN ########################

# if __name__ == "__main__":
#     args = parse_args()

#     main(
#         BATCH_SIZE=args.BATCH_SIZE,
#         HIDDEN_DIM=args.HIDDEN_DIM,
#         NHEAD=args.NHEAD,
#         T_ITER=args.T_ITER,
#         Z_SIZE=args.Z_SIZE,
#         GAMMA=args.GAMMA,
#         NUM_STEPS=args.NUM_STEPS,
#         NUM_EPOCHS=args.NUM_EPOCHS,
#         USE_EMBEDDINGS=bool(args.USE_EMBEDDINGS),
#         USE_LATENT=bool(args.USE_LATENT),
#         USE_GRAPH=bool(args.USE_GRAPH),
#         USE_SINKHORN=bool(args.USE_SINKHORN),
#         EMBEDDING_DIM=args.EMBEDDING_DIM,
#         LATENT_DIM=args.LATENT_DIM,
#         H5AD_PATH=args.H5AD_PATH,
#         AE_WEIGHTS_PATH=args.AE_WEIGHTS_PATH,
#         GRN_TSV_PATH=args.GRN_TSV_PATH,
#         EMBEDDINGS_JSON_PATH=args.EMBEDDINGS_JSON_PATH,
#         TRAIN_SPLIT=args.TRAIN_SPLIT,
#         TEST_SPLIT=args.TEST_SPLIT,
#         VAL_SPLIT=args.VAL_SPLIT,
#         LR_TRANSPORT=args.LR_TRANSPORT,
#         LR_POTENTIAL=args.LR_POTENTIAL,
#         LAMBDA_DIRECTIONALITY=args.LAMBDA_DIRECTIONALITY,
#         SEED=args.SEED,
#     )

######################################################################


### NEW CLI MAIN USING CONFIG

if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--config_path", type=str, required=True, help="Path to the JSON config file.")
    parsed_args = args.parse_args()
    config_path = parsed_args.config_path
    with open(config_path, "r") as f:
        config_dict = yaml.safe_load(f)
    config = FullConfig(**config_dict)
    main(
        BATCH_SIZE=config.training.batch_size,
        HIDDEN_DIM=config.model.hidden_dim,
        NHEAD=config.model.nhead,
        T_ITER=config.training.t_iter,
        Z_SIZE=config.model.z_size,
        GAMMA=config.training.gamma,
        NUM_STEPS=config.training.num_steps,
        NUM_EPOCHS=config.training.num_epochs,
        USE_EMBEDDINGS=False,  # Assuming embeddings are not used in this config-based approach
        EMBEDDING_DIM=0,
        USE_LATENT=config.model.use_latent,
        LATENT_DIM=config.model.latent_dim,
        USE_GRAPH=config.model.use_graph,
        USE_SINKHORN=config.training.use_sinkhorn,
        USE_GENE_ONTOLOGY=config.training.use_gene_ontology,
        H5AD_PATH=config.data.h5ad_path,
        GO_ROOT_PATH=config.data.go_root_path,
        AE_WEIGHTS_PATH="",  # Assuming no AE weights path in this config-based approach
        GRN_TSV_PATH=config.data.grn_tsv_path if config.model.use_graph else "",
        EMBEDDINGS_JSON_PATH="",
        TRAIN_SPLIT=config.data.splits.get("train", 0.8),
        TEST_SPLIT=config.data.splits.get("test", 0.1),
        VAL_SPLIT=config.data.splits.get("val", 0.1),
        LR_TRANSPORT=config.training.lr_transport,
        LR_POTENTIAL=config.training.lr_potential,
        LAMBDA_DIRECTIONALITY=config.training.lambda_directionality,
        SEED=config.seed,
        WEIGHT_DECAY=config.training.weight_decay,
        pert_embeddings_file=config.model.pert_embeddings_file
    )