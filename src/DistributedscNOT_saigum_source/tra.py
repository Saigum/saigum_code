# %%
!pip install -q scanpy torch_geometric

# %%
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



## we will be using DnaBert2base model from HuggingFace
## https://huggingface.co/zhihan1996/DNABERT-2-117M
import torch
from transformers import AutoTokenizer, AutoModel

# --- 1. Helper Functions & Dataset ---
def freeze(model):
    for parameters in model.parameters():
        parameters.requires_grad_(False)
def unfreeze(model):
    for parameters in model.parameters():
        parameters.requires_grad_(True)
        
def condition2pert(condition: str):
    parts = condition.split("+")
    non_ctrl = [p for p in parts if p.lower() != "ctrl"]
    if len(non_ctrl) == 0:
        return -1
    return non_ctrl[0]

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
    

# Interpretation:
# If p_value < 0.05, your sample likely DOES NOT belong to the distribution.



class PerturbationDataset(torch.utils.data.Dataset):
    def __init__(self, adata_object: Union[str, sc.AnnData], subset_percent: Optional[float] = None,
                num_degenes:int=20,use_latents:bool=False):
        ## note if you are using latent representations, then de_idxs
        if isinstance(adata_object, str):
            self.adata = sc.read_h5ad(adata_object, backed="r")
        else:
            self.adata = adata_object
        
        # QC & Filtering
        if 'n_genes_by_counts' not in self.adata.obs:
            sc.pp.calculate_qc_metrics(self.adata, percent_top=None, log1p=False, inplace=True)
            
        def is_outlier(adata, metric: str, nmads: int):
            M = adata.obs[metric]
            median = np.median(M)
            mad = median_abs_deviation(M)
            return np.abs(M - median) > nmads * mad

        outlier_mask = (is_outlier(self.adata, 'n_genes_by_counts', 5) | 
                        is_outlier(self.adata, 'total_counts', 5))
        self.adata = self.adata[~outlier_mask, :].copy()

        unique_conditions = self.adata.obs["condition"].unique()

        ## 
        cond_map = {c: condition2pert(c) for c in unique_conditions}         
        
        # Handle gene names safely
        if hasattr(self.adata.var, 'gene_name'):
            self.gene_list = np.array(self.adata.var.gene_name)
        else:
            self.gene_list = np.array(self.adata.var.index)

        valid_genes = set(self.gene_list)
        
        # Subsetting logic
        chosen_conditions = set(unique_conditions)
        if subset_percent is not None:
            non_ctrl = [c for c in unique_conditions if c.lower() != 'ctrl']
            n_select = int(len(non_ctrl) * subset_percent)
            selected = np.random.choice(non_ctrl, size=n_select, replace=False)
            chosen_conditions = set(selected) | {'ctrl'}
        
        final_valid_conditions = []
        for c in chosen_conditions:
            p_target = cond_map[c]
            if p_target == -1 or p_target in valid_genes:
                final_valid_conditions.append(c)
                
        self.adata = self.adata[self.adata.obs["condition"].isin(final_valid_conditions)].copy()
        
        self.gene2num = {key: idx for idx, key in enumerate(self.gene_list)}
        current_conditions = self.adata.obs["condition"]
        self.pertnums = current_conditions.map(lambda x: self.gene2num.get(cond_map[x], -1)).values.astype(int)
        
        self.ctrl_idx = np.where(self.pertnums == -1)[0]
        self.pert_idx = np.where(self.pertnums != -1)[0]
        self.n_perturbed = len(self.pert_idx)

        ### differentially expressed genes
        print("Precomputing Pert --> DEGs[Pert]")
        if 'rank_genes_groups_cov_all' not in self.adata.uns:
            print("Computing DEGs for all genes, make the change in the kaggle notebook data source to do this instead ...")
            sc.tl.rank_genes_groups(
                self.adata,
                groupby="condition_name",
                reference="ctrl",
            )
            
        self.pert2de = {}
        for cond in final_valid_conditions:
            adata_ =  self.adata[self.adata.obs["condition"] == cond]
            cond_name  = adata_.obs["condition_name"].iloc[0]
            
            if cond == "ctrl":
                de_genes = np.full(shape=(num_degenes,),fill_value=-1)
            elif 'rank_genes_groups_cov_all' in adata_.uns:
                de_genes = adata_.uns['rank_genes_groups_cov_all'][cond_name][:num_degenes]
            else:
                de_genes = adata_.uns['rank_genes_groups']["names"][cond][:num_degenes]
                
            deidx = np.where(adata_.var_names.isin(de_genes))[0]
            ## pad deidx to size 20.
            padlen = num_degenes - len(deidx)
            deidx = np.pad(deidx,(0,padlen),constant_values=(-1))
            self.pert2de[self.gene2num.get(cond_map[cond],-1)] = deidx
        self.use_latents = use_latents
        print(f"Dataset Ready. Controls: {len(self.ctrl_idx)}, Perturbed: {self.n_perturbed}")

    def __len__(self):
        return self.n_perturbed

    def retrieve_representation(self,idx):

        if hasattr(self.adata.X,"toarray"):
            expressions =  self.adata.X[idx].toarray().squeeze()
        else:
            expressions = self.adata.X[idx].copy()
        embeddings= None
        if self.use_latents:
            embeddings = self.adata.obsm["X_enc"][idx].copy()
        return expressions,embeddings
        
    
    def __getitem__(self, idx):
        p_idx = self.pert_idx[idx]
        
        # Handle sparse matrices if necessary
        Ys,Ys_enc = self.retrieve_representation(p_idx)
        # if hasattr(self.adata.X, "toarray"):
        #     # Ys = self.adata.X[p_idx].toarray().squeeze()
        # else:
        #     Ys = self.adata.X[p_idx].copy()
            
        c_idx = np.random.choice(self.ctrl_idx)
        # if hasattr(self.adata.X, "toarray"):
        #     if self.use_latents: 
        #         ## use the representation stored in 
        #     Xs = self.adata.X[c_idx].toarray().squeeze()
        # else:
        #     Xs = self.adata.X[c_idx].copy()
        Xs,Xs_enc = self.retrieve_representation(c_idx)
        pertnum = self.pertnums[p_idx]

        ## np.vectorize returns a vector of functions that can be called with another vector arguments for each function.
        de_idx = np.vectorize(self.pert2de.get)(pertnum)
        # de_idx = [self.pert2de[pertn] for pertn in pertnum]

        if self.use_latents:
            return (torch.from_numpy(Xs).float(),
                    torch.from_numpy(Xs_enc).float(),
                    torch.from_numpy(Ys).float(),
                    torch.from_numpy(Ys_enc),
                    pertnum,
                    de_idx)
        else:
             return (torch.from_numpy(Xs).float(),
                    torch.from_numpy(Ys).float(),
                    pertnum,
                    de_idx)
            
    def sample(self, num_samples: int):
        indices = np.random.choice(self.n_perturbed, size=num_samples, replace=False)
        Xs_list, Ys_list, pertnums_list, de_idxs = [], [], [], []
        Xsenc_list,Ysenc_list = [],[]
        for idx in indices:
            if self.use_latents:
                Xs,Xs_enc, Ys,Ys_enc, pertnum,de_idx = self.__getitem__(idx)
            else:
                Xs,Ys,pertnum,de_idx = self.__getitem__(idx)
            ### de_idx 
            Xs_list.append(Xs)
            Ys_list.append(Ys)
            if self.use_latents:
                Xsenc_list.append(Xs_enc)
                Ysenc_list.append(Ys_enc)
            
            pertnums_list.append(pertnum)
            de_idxs.append(de_idx)
                    

        ## wrapping in pyg Data object  
        if self.use_latents:
            return Data(
                x = torch.stack(Xs_list), 
                y= torch.stack(Ys_list), 
                x_enc = torch.stack(Xsenc_list),
                y_enc = torch.stack(Ysenc_list),
                pertnum = torch.tensor(pertnums_list),
                de_idx =torch.tensor(np.array(de_idxs)) )
        else:
             return Data(
                x = torch.stack(Xs_list), 
                y= torch.stack(Ys_list), 
                pertnum = torch.tensor(pertnums_list),
                de_idx =torch.tensor(np.array(de_idxs)))
            

def genenum2embedding(
        gene2embedding:dict,
        gene2num:dict
    ) -> dict:
    genenum2embedding = {gene2num[gene]: embedding for gene, embedding in gene2embedding.items() if gene in gene2num}
    print(f"Loaded {len(genenum2embedding)} gene embeddings out of {len(gene2num)} genes.")
    return genenum2embedding


class PerturbationDatasetExperiment(PerturbationDataset):
    def __init__(self, adata_object: Union[str, sc.AnnData], subset_percent: Optional[float] = None,
                num_degenes:int=20,
                genenum2embedding:Optional[dict]=None,
                use_latents:bool=True):
        super().__init__(adata_object, subset_percent, num_degenes,use_latents=use_latents)
        if genenum2embedding is not None:
            self.genenum2embedding = {self.gene2num[gene]: embedding for gene, embedding in gene2embedding.items() if gene in self.gene2num}
            print(f"Loaded {len(self.genenum2embedding)} gene embeddings out of {len(self.gene2num)} genes.")

        ## non-differentiable embedding experiment to append sequence embeddings based on the perturbation type
        ## control case, we append a zero vector, let's take a dictionary 
        ## mapping gene name to sequence embedding, hidden_size is 768 for DnaBert2base
    def update_gene2embedding(self,gene2embedding:dict):
        self.genenum2embedding = {self.gene2num[gene]: embedding for gene, embedding in gene2embedding.items() if gene in self.gene2num}
        print(f"Updated to {len(self.genenum2embedding)} gene embeddings out of {len(self.gene2num)} genes.")
    
    def __getitem__(self, idx):
        Xs,Xs_enc, Ys,Ys_enc, pertnum, de_idx = super().__getitem__(idx)
        
        if pertnum.item() in self.genenum2embedding:
            pert_embedding = torch.from_numpy(self.genenum2embedding[pertnum.item()]).float()
        else:
            pert_embedding = torch.zeros((768,), dtype=torch.float32)
    
        ## appending the perturbation embedding to the input Xs
        if self.use_latents:
            Xs_enc = torch.cat([Xs_enc,pert_embedding])
        else:
            Xs = torch.cat([Xs, pert_embedding], dim=0)

        return Xs,Xs_enc, Ys,Ys_enc, pertnum, de_idx





# --- 2. Corrected Models ---
## i stole this from torch lol.
class TransformerEncoderLayer(torch.nn.TransformerEncoderLayer):
    def __init__(self, d_model:int,
                  nhead:int, dim_feedforward:int=2048,
                  dropout:float=0.1,return_attn:bool=False,
                batch_first:bool=True,):
        super().__init__(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout, batch_first=batch_first)
        self.return_attn = return_attn
    def forward(
        self,
        src: Tensor,
        src_mask: Optional[Tensor] = None,
        src_key_padding_mask: Optional[Tensor] = None,
        is_causal: bool = False,
    ) -> Tensor:
        r"""Pass the input through the encoder layer.

        Args:
            src: the sequence to the encoder layer (required).
            src_mask: the mask for the src sequence (optional).
            src_key_padding_mask: the mask for the src keys per batch (optional).
            is_causal: If specified, applies a causal mask as ``src mask``.
                Default: ``False``.
                Warning:
                ``is_causal`` provides a hint that ``src_mask`` is the
                causal mask. Providing incorrect hints can result in
                incorrect execution, including forward and backward
                compatibility.

        Shape:
            see the docs in :class:`~torch.nn.Transformer`.
        """
        src_key_padding_mask = F._canonical_mask(
            mask=src_key_padding_mask,
            mask_name="src_key_padding_mask",
            other_type=F._none_or_dtype(src_mask),
            other_name="src_mask",
            target_type=src.dtype,
        )

        src_mask = F._canonical_mask(
            mask=src_mask,
            mask_name="src_mask",
            other_type=None,
            other_name="",
            target_type=src.dtype,
            check_other=False,
        )

        x = src
        if self.norm_first:
            attn_mixed,attn_weights = self._sa_block(
                self.norm1(x), src_mask, src_key_padding_mask, is_causal=is_causal
            )
            x = x + attn_mixed
            x = x + self._ff_block(self.norm2(x))
        else:
            attn_mixed,attn_weights = self._sa_block(x, src_mask, src_key_padding_mask, is_causal=is_causal)
            x = self.norm1(
                x + attn_mixed
            )
            x = self.norm2(x + self._ff_block(x))

        return (x,attn_weights)

    # self-attention block
    def _sa_block(
        self,
        x: Tensor,
        attn_mask: Optional[Tensor],
        key_padding_mask: Optional[Tensor],
        is_causal: bool = False,
    ) -> Tensor:
        ## if self.return_attn is False, attn_weights will be None
        x,attn_weights = self.self_attn(
            x,
            x,
            x,
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
            need_weights=self.return_attn,
            is_causal=is_causal,
        )
        return (self.dropout1(x),attn_weights)

    # feed forward block
    def _ff_block(self, x: Tensor) -> Tensor:
        x = self.linear2(self.dropout(self.activation(self.linear1(x))))
        return self.dropout2(x)









class PotentialNetwork(torch.nn.Module):
    def __init__(self, input_dim:int,
                  hidden_dim:int, nhead:int=8, dropout:bool=True,
                  return_attn:bool=False):
        super().__init__()
        self.ngenes = input_dim
        self.gene_identity = nn.Embedding(input_dim, hidden_dim)
        self.layer_norm = torch.nn.LayerNorm(normalized_shape=input_dim)
        
        # Takes 1 scalar per gene -> hidden_dim
        self.expr_encoder = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.return_attn = return_attn
        # Batch First = True is crucial for (Batch, Seq, Feat) inputs
        self.encoder = TransformerEncoderLayer(
            d_model=hidden_dim, nhead=nhead, batch_first=True,
            return_attn=False
        )
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        ) 
        self.dropout = nn.Dropout(0.1 if dropout else 0.0)
        
        # Final projection from all genes to 1 scalar potential
        self.potential = nn.Linear(input_dim, 1)

    def forward(self, x):
        batch_size = x.shape[0]
        x = self.layer_norm(x) # (B, G)
        
        # 1. Expand X for expr_encoder: (B, G) -> (B, G, 1)
        x_reshaped = x.unsqueeze(-1)
        expr_emb = self.expr_encoder(x_reshaped) # (B, G, H)
        
        # 2. Add Gene Identity
        gene_ids = torch.arange(self.ngenes, device=x.device).expand(batch_size, -1)
        pos_emb = self.gene_identity(gene_ids) # (B, G, H)
        
        x = pos_emb + expr_emb
        
        # 3. Transformer
        x,_ = self.encoder(x) # (B, G, H)
        
        # 4. Decode per gene
        x = self.dropout(self.decoder(x)) # (B, G, 1)
        x = x.squeeze(-1) # (B, G)
        
        # 5. Global Potential
        return self.potential(x).squeeze(-1) # (B,)

def tensor_shape(tensor):
    print(f"Shape of tensor is :{tensor.shape}")

class TransportMapAttn(torch.nn.Module):
    def __init__(self, input_dim:int, hidden_dim:int, nhead:int=8,
                  dropout:bool=True, output_dim:int=None,
                  return_attn:bool=False,max_num_perts:Optional[int]=None):
        super().__init__()
        self.ngenes = input_dim # This includes ZDIM!
        self.output_dim = output_dim # The actual gene count
        
        self.gene_identity = nn.Embedding(input_dim, hidden_dim)
        self.layer_norm = torch.nn.LayerNorm(normalized_shape=input_dim)
        self.perturbation_transform = torch.nn.MultiheadAttention(
            embed_dim=hidden_dim,num_heads=8)
        self.expr_encoder = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.return_attn = return_attn

        self.encoder = TransformerEncoderLayer(
            d_model=hidden_dim, nhead=nhead, batch_first=True,
            return_attn=self.return_attn
        )
        ## the input_dim to the decoder will be hidden_dim *2 because of concatenation of perturbation embedding
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim*3, hidden_dim ),
            nn.ReLU(),
            # Project back to scalar gene expression
            nn.Linear(hidden_dim, 1) 
        )
        self.dropout = nn.Dropout(0.1 if dropout else 0.0)
    def forward(self, x, pert_num,return_attn:bool=False):
        batch_size = x.shape[0]
        x = self.layer_norm(x)

        ## biasing the values initially with the learnable perturbation embedding
        x_reshaped = x.unsqueeze(-1) # batch_size*numgenes,1
        expr_emb = self.expr_encoder(x_reshaped) ## batch_sie*numgenes,hidden_size
        
        gene_ids = torch.arange(self.ngenes, device=x.device).expand(batch_size, -1)
        pos_emb = self.gene_identity(gene_ids) ## batch_size*numgenes,hidden_size

        ## mix gene_embeddings via attention to obtain perturbation embeddings
        pert_emb = self.perturbation_transform(pos_emb,pos_emb,pos_emb)[0] ## batch x numgenes x hidden_size
        gene_indices = pert_num.view(-1) 
        batch_indices = torch.arange(pert_emb.size(0), device=pert_emb.device)
        pert_embs = pert_emb[batch_indices, gene_indices]
        # pert_embs = pert_emb[pert_num,] ## batch_size, HiddenDimt
        ## now broadcast and concatenate it to the expr_emb and pos_emb
        pos_emb,attn_weights = self.encoder(pos_emb) ## attn_weights will be None if return_attn is False
        x = torch.cat([pos_emb, expr_emb, pert_embs.unsqueeze(1).expand(-1,self.ngenes,-1)], dim=-1)
        ## batch_size,numgenes,hidden_dim*3
        # print(x.shape)
        x = self.dropout(self.decoder(x)).squeeze(-1)
        ## slice off the Z-dimension part(input noise): keep only real genes
        if self.output_dim:
            if self.return_attn:
                return x[:, :self.output_dim], attn_weights
            else:
                return x[:, :self.output_dim]
        
        if self.return_attn:
            return x, attn_weights
        else:
            return x
        

        
        
        
        

        
        
class TransportMap(torch.nn.Module):
    def __init__(self, input_dim:int, hidden_dim:int, nhead:int=8,
                  dropout:bool=True, output_dim:int=None,
                  return_attn:bool=False,max_num_perts:Optional[int]=None):
        super().__init__()
        self.ngenes = input_dim # This includes ZDIM!
        self.output_dim = output_dim # The actual gene count
        
        self.gene_identity = nn.Embedding(input_dim, hidden_dim)
        self.layer_norm = torch.nn.LayerNorm(normalized_shape=input_dim)

        if max_num_perts is not None:
            self.pert_identity = nn.Embedding(max_num_perts, hidden_dim) 
        else:
            self.pert_identity = nn.Embedding(input_dim, hidden_dim) 
        ## numperts is hypothetically and can at max be numgenes
        ## additionally the gene_identity is there 
        self.expr_encoder = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.return_attn = return_attn

        self.encoder = TransformerEncoderLayer(
            d_model=hidden_dim, nhead=nhead, batch_first=True,
            return_attn=self.return_attn
        )
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.ReLU(),
            # Project back to scalar gene expression
            nn.Linear(hidden_dim * 2, 1) 
        )
        self.dropout = nn.Dropout(0.1 if dropout else 0.0)
        

    def forward(self, x, pert_num,return_attn:bool=False):
        # x is (Batch, Genes + ZDim)
        batch_size = x.shape[0]
        x = self.layer_norm(x)

        ## biasing the values initially with the learnable perturbation embedding
        x_reshaped = x.unsqueeze(-1) 
        expr_emb = self.expr_encoder(x_reshaped)
        
        gene_ids = torch.arange(self.ngenes, device=x.device).expand(batch_size, -1)
        pos_emb = self.gene_identity(gene_ids)
        pert_embs = self.pert_identity(pert_num) ## batch_size, HiddenDim

        # tensor_shape(pos_emb)
        # tensor_shape(expr_emb)
        # tensor_shape(pert_embs)
        x = pos_emb + expr_emb + pert_embs.unsqueeze(1) # Batch,numgenes,hidden_dim, i can broadcast middle dim
        ## of pert_emb so its b,n,d + b,1,d
        

        x,attn_weights = self.encoder(x) ## attn_weights will be None if return_attn is False
        
        # Output: (B, G+Z, 1)
        x = self.dropout(self.decoder(x)).squeeze(-1)
        
        # Slice off the Z-dimension part, keep only real genes
        if self.output_dim:
            if self.return_attn:
                return x[:, :self.output_dim], attn_weights
            else:
                return x[:, :self.output_dim]
        
        if self.return_attn:
            return x, attn_weights
        else:
            return x
        

# --- 3. Training Setup ---

# ... [Load Data Code - largely fine, ensure paths are correct] ...
# Assuming train_loader, val_loader are defined as in your snippet


## dataloading, splitting adata itself

from scipy.stats import pearsonr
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

def CollectPearsonCorrelations(
        PredDict:defaultdict,
        dataset:PerturbationDataset
        ) -> dict:
    pearson_dict = {}
    for pertnum, preds in PredDict.items():
        true_samples = dataset.adata.X[dataset.pertnums == pertnum]
        if hasattr(true_samples, "toarray"):
            true_samples = true_samples.toarray()
        else:
            true_samples = true_samples.copy()
        pred_array = np.array([pred.numpy() for pred in preds])
        correlations = []
        for i in range(len(pred_array)):
            corr,_ = pearsonr(pred_array[i], true_samples[i])
            correlations.append(corr)
        pearson_dict[pertnum] = correlations
    return pearson_dict
import json

#### config###
BATCH_SIZE = 8
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# DEVICE = torch.device("cpu")
HIDDEN_DIM = 64 # Reduced for stability/memory
NHEAD = 4
T_ITER = 5 # Standard WGAN ratio
Z_SIZE = 4 # Number of stochastic samples for Weak OT variance
GAMMA = 0.1 # Regularization strength
NUM_STEPS = 100
NUM_EPOCHS = 6
USE_EMBEDDINGS:bool = False
EMBEDDING_DIM = 768 # DnaBert2base embedding size
USE_LATENT:bool = False
LATENT_DIM = 50
################


adata = sc.read_h5ad("/kaggle/input/adamsonautoencoderrepresentations/perturb_processed_latents.h5ad")
adata = perform_qc_log_data(adata)

conds = list(adata.obs["condition"].unique())


train_split = 0.8
test_split = 0.2
val_split = 0.1

train_conds,test_conds = train_test_split(conds,test_size=test_split)
train_conds,val_conds = train_test_split(train_conds,test_size = val_split)

## adding ctrl to train_conds, and removing it from test_conds and val_conds
print(train_conds,test_conds,val_conds)
train_conds = set(train_conds);train_conds.add("ctrl"); train_conds = list(train_conds)
test_conds = set(test_conds);test_conds.add("ctrl"); test_conds = list(test_conds)
val_conds = set(val_conds);val_conds.add("ctrl"); val_conds = list(val_conds ) 


train_adata = adata[adata.obs["condition"].isin(train_conds)]
test_adata = adata[adata.obs["condition"].isin(test_conds)]
val_adata = adata[adata.obs["condition"].isin(val_conds)]


USE_EMBEDDINGS:bool = False
if USE_EMBEDDINGS:
    train_dataset = PerturbationDatasetExperiment(adata_object = train_adata,subset_percent=None,)
    test_dataset = PerturbationDatasetExperiment(adata_object = test_adata,subset_percent=None)
    val_dataset = PerturbationDatasetExperiment(adata_object = val_adata,subset_percent=None)
else:
    train_dataset = PerturbationDataset(adata_object = train_adata,subset_percent=None,use_latents=USE_LATENT)
    test_dataset = PerturbationDataset(adata_object = test_adata,subset_percent=None,use_latents=USE_LATENT)
    val_dataset = PerturbationDataset(adata_object = val_adata,subset_percent=None,use_latents=USE_LATENT)


with open("/kaggle/input/adamsonbertembedding/gene2embed_dnabert.json","r") as f:
    eid2embedding = json.load(f)
eid2name = adata.var
gene2embedding = {}
for eid, embedding in eid2embedding.items():
    gene2embedding[eid2name.loc[eid].values[0]] = np.array(embedding)

if USE_EMBEDDINGS:
    train_dataset.update_gene2embedding(gene2embedding)
    val_dataset.update_gene2embedding(gene2embedding)
    test_dataset.update_gene2embedding(gene2embedding)




# %%
train_dataset.sample(4)

# %%
import gc
### compute the mmd or wasserstein distance epoch wise
from ignite.metrics import MaximumMeanDiscrepancy
from ignite.engine import Engine

BATCH_SIZE = 4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# DEVICE = torch.device("cpu")
HIDDEN_DIM = 256 # Reduced for stability/memory
NGENES = train_dataset.adata.shape[1]
ZDIM = max(16, NGENES // 64)
NHEAD = 4
T_ITER = 5 # Standard WGAN ratio
Z_SIZE = 4 # Number of stochastic samples for Weak OT variance
GAMMA = 0.1 # Regularization strength
NUM_STEPS = 100*2
NUM_EPOCHS = 6
USE_EMBEDDINGS:bool = False
EMBEDDING_DIM = 768 # DnaBert2base embedding size
USE_LATENT:bool = False
LATENT_DIM = 50

if USE_EMBEDDINGS:
    INPUT_DIM = NGENES + EMBEDDING_DIM + ZDIM if not USE_LATENT else LATENT_DIM + EMBEDDING_DIM +ZDIM # Input dim includes ZDIM
else:
    INPUT_DIM = NGENES + ZDIM if not USE_LATENT else LATENT_DIM + ZDIM # Input dim includes ZDIM



# T = TransportMap(
#     input_dim=INPUT_DIM , 
#     hidden_dim=HIDDEN_DIM, 
#     nhead=NHEAD, 
#     output_dim=NGENES if not USE_LATENT else LATENT_DIM,
#     return_attn=False,
#     max_num_perts = NGENES,
# ).to(DEVICE)

T = TransportMapAttn(
    input_dim=INPUT_DIM , 
    hidden_dim=HIDDEN_DIM, 
    nhead=NHEAD, 
    output_dim=NGENES if not USE_LATENT else LATENT_DIM,
    return_attn=False,
    max_num_perts = NGENES,
).to(DEVICE)



f = PotentialNetwork(
    input_dim=NGENES if not USE_LATENT else LATENT_DIM, 
    hidden_dim=HIDDEN_DIM, 
    nhead=NHEAD,
    return_attn=False
).to(DEVICE)

print_model_params(T)

print_model_params(f)

transport_optimizer = Adam(T.parameters(), lr=1e-4)
potential_optimizer = Adam(f.parameters(), lr=1e-4)


def eval_step(Engine,batch):
    return batch
default_evaluator = Engine(eval_step)

metric_mmd = MaximumMeanDiscrepancy()
metric_mmd.attach(default_evaluator, 'mmd')

epochpertPreds = []
epochDePertPreds = []

epochValMSEs = []
epochValDeMSEs = []

all_epoch_pvalues = []
all_epoch_pcc = []


# --- 4. The Corrected Weak OT Loop ---
best_models = [T,f]
best_val_mse = float('inf')

# %%
class GeneExpressionAE(nn.Module):
    def __init__(self, input_dim, latent_dim=128):
        super(GeneExpressionAE, self).__init__()
        
        # Encoder: Compresses high-dim expression to latent space
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(0.2),
            
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.2),
            
            nn.Linear(512, latent_dim) 
            # No activation on latent vector to allow full range
        )
        
        # Decoder: Reconstructs expression from latent space
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.2),
            
            nn.Linear(512, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(0.2),
            
            nn.Linear(1024, input_dim)
            # No final activation usually works best for MSE on Log-Transformed data 
            # (allows the model to fine-tune exact values)
        )

    def forward(self, x):
        z = self.encoder(x)
        reconstruction = self.decoder(z)
        return reconstruction
gene_expression_ae = GeneExpressionAE(input_dim=NGENES,latent_dim=LATENT_DIM).to(DEVICE)

gene_expression_ae.load_state_dict(torch.load("/kaggle/input/adamsonautoencoderrepresentations/autoencoder.pt"))
decoder = gene_expression_ae.decoder
## freezing parameters

for name,parameters in decoder.named_parameters():
    parameters.requires_grad = False

# %%
next(gene_expression_ae.parameters()).device

# %%
# # === Validation ===
# print("Testing Validation ...")
# T.eval()
# val_mse_list = []
# val_demse_list = []



# PertPredictions = defaultdict(list)
# DePertPredictions = defaultdict(list)

# ## have to record these, as they're randomly sampled batches
# PertTruths = defaultdict(list)
# DePertTruths = defaultdict(list)
# for _ in range(50):
#     batch = val_dataset.sample(BATCH_SIZE)
#     Xs_val,Ys_val,pertnums,de_idxs = batch.x,batch.y,batch.pertnum,batch.de_idx
#     # print(Xs_val)
#     Xs_val, Ys_val = Xs_val.to(DEVICE), Ys_val.to(DEVICE)
#     pertnums = pertnums.to(DEVICE)
#     de_idxs = de_idxs.to(DEVICE)
#     # Use 1 random Z for validation prediction
#     z = torch.randn(Xs_val.shape[0], ZDIM, device=DEVICE)
#     xz = torch.cat([Xs_val, z], dim=1)
#     with torch.no_grad():
#         pred = T(xz,pertnums)
#     mse = F.mse_loss(pred, Ys_val)
#     val_mse_list.append(mse.item())

#     ## de is a batch_wise set of deidxs, Batch x 20
#     preds_de = pred[torch.arange(BATCH_SIZE)[:,None],de_idxs]
#     Ys_de  = Ys_val[torch.arange(BATCH_SIZE)[:,None],de_idxs]
#     de_mse = F.mse_loss(preds_de,Ys_de)
#     val_demse_list.append(de_mse.item())

#     pertNumPredpair = zip(pertnums.cpu().numpy(), pred.cpu().numpy())
#     dePertNumPredpair = zip(pertnums.cpu().numpy(), preds_de.cpu().numpy())

#     for pertnum, pred_sample in pertNumPredpair:
#         PertPredictions[pertnum].append(torch.from_numpy(pred_sample))
#     for pertnum, depred_sample in dePertNumPredpair:
#         DePertPredictions[pertnum].append(torch.from_numpy(depred_sample))

# print("AVerage Size of PertPredictions")
# # epochpertPreds.append(PertPredictions.copy())
# # epochDePertPreds.append(DePertPredictions.copy())

# ## computing the epoch-wise metrics 
# metrics_dict = {}
# for pert,sampleset in PertPredictions.items():
#     #mmd computation start
#     true_pert_samples = val_dataset.adata.X[val_dataset.pertnums == pert]
#     if hasattr(true_pert_samples, "toarray"):
#         true_pert_samples = true_pert_samples.toarray()
#     else:
#         true_pert_samples = true_pert_samples.copy()
#     pred_array = np.array([sample.numpy() for sample in sampleset])

#     ## one may be bigger than the other, so take min size(0)
#     mmd_batch_size = min(pred_array.shape[0],true_pert_samples.shape[0])
#     num_times = int(max(pred_array.shape[0],true_pert_samples.shape[0])/mmd_batch_size)
    
#     ## subsetting from both as we dont know which one is smaller, and running th
#     # print("shape of pred_array: ",pred_array.shape())
#     # print("shape of true_pert_samples: ",true_pert_samples.size())

#     mmd_value = 0.0
#     if pred_array.shape[0] >  true_pert_samples.shape[0]:
#         for time in range(num_times):
#             ## sample from smaller one 
#             predbatch = pred_array[torch.randint(0,high=pred_array.shape[0],size=(mmd_batch_size,))]
#             default_evaluator.state.metrics['mmd'] = 0.0
#             default_evaluator.run( [(torch.from_numpy(true_pert_samples).float(), torch.from_numpy(predbatch).float())])
#             bmmd_value = default_evaluator.state.metrics['mmd']
#             mmd_value += bmmd_value
#         mmd_value = mmd_value/num_times
#     ## number of predicted samples we have is smaller, same logic but just flipped: 
#     else:
#         ## pred array is smaller than number of ground truth samples we have.
#         for time in range(num_times):
#             ## sample from smaller one 
#             truebatch = true_pert_samples[torch.randint(0,high=true_pert_samples.shape[0],size=(mmd_batch_size,))]
#             default_evaluator.state.metrics['mmd'] = 0.0
#             default_evaluator.run( [(torch.from_numpy(truebatch).float(), torch.from_numpy(pred_array).float())])
#             bmmd_value = default_evaluator.state.metrics['mmd']
#             mmd_value += bmmd_value
#         mmd_value = mmd_value/num_times
        
#     metrics_dict[pert] = mmd_value
#     ## mmd computation done 

#     print(f"Epoch {epoch+1} Perturbation {pert} MMD: {mmd_value:.4f}")
# ## pcc computation start
# pcc_dict = CollectPearsonCorrelations(PertPredictions, val_dataset)
# pdict = CollectPValues(PertPredictions, val_dataset)
# average_pcc = np.mean([np.mean(v) for v in pcc_dict.values()])
# average_pvalue = np.mean([np.mean(v) for v in pdict.values()])
# print(f"Epoch {epoch+1} Average Pearson Correlation Coefficient: {average_pcc:.4f}")
# print(f"Epoch {epoch+1} Average P-Value: {average_pvalue:.4f}")

# %%
print("Starting Training...")
print("NOTE: IF USE_LATENTS IS TRUE, THEN YOUR TRAINING LOSS WILL BE REPORTED IN THE EMBEDDING SPACE WHILE YOUR VALIDATION METRICS WILL BE REPORTED IN THE EXPRESSION SPACE .....")

for epoch in range(NUM_EPOCHS):
    with tqdm(total=NUM_STEPS, desc=f"Epoch {epoch+1}") as pbar:
        for _ in range(NUM_STEPS):
            freeze(f); unfreeze(T)
            for _ in range(T_ITER):
                torch.cuda.empty_cache()
                gc.collect()
                batch = train_dataset.sample(BATCH_SIZE)
                if USE_LATENT:
                    Xs = batch.x_enc.to(DEVICE)
                else:
                    Xs = batch.x.to(DEVICE)
                    
                pertnums = batch.pertnum.to(DEVICE)
                curr_batch_size = Xs.shape[0]
                transport_optimizer.zero_grad()
                
                # Expand X for multiple Z samples (Bias-Variance Decomp)
                # Shape: (Batch, Z_SIZE, Genes)
                X_expanded = Xs.unsqueeze(1).repeat(1, Z_SIZE, 1)
                pertnums = pertnums.repeat(Z_SIZE,) ## batch*z_size,1
                # tensor_shape(pertnums)
                # Sample Noise
                # Shape: (Batch, Z_SIZE, ZDIM)
                Z = torch.randn(curr_batch_size, Z_SIZE, ZDIM, device=DEVICE)
                
                # Concat: (Batch, Z_SIZE, Genes+ZDIM)
                XZ = torch.cat([X_expanded, Z], dim=2)
                
                # Flatten for model: (Batch * Z_SIZE, Genes+ZDIM)
                XZ_flat = XZ.view(-1, INPUT_DIM)
                # print(XZ_flat.shape)
                # Forward Pass T
                # Output: (Batch * Z_SIZE, Genes)
                T_out_flat = T(XZ_flat,pertnums)
                
                # Reshape: (Batch, Z_SIZE, Genes)
                if USE_LATENT:
                    T_out = T_out_flat.view(curr_batch_size, Z_SIZE, LATENT_DIM)
                else:
                    T_out = T_out_flat.view(curr_batch_size, Z_SIZE, NGENES)
                
                # --- Loss Calculation ---
                # A. Transport Cost: Distance from Input (Identity Regularization)
                # Compare X to the MEAN of the generated outputs (Barycenter)
                if USE_LATENT:
                    loss_transport = F.mse_loss(Xs[...,:LATENT_DIM], T_out.mean(dim=1))
                else:
                    loss_transport = F.mse_loss(Xs[...,:NGENES], T_out.mean(dim=1))
                
                # B. Potential Cost: Maximize f(T) -> Minimize -f(T)
                # Reshape for f: (Batch * Z_SIZE, Genes)
                loss_potential = -f(T_out_flat).mean()
                
                # C. Variance Penalty (Weak OT constraint)
                # Penalize high variance across Z samples
                loss_variance = T_out.var(dim=1).mean()
                
                # Total T Loss
                loss_T = loss_transport + loss_potential + (loss_variance * (1 - GAMMA))
                
                loss_T.backward()
                transport_optimizer.step()

            # === 2. Train Potential (f) ===
            freeze(T); unfreeze(f)
            potential_optimizer.zero_grad()
            batch = train_dataset.sample(BATCH_SIZE)

            if USE_LATENT:
                Xs = batch.x_enc.to(DEVICE)
                Ys = batch.y_enc.to(DEVICE)
            else:
                Xs = batch.x.to(DEVICE)
                Ys = batch.y.to(DEVICE)
            pertnums = batch.pertnum.to(DEVICE)
            # Single Z sample for f update
            Z_single = torch.randn(curr_batch_size, 1, ZDIM, device=DEVICE)
            XZ_single = torch.cat([Xs.unsqueeze(1), Z_single], dim=2).view(-1, INPUT_DIM)
            
            with torch.no_grad():
                fake_Ys = T(XZ_single,pertnums)
            
            # WGAN-like Objective: Minimize f(Fake) - f(Real)
            # This pushes potential of Real UP and Fake DOWN
            real_score = f(Ys).mean()
            fake_score = f(fake_Ys).mean()
            
            loss_f = fake_score - real_score
            loss_f.backward()
            potential_optimizer.step()
    
            pbar.set_postfix({'L_T': loss_T.item(), 'L_f': loss_f.item()})
            pbar.update(1)

    # === Validation ===
    print("Testing Validation ...")
    T.eval()
    val_mse_list = []
    val_demse_list = []    
    PertPredictions = defaultdict(list)
    DePertPredictions = defaultdict(list)
    
    ## have to record these, as they're randomly sampled batches
    PertTruths = defaultdict(list)
    DePertTruths = defaultdict(list)
    for _ in range(NUM_STEPS):
        batch = val_dataset.sample(BATCH_SIZE)
        Xs_val,Ys_val,pertnums,de_idxs = batch.x,batch.y,batch.pertnum,batch.de_idx
        # print(Xs_val)
        if USE_LATENT:
            Xs_val = batch.x_enc.to(DEVICE)
            Ys_val = Ys_val.to(DEVICE)
        else:
            Xs_val, Ys_val = Xs_val.to(DEVICE), Ys_val.to(DEVICE)

        
        pertnums = pertnums.to(DEVICE)
        de_idxs = de_idxs.to(DEVICE)
        # Use 1 random Z for validation prediction
        z = torch.randn(Xs_val.shape[0], ZDIM, device=DEVICE)
        xz = torch.cat([Xs_val, z], dim=1)
        with torch.no_grad():
            pred = T(xz,pertnums)
        if USE_LATENT:
            with torch.no_grad():
                pred = decoder(pred)
            ## decode back the response to expression space

        mse = F.mse_loss(pred, Ys_val)
        val_mse_list.append(mse.item())
    
        ## de is a batch_wise set of deidxs, Batch x 20
        preds_de = pred[torch.arange(BATCH_SIZE)[:,None],de_idxs]
        Ys_de  = Ys_val[torch.arange(BATCH_SIZE)[:,None],de_idxs]
        de_mse = F.mse_loss(preds_de,Ys_de)
        val_demse_list.append(de_mse.item())
    
        pertNumPredpair = zip(pertnums.cpu().numpy(), pred.cpu().numpy())
        dePertNumPredpair = zip(pertnums.cpu().numpy(), preds_de.cpu().numpy())
    
        for pertnum, pred_sample in pertNumPredpair:
            PertPredictions[pertnum].append(torch.from_numpy(pred_sample))
        for pertnum, depred_sample in dePertNumPredpair:
            DePertPredictions[pertnum].append(torch.from_numpy(depred_sample))
    
    print("AVerage Size of PertPredictions")
    # epochpertPreds.append(PertPredictions.copy())
    # epochDePertPreds.append(DePertPredictions.copy())
    
    ## computing the epoch-wise metrics 
    metrics_dict = {}
    for pert,sampleset in PertPredictions.items():
        #mmd computation start
        true_pert_samples = val_dataset.adata.X[val_dataset.pertnums == pert]
        if hasattr(true_pert_samples, "toarray"):
            true_pert_samples = true_pert_samples.toarray()
        else:
            true_pert_samples = true_pert_samples.copy()
        pred_array = np.array([sample.numpy() for sample in sampleset])
    
        ## one may be bigger than the other, so take min size(0)
        mmd_batch_size = min(pred_array.shape[0],true_pert_samples.shape[0])
        num_times = int(max(pred_array.shape[0],true_pert_samples.shape[0])/mmd_batch_size)
        
        ## subsetting from both as we dont know which one is smaller, and running th
        # print("shape of pred_array: ",pred_array.shape())
        # print("shape of true_pert_samples: ",true_pert_samples.size())
    
        mmd_value = 0.0
        if pred_array.shape[0] >  true_pert_samples.shape[0]:
            for time in range(num_times):
                ## sample from smaller one 
                predbatch = pred_array[torch.randint(0,high=pred_array.shape[0],size=(mmd_batch_size,))]
                default_evaluator.state.metrics['mmd'] = 0.0
                default_evaluator.run( [(torch.from_numpy(true_pert_samples).float(), torch.from_numpy(predbatch).float())])
                bmmd_value = default_evaluator.state.metrics['mmd']
                mmd_value += bmmd_value
            mmd_value = mmd_value/num_times
        ## number of predicted samples we have is smaller, same logic but just flipped: 
        else:
            ## pred array is smaller than number of ground truth samples we have.
            for time in range(num_times):
                ## sample from smaller one 
                truebatch = true_pert_samples[torch.randint(0,high=true_pert_samples.shape[0],size=(mmd_batch_size,))]
                default_evaluator.state.metrics['mmd'] = 0.0
                default_evaluator.run( [(torch.from_numpy(truebatch).float(), torch.from_numpy(pred_array).float())])
                bmmd_value = default_evaluator.state.metrics['mmd']
                mmd_value += bmmd_value
            mmd_value = mmd_value/num_times
            
        metrics_dict[pert] = mmd_value
        ## mmd computation done 
    
        print(f"Epoch {epoch+1} Perturbation {pert} MMD: {mmd_value:.4f}")
    ## pcc computation start
    pcc_dict = CollectPearsonCorrelations(PertPredictions, val_dataset)
    pdict = CollectPValues(PertPredictions, val_dataset)
    average_pcc = np.mean([np.mean(v) for v in pcc_dict.values()])
    average_pvalue = np.mean([np.mean(v) for v in pdict.values()])
    print(f"Epoch {epoch+1} Average Pearson Correlation Coefficient: {average_pcc:.4f}")
    print(f"Epoch {epoch+1} Average P-Value: {average_pvalue:.4f}")
    all_epoch_pcc.append(pcc_dict)
    all_epoch_pvalues.append(pdict)

    if np.mean(val_mse_list) < best_val_mse:
        best_val_mse = np.mean(val_mse_list)
        best_model = [T.state_dict(),f.state_dict()]

    epochValMSEs.append(np.mean(val_mse_list))
    epochValDeMSEs.append(np.mean(val_demse_list))
    
    print(f"Epoch {epoch+1} Val MSE: {np.mean(val_mse_list):.4f}")
    print(f"Epoch {epoch+1} Val MSE: {np.mean(val_demse_list):.4f}")

## save the models
torch.save(T.state_dict(), "final_transport_map_model.pth")
torch.save(f.state_dict(), "final_potential_network_model.pth")


## saving the predictions and p-values


# for epoch_idx, pertPreds in enumerate(epochpertPreds):
#     print(f"Computing P-values for Epoch {epoch_idx+1} Predictions...")
#     pvalue_dict = CollectPValues(pertPreds, val_dataset)
#     pcc_dict = CollectPearsonCorrelations(pertPreds, val_dataset)
#     all_epoch_pvalues.append(pvalue_dict)
#     all_epoch_pcc.append(pcc_dict)




## calculating the pearson correlation coefficient epoch wise

## saving the best model:
with open("best_model_transport_map.pth","wb") as f:
    torch.save(best_model[0],f)
with open("best_model_potential_network.pth","wb") as f:
    torch.save(best_model[1],f)

with open("val_perturbation_predictions_epochwise.json","w") as f:
    json.dump([ {str(k): [float(vv) for vv in v] for k,v in epoch.items()} for epoch in epochpertPreds],f)
with open("val_deperturbation_predictions_epochwise.json","w") as f:
    json.dump([ {str(k): [float(vv) for vv in v] for k,v in epoch.items()} for epoch in epochDePertPreds],f)
with open("val_perturbation_pvalues_epochwise.json","w") as f:
    json.dump([ {str(k): [float(vv) for vv in v] for k,v in epoch.items()} for epoch in all_epoch_pvalues],f)

# %%



