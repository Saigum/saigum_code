
## imports ##################################################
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
from typing import Optional,Sequence, Any,Tuple
## we will be using DnaBert2base model from HuggingFace
## https://huggingface.co/zhihan1996/DNABERT-2-117M
import torch
from torch.nn import LayerNorm
from transformers import AutoTokenizer, AutoModel
from torch_geometric.nn import TransformerConv
import networkx as nx   
from torch_geometric.data import HeteroData
import torch_geometric as pyg
from torch_geometric.nn import SAGEConv,HeteroConv

import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm
###########################################################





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
            spectral_norm(nn.Linear(hidden_dim, hidden_dim // 2)),
            nn.GELU(),
            spectral_norm(nn.Linear(hidden_dim // 2, 1))
        ) 
        self.dropout = nn.Dropout(0.1 if dropout else 0.0)

        # Combine decoded per-gene evidence with global dispersion-aware statistics.
        self.potential = spectral_norm(nn.Linear(input_dim, 1))
        self.global_potential = nn.Sequential(
            spectral_norm(nn.Linear((2 * hidden_dim) + 2, hidden_dim)),
            nn.GELU(),
            nn.Dropout(0.1 if dropout else 0.0),
            spectral_norm(nn.Linear(hidden_dim, 1)),
        )

    def forward(self, x):
        batch_size = x.shape[0]
        raw_x = x
        x = self.layer_norm(x) # (B, G)
        
        # 1. Expand X for expr_encoder: (B, G) -> (B, G, 1)
        x_reshaped = x.unsqueeze(-1)
        expr_emb = self.expr_encoder(x_reshaped) # (B, G, H)
        
        # 2. Add Gene Identity
        gene_ids = torch.arange(self.ngenes, device=x.device).expand(batch_size, -1)
        pos_emb = self.gene_identity(gene_ids) # (B, G, H)
        
        x = pos_emb + expr_emb
        
        # 3. Transformer
        encoded,_ = self.encoder(x) # (B, G, H)
        
        # 4. Decode per gene
        decoded = self.dropout(self.decoder(encoded)).squeeze(-1) # (B, G)

        pooled_mean = encoded.mean(dim=1)
        pooled_std = torch.sqrt(encoded.var(dim=1, unbiased=False) + 1e-6)
        raw_stats = torch.stack(
            [
                raw_x.mean(dim=1),
                torch.sqrt(raw_x.var(dim=1, unbiased=False) + 1e-6),
            ],
            dim=1,
        )
        global_features = torch.cat([pooled_mean, pooled_std, raw_stats], dim=1)

        local_score = self.potential(decoded).squeeze(-1)
        global_score = self.global_potential(global_features).squeeze(-1)
        return local_score + global_score

## cheaper potential network, without the MHA
## still a deepsets style architecture
class PotentialNetworkv2(torch.nn.Module):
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
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        ) 
        self.dropout = nn.Dropout(0.1 if dropout else 0.0)
        
        # Final projection from all genes to 1 scalar potential
        self.potential = nn.Linear(input_dim, 1)
    def forward(self,x):
        batch_size = x.shape[0]
        x = self.layer_norm(x) # (B, G)
        
        # 1. Expand X for expr_encoder: (B, G) -> (B, G, 1)
        x_reshaped = x.unsqueeze(-1)
        expr_emb = self.expr_encoder(x_reshaped) # (B, G, H)
        
        # 2. Add Gene Identity
        gene_ids = torch.arange(self.ngenes, device=x.device).expand(batch_size, -1)
        pos_emb = self.gene_identity(gene_ids) # (B, G, H)
        
        x = pos_emb + expr_emb
        # 4. Decode per gene
        x = self.dropout(self.decoder(x)) # (B, G, 1)
        x = x.squeeze(-1) # (B, G)
        
        # 5. Global Potential
        return self.potential(x).squeeze(-1) # (B,)
        
class potentialEncoder(torch.nn.Module):
    def __init__(self, input_dim:int,
                  hidden_dim:int, nhead:int=8,dropout:bool=False):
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
        ## this will output dimension in batch_dim,num_genes
        self.mha = TransformerEncoderLayer(
            d_model=hidden_dim, nhead=nhead, batch_first=True,
            return_attn=False
        )
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(), ## assuming its some low-rank task ? 
            nn.Linear(hidden_dim//2,1)
        ) 
        self.dropout = nn.Dropout(0.1 if dropout else 0.0)

        ## now project the  vector to hidden_dim, but now its b,g to hidden_dim

        self.encoder = nn.Sequential(
            nn.Linear(self.ngenes,hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

    def forward(self,x):
        batch_size = x.shape[0]
        x = self.layer_norm(x) # (B, G)
        
        # 1. Expand X for expr_encoder: (B, G) -> (B, G, 1)
        x_reshaped = x.unsqueeze(-1)
        expr_emb = self.expr_encoder(x_reshaped) # (B, G, H)
        
        # 2. Add Gene Identity
        gene_ids = torch.arange(self.ngenes, device=x.device).expand(batch_size, -1)
        pos_emb = self.gene_identity(gene_ids) # (B, G, H)
        
        x = pos_emb + expr_emb
        x, _ = self.mha(x)
        # 4. Decode per gene
        x = self.dropout(self.decoder(x)) # (B, G, 1)
        x = x.squeeze(-1) # (B, G)
        
        encoded = self.encoder(x)
        
        return encoded
        
class PotentialNetworkv3(torch.nn.Module):
    def __init__(
        self, 
        input_dim:int,
        hidden_dim:int,
        nhead:int=8,
        dropout:bool=True,
        return_attn:bool=False) -> None:
        super().__init__()

        ## output will be in 
        self.encoder = potentialEncoder(
            input_dim=input_dim,
            hidden_dim = hidden_dim,nhead = nhead,dropout=dropout
        )
        ## not really a decoder coz proj_dim is one ? 
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim,hidden_dim//2),
            nn.ReLU(),
            nn.Linear(hidden_dim//2,1),
        )
        self.pretraining_phase = True
    def forward(self,x):
        encoded = self.encoder(x)
        decoded =  self.decoder(encoded)
        
        if self.pretraining_phase:
            return encoded, decoded
        else:
            return decoded
        
## uses aido.cell to backprop, has a set of heads with residual connections to train the potential network.

def tensor_shape(tensor):
    print(f"Shape of tensor is :{tensor.shape}")

class TransportMapAttn(torch.nn.Module):
    def __init__(self, input_dim:int, hidden_dim:int, nhead:int=8,
                  dropout:bool=True, output_dim:int=None,
                  return_attn:bool=False,max_num_perts:Optional[int]=None):
        super().__init__()
        self.input_dim = input_dim # This includes ZDIM!
        self.output_dim = output_dim # The actual gene count
        self.ngenes = output_dim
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
            
        gene_ids = torch.arange(self.input_dim, device=x.device).expand(batch_size, -1)
        pos_emb = self.gene_identity(gene_ids) ## batch_size*numgenes,hidden_size

        ## mix gene_embeddings via attention to obtain perturbation embeddings
        pert_emb = self.perturbation_transform(pos_emb,pos_emb,pos_emb)[0] ## batch x numgenes x hidden_size
        gene_indices = pert_num.view(-1) 
        batch_indices = torch.arange(pert_emb.size(0), device=pert_emb.device)
        pert_embs = pert_emb[batch_indices, gene_indices]
        # pert_embs = pert_emb[pert_num,] ## batch_size, HiddenDimt
        ## now broadcast and concatenate it to the expr_emb and pos_emb
        pos_emb,attn_weights = self.encoder(pos_emb) ## attn_weights will be None if return_attn is False
        x = torch.cat([pos_emb, expr_emb, pert_embs.unsqueeze(1).expand(-1,self.input_dim,-1)], dim=-1)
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
        

# Assuming TransportMapAttn is defined elsewhere or imported. 
# If not, this class inherits from it as requested.
# Ideally, you would import it like: from transport_map_attn import TransportMapAttn

class TransportMapAttnv2(TransportMapAttn):
    def __init__(
        self, input_dim, hidden_dim, nhead=8, dropout=True, output_dim=None, return_attn=False, max_num_perts=None,
        perturbation_embeddings: torch.Tensor | None = None,
        freeze_pert_gradients:bool=False):
        ## output_dim is gene_dim 
        super().__init__(input_dim, hidden_dim, nhead, dropout, output_dim, return_attn, max_num_perts)
        gene_dim = output_dim
        noise_dim = output_dim - gene_dim
        self.hidden_dim = hidden_dim
        self.expr_encoder = nn.Parameter(torch.randn(input_dim, hidden_dim))        
        if perturbation_embeddings is not None:
            self.perturbation_embeddings:nn.Parameter = nn.Parameter(perturbation_embeddings)
            if freeze_pert_gradients:
                self.perturbation_embeddings.requires_grad = False ## no updates to the perturbation embeddings. 
        else:
            self.perturbation_embeddings:nn.Parameter = nn.Parameter(torch.randn(input_dim, hidden_dim))
        
        ### perturbation embeddings may be a different size from the encoding shapes
        ## so will have to change the decoder

        embedding_size = self.perturbation_embeddings.shape[-1]
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim*2 + embedding_size, hidden_dim ),
            nn.ReLU(),
            # Project back to scalar gene expression
            nn.Linear(hidden_dim, 1) 
        )

    def forward(self, x, pert_num, return_attn: bool = False):
        
        batch_size = x.shape[0]
        device = x.device
        ctrl_expr = x 
        x = self.layer_norm(x)
        expr_emb = torch.einsum('bg,gh->bgh', x, self.expr_encoder)        
        gene_ids = torch.arange(self.ngenes, device=x.device).expand(batch_size, -1) ## do not include noise dim as actual embeddings
        pos_emb = self.gene_identity(gene_ids) ## batch_size, numgenes, hidden_size
        
        ## now to pos_emb append N(0,1), this is noise, 
        noise_dim = self.input_dim - self.ngenes 
        noise_vectors  = torch.randn(size=[batch_size,noise_dim,self.hidden_dim]).to(device)
        pos_emb = torch.cat([pos_emb,noise_vectors],dim=1)

        pert_emb = self.perturbation_embeddings ## THESE ARE PERT GENE INDICES
        gene_indices = pert_num.view(-1) 
        
        batch_indices = torch.arange(pert_emb.size(0), device=pert_emb.device)
        pert_embs = pert_emb[gene_indices] ## batch_size, hidden_size
        encoder_input = pos_emb + expr_emb
        encoded_features, attn_weights = self.encoder(encoder_input) 
        ## unsqueeze makes it batch,1,embed_dim then expand makes it batch,ngenes,embed_dim
        pert_embs_expanded = pert_embs.unsqueeze(1).expand(-1, self.input_dim, -1)
        x = torch.cat([encoded_features, expr_emb, pert_embs_expanded], dim=-1)
        x = self.dropout(self.decoder(x)).squeeze(-1)
        output = x + ctrl_expr  ## residual connection ..
        if self.output_dim:
            output = output[:, :self.output_dim]
        
        if self.return_attn or return_attn:
            return output, attn_weights
        else:
            return output
    
    def get_perturbation_embeddings(self, pertnums: torch.Tensor) -> torch.Tensor:
        if not torch.is_tensor(pertnums):
            raise TypeError("pertnums must be a torch.Tensor")
        pertnums = pertnums.to(
            device=self.perturbation_embeddings.device,
            dtype=torch.long,
        )
        flat_pertnums = pertnums.reshape(-1)
        if flat_pertnums.numel() == 0:
            emb_dim = self.perturbation_embeddings.shape[-1]
            return self.perturbation_embeddings.new_empty(*pertnums.shape, emb_dim)

        if flat_pertnums.min() < 0 or flat_pertnums.max() >= self.perturbation_embeddings.size(0):
            raise IndexError(
                f"Perturbation index out of range. "
                f"Valid range: [0, {self.perturbation_embeddings.size(0) - 1}]"
            )
        pert_embs = self.perturbation_embeddings.index_select(0, flat_pertnums)
        pert_embs = pert_embs.view(*pertnums.shape, -1)
        return pert_embs

    



        

        
        
class TransportMap(torch.nn.Module):
    def __init__(self, input_dim:int, hidden_dim:int, nhead:int=8,
                  dropout:bool=True, output_dim:int=None,
                  return_attn:bool=False,max_num_perts:Optional[int]=None):
        super().__init__()
        self.input_dim = input_dim # This includes ZDIM!
        self.ngenes = output_dim ## this is the actual number of genes, assuming you're outputting in the expresssion space.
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
        
        gene_ids = torch.arange(self.input_dim, device=x.device).expand(batch_size, -1)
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
    

class GraphTransformerEncoder(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers, heads=4, dropout=0.1):
        super().__init__()
        
        self.num_layers = num_layers
        self.dropout = dropout

        # 1. Input Projection (align input dim to hidden dim)
        self.input_linear = nn.Linear(in_channels, hidden_channels)

        # 2. Transformer Layers
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()

        for _ in range(num_layers):
            # TransformerConv arguments:
            # in_channels, out_channels (per head), heads, concat=True/False
            # We explicitly set beta=True to allow the model to learn to ignore neighbors (gating)
            self.convs.append(
                TransformerConv(
                    in_channels=hidden_channels,
                    out_channels=hidden_channels // heads,
                    heads=heads,
                    concat=True,  # Concatenate heads (standard)
                    beta=True,    # Gated residual connection (improves stability)
                    dropout=dropout,
                    edge_dim=None # Add this if you have edge features
                )
            )
            # Normalization layer
            self.norms.append(LayerNorm(hidden_channels))

        # 3. Output Head
        self.output_linear = nn.Linear(hidden_channels, out_channels)

    def forward(self, x, edge_index):
        x = self.input_linear(x)

        for i in range(self.num_layers):
            x_norm = self.norms[i](x)

            x_attn = self.convs[i](x_norm, edge_index)            
            x = x + x_attn            
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
            # print(x.shape)

        # Final projection to output class/embedding
        out = self.output_linear(x)
        return out
    
    
class TransportMapGRN(TransportMapAttn):
    def __init__(self, input_dim, hidden_dim, nhead = 8, dropout = True, output_dim = None, return_attn = False, max_num_perts = None):
        super().__init__(input_dim, hidden_dim, nhead, dropout, output_dim, return_attn, max_num_perts)
        ## change self.encoder to a graph transformer encoder
        self.encoder = GraphTransformerEncoder(
            in_channels=hidden_dim,
            hidden_channels=hidden_dim,
            out_channels=hidden_dim,
            num_layers=2
            )
    def forward(self, x, pert_num,graph_data:Data, return_attn = False):
        batch_size = x.shape[0]
        x = self.layer_norm(x)

        ## biasing the values initially with the learnable perturbation embedding
        x_reshaped = x.unsqueeze(-1) # batch_size*numgenes,1
        expr_emb = self.expr_encoder(x_reshaped) ## batch_sie*numgenes,hidden_size
        
        gene_ids = torch.arange(self.input_dim, device=x.device).expand(batch_size, -1)
        pos_emb = self.gene_identity(gene_ids) ## batch_size*numgenes,hidden_size

        ## mix gene_embeddings via attention to obtain perturbation embeddings
        pert_emb = self.perturbation_transform(pos_emb,pos_emb,pos_emb)[0] ## batch x numgenes x hidden_size
        gene_indices = pert_num.view(-1) 
        batch_indices = torch.arange(pert_emb.size(0), device=pert_emb.device)
        pert_embs = pert_emb[batch_indices, gene_indices]
        # pert_embs = pert_emb[pert_num,] ## batch_size, HiddenDimt
        ## now broadcast and concatenate it to the expr_emb and pos_emb
        
        ## parametrized by the grn graph, control graph for all over here.
        # print(pos_emb.shape)
        pos_emb = pos_emb.view(-1, pos_emb.size(-1))
        pos_emb = self.encoder(pos_emb,graph_data.edge_index) ## attn_weights will be None if return_attn is False
        
        ### pos_emb is a batch*num_nodes,hidden_dim, and edge_index is 
        ## pygs batched graph structure. single graph of batch_size*num_nodes
        ## with batch_size isolated subgraphs .
        ## reshaping it back to a 3d tensor.
        pos_emb = pos_emb.reshape(batch_size,-1,pert_embs.shape[-1]) ## pert_embs and expr_emb are also of size hidden_dim embeddings
        
        x = torch.cat([pos_emb, expr_emb, pert_embs.unsqueeze(1).expand(-1,self.input_dim,-1)], dim=-1)
        ## batch_size,numgenes,hidden_dim*3
        # print(x.shape)
        x = self.dropout(self.decoder(x)).squeeze(-1)
        ## slice off the Z-dimension part(input noise): keep only real genes
        if self.output_dim:
            if self.return_attn:
                return x[:, :self.output_dim],
            else:
                return x[:, :self.output_dim]
        
        if self.return_attn:
            return x
        else:
            return x
            
class TransportMapWithGeneOntology(torch.nn.Module):
    def __init__(
        self,
        input_dim: int,
        n_genes: int,
        hidden_dim: int,
        gene_ontology_graph: HeteroData,
        nhead: int = 8,
        dropout: bool = True,
        output_dim: int | None = None,
        return_attn: bool = False,
        max_num_perts: int | None = None,
        go_embeddings: torch.Tensor | None = None,
        perturbation_embeddings: torch.Tensor | None = None,
        transformer_encoder_layer=None,  # pass your TransformerEncoderLayer class/ctor
    ):
        super().__init__()

        # ---- sizes / bookkeeping ----
        self.input_dim = input_dim                 # sequence length (genes + Z tokens)
        self.actual_gene_num = n_genes          # how many of the first tokens are real genes
        self.output_dim = output_dim            # optionally slice output to this many real genes
        self.return_attn = return_attn
        self.graph = gene_ontology_graph

        self.gene_node_emb = nn.Embedding(self.graph['gene'].num_nodes, hidden_dim)
        self.go_node_emb = nn.Embedding(self.graph['go_term'].num_nodes, hidden_dim)
        if go_embeddings is not None:
            self.go_node_emb.weight.data = go_embeddings
            self.go_node_emb.weight.requires_grad = False
        self.gnn1 = HeteroConv(
            {
                ('gene', 'annotated_with', 'go_term'): SAGEConv(hidden_dim, hidden_dim),
                ('go_term', 'rev_annotated_with', 'gene'): SAGEConv(hidden_dim, hidden_dim),
                ('go_term', 'parent_of', 'go_term'): SAGEConv(hidden_dim, hidden_dim),
                ('go_term', 'child_of', 'go_term'): SAGEConv(hidden_dim, hidden_dim),
            },
            aggr='sum',
        )
        self.gnn2 = HeteroConv(
            {
                ('gene', 'annotated_with', 'go_term'): SAGEConv(hidden_dim, hidden_dim),
                ('go_term', 'rev_annotated_with', 'gene'): SAGEConv(hidden_dim, hidden_dim),
                ('go_term', 'parent_of', 'go_term'): SAGEConv(hidden_dim, hidden_dim),
                ('go_term', 'child_of', 'go_term'): SAGEConv(hidden_dim, hidden_dim),
            },
            aggr='sum',
        )

        self.gnn_dropout = nn.Dropout(0.1 if dropout else 0.0)
        self.gene_identity = nn.Embedding(input_dim, hidden_dim)

        if perturbation_embeddings is not None:
            self.pert_identity = nn.Embedding.from_pretrained(perturbation_embeddings, freeze=False)
        else:
            if max_num_perts is not None:
                self.pert_identity = nn.Embedding(max_num_perts, hidden_dim)
            else:
                self.pert_identity = nn.Embedding(input_dim, hidden_dim)

        self.layer_norm = nn.LayerNorm(normalized_shape=input_dim)

        self.expr_encoder = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.encoder = TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=nhead,
            batch_first=True,
            return_attn=self.return_attn,
        )

        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(hidden_dim * 2, 1),
        )

        self.dropout = nn.Dropout(0.1 if dropout else 0.0)

    def _run_gnn(self, device: torch.device):
        x_dict = {
            'gene': self.gene_node_emb.weight,
            'go_term': self.go_node_emb.weight,
        }
        edge_index_dict = {k: self.graph[k].edge_index.to(device) for k in self.graph.edge_types}

        h = self.gnn1(x_dict, edge_index_dict)
        h = {k: F.relu(v) for k, v in h.items()}
        h = {k: self.gnn_dropout(v) for k, v in h.items()}

        h = self.gnn2(h, edge_index_dict)
        h = {k: F.relu(v) for k, v in h.items()}

        return h  

    def forward(self, x: torch.Tensor, pert_num: torch.Tensor, return_attn: bool = False):
        B = x.shape[0]
        device = x.device

        x = self.layer_norm(x)

        h_dict = self._run_gnn(device=device)
        gene_graph_emb_all = h_dict['gene']  # (num_gene_nodes_in_graph, hidden_dim)
        if self.actual_gene_num > gene_graph_emb_all.size(0):
            raise ValueError(
                f"actual_gene_num={self.actual_gene_num} exceeds graph gene nodes={gene_graph_emb_all.size(0)}"
            )
        gene_graph_emb = gene_graph_emb_all[: self.actual_gene_num]  # (n_genes, hidden_dim)

        expr_emb = self.expr_encoder(x.unsqueeze(-1))  # (B, input_dim, hidden_dim)

        token_ids = torch.arange(self.input_dim, device=device).expand(B, -1)
        pos_emb = self.gene_identity(token_ids)  # (B, input_dim, hidden_dim)

        pos_emb[:, : self.actual_gene_num, :] = (
            pos_emb[:, : self.actual_gene_num, :] + gene_graph_emb.unsqueeze(0)
        )
        pert_emb = self.pert_identity(pert_num)  # (B, hidden_dim)
        tokens = pos_emb + expr_emb + pert_emb.unsqueeze(1)  # (B, input_dim, hidden_dim)
        tokens, attn = self.encoder(tokens)  

        y = self.dropout(self.decoder(tokens)).squeeze(-1)  # (B, input_dim)

        if self.output_dim is not None:
            y = y[:, : self.output_dim]

        if self.return_attn or return_attn:
            return y, attn
        return y

class SimpleCycleNetwork(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, num_perts: int, hidden_dim: int = 256):
        super().__init__()
        # Embedding to know *which* perturbation to reverse
        self.pert_embedding = nn.Embedding(num_perts, hidden_dim)
        
        # Simple, stable MLP to reconstruct the control state
        self.mlp = nn.Sequential(
            nn.Linear(input_dim + hidden_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(hidden_dim * 2, hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(hidden_dim * 2, output_dim)
        )

    def forward(self, x, pert_num):
        pert_emb = self.pert_embedding(pert_num)
        combined = torch.cat([x, pert_emb], dim=-1)
        return self.mlp(combined)




class ResidualMLPBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class TokenDecoderHead(nn.Module):
    def __init__(self, head_hidden_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.proj = nn.LazyLinear(head_hidden_dim)
        self.block1 = ResidualMLPBlock(head_hidden_dim, dropout=dropout)
        self.block2 = ResidualMLPBlock(head_hidden_dim, dropout=dropout)
        self.out = nn.Sequential(
            nn.LayerNorm(head_hidden_dim),
            nn.Linear(head_hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, G, H_backbone)
        x = self.proj(x)              # (B, G, H_head)
        x = self.block1(x)
        x = self.block2(x)
        x = self.out(x).squeeze(-1)  # (B, G)
        return x


class AIDOCellPotentialNetwork(nn.Module):
    def __init__(
        self,
        input_dim: int,
        foundation_dim: int = 128,
        head_hidden_dim: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.foundation_dim = foundation_dim

        # Distill full expression profiles into the pretrained single-cell
        # foundation representation stored in adata.obsm["X_aido_cell"].
        self.input_norm = nn.LayerNorm(input_dim)
        self.backbone = nn.Sequential(
            nn.Linear(input_dim, head_hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden_dim * 2, head_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden_dim, foundation_dim),
        )
        self.backbone_norm = nn.LayerNorm(foundation_dim)

        self.head = nn.Sequential(
            spectral_norm(nn.Linear(foundation_dim + 2, head_hidden_dim)),
            nn.GELU(),
            nn.Dropout(dropout),
            spectral_norm(nn.Linear(head_hidden_dim, head_hidden_dim // 2)),
            nn.GELU(),
            nn.Dropout(dropout),
            spectral_norm(nn.Linear(head_hidden_dim // 2, 1)),
        )
        self.expression_residual = spectral_norm(nn.Linear(input_dim, 1))

    def encode_expression(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_norm(x)
        foundation = self.backbone(x)
        return self.backbone_norm(foundation)

    def freeze_backbone(self) -> None:
        self.backbone.eval()
        self.backbone_norm.eval()
        for module in (self.backbone, self.backbone_norm):
            for param in module.parameters():
                param.requires_grad = False

    def unfreeze_backbone(self) -> None:
        for module in (self.backbone, self.backbone_norm):
            module.train()
            for param in module.parameters():
                param.requires_grad = True

    def forward(self, x: torch.Tensor, return_hidden: bool = False):
        foundation = self.encode_expression(x)
        raw_stats = torch.stack(
            [
                x.mean(dim=1),
                torch.sqrt(x.var(dim=1, unbiased=False) + 1e-6),
            ],
            dim=1,
        )
        features = torch.cat([foundation, raw_stats], dim=1)
        potential = self.head(features).squeeze(-1)
        potential = potential + self.expression_residual(self.input_norm(x)).squeeze(-1)
        if return_hidden:
            return potential, foundation
        return potential


class FiLMPotentialNetwork(nn.Module):
    def __init__(self, input_dim, hidden_dim, nhead=8, dropout=True, return_attn=False):
        super().__init__()
        self.input_dim = input_dim
        
        # Context network: reads global statistics → generates FiLM parameters
        # Uses a small transformer over a compressed view of the input
        self.compress = spectral_norm(nn.Linear(input_dim, hidden_dim))
        self.context_attn = nn.MultiheadAttention(
            hidden_dim, nhead, batch_first=True, dropout=0.1 if dropout else 0.0
        )
        self.context_norm = nn.LayerNorm(hidden_dim)
        
        # FiLM generator: outputs (gamma, beta) for each layer of the main MLP
        # 3 layers → 3 pairs of (scale, shift)
        self.film_generator = nn.Sequential(
            spectral_norm(nn.Linear(hidden_dim, hidden_dim)),
            nn.GELU(),
            spectral_norm(nn.Linear(hidden_dim, hidden_dim * 6))  # 3 layers × 2 params
        )
        
        # Main scoring MLP — operates on raw expression directly
        self.fc1 = spectral_norm(nn.Linear(input_dim, hidden_dim))
        self.fc2 = spectral_norm(nn.Linear(hidden_dim, hidden_dim))
        self.fc3 = spectral_norm(nn.Linear(hidden_dim, hidden_dim // 2))
        self.out  = spectral_norm(nn.Linear(hidden_dim // 2, 1))
        
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.norm3 = nn.LayerNorm(hidden_dim // 2)
        self.drop  = nn.Dropout(0.1 if dropout else 0.0)
        self.input_norm = nn.LayerNorm(input_dim)

    def forward(self, x):
        raw_x = x
        x_n = self.input_norm(x)
        
        # --- Context path: attention over a compressed token sequence ---
        # Chunk input into overlapping windows to form a short sequence
        # (B, input_dim) → (B, n_chunks, hidden_dim)
        n_chunks = 16
        chunk_size = self.input_dim // n_chunks
        chunks = x_n[:, :n_chunks * chunk_size].reshape(
            x_n.shape[0], n_chunks, chunk_size
        )
        tokens = F.gelu(self.compress(
            F.pad(chunks, (0, self.input_dim - chunk_size)) 
            if chunk_size < self.input_dim else chunks
        ))
        # simpler: just project each chunk independently
        tokens = spectral_norm_free_proj(chunks, self.compress, self.input_dim, chunk_size)
        ctx, _ = self.context_attn(tokens, tokens, tokens)
        ctx = self.context_norm(ctx + tokens)
        ctx_pooled = ctx.mean(dim=1)  # (B, hidden_dim)
        
        # Generate FiLM parameters from context
        film_params = self.film_generator(ctx_pooled)  # (B, hidden_dim * 6)
        g1, b1, g2, b2, g3, b3 = film_params.chunk(6, dim=-1)  # each (B, hidden_dim)
        
        # --- Main path: MLP conditioned by FiLM ---
        h = self.drop(F.gelu(self.norm1(self.fc1(x_n) * (1 + g1) + b1)))
        h = self.drop(F.gelu(self.norm2(self.fc2(h)   * (1 + g2) + b2)))
        h3 = self.fc3(h)
        # g3/b3 need to match hidden_dim//2 — slice them
        h = self.drop(F.gelu(self.norm3(h3 * (1 + g3[:, :h3.shape[-1]]) + b3[:, :h3.shape[-1]])))
        
        return self.out(h).squeeze(-1)



class SharedTrunkTransportPotentialNetwork(nn.Module):
    def __init__(
        self,
        input_dim:int,
        hidden_dim:int,
        max_num_genes:int,
        nhead:int=8,
        perturbation_embeddings:torch.Tensor|None=None,
        low_rank:float=0.8,
        ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.max_num_genes = max_num_genes
        low_rank_dim = int(hidden_dim * low_rank)


        self.gene_identity = nn.Embedding(input_dim,hidden_dim)
        self.expression_encoder = nn.Sequential(
            nn.Linear(input_dim,low_rank_dim),
            nn.SiLU(),
            nn.Linear(low_rank_dim, hidden_dim),
            nn.SiLU()
        )
        if perturbation_embeddings is not None:
            self.pert_identity = nn.Embedding.from_pretrained(perturbation_embeddings, freeze=False)
        else:
            self.pert_identity = nn.Embedding(max_num_genes, hidden_dim)
        
        
    def forward(
        self,
        x_ctrl:torch.Tensor,
        pertnum:torch.Tensor,
    ):
        # x_ctrl: (B, G)
        # pertnum: (B,) with values in [0, max_num_genes-1]
        # Output: (B,) potential scores

        
        pass
    