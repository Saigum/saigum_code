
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
from torch_geometric.nn import TransformerConv,GATv2Conv
import networkx as nx   
from torch_geometric.data import HeteroData
import torch_geometric as pyg
from torch_geometric.nn import SAGEConv,HeteroConv

import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm
###########################################################

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm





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
        
        
class StableMLPBlock(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim)
        self.norm = nn.LayerNorm(output_dim)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.linear(x)
        x = self.norm(x)
        x = self.activation(x)
        return self.dropout(x)


class GeneExpressionEncoderDecoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        latent_dim: int = 128,
        hidden_dims: tuple[int, ...] = (1024, 512),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        encoder_layers: list[nn.Module] = [nn.LayerNorm(input_dim)]
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            encoder_layers.append(StableMLPBlock(prev_dim, hidden_dim, dropout=dropout))
            prev_dim = hidden_dim
        encoder_layers.append(nn.Linear(prev_dim, latent_dim))

        decoder_layers: list[nn.Module] = []
        prev_dim = latent_dim
        for hidden_dim in reversed(hidden_dims):
            decoder_layers.append(StableMLPBlock(prev_dim, hidden_dim, dropout=dropout))
            prev_dim = hidden_dim
        decoder_layers.append(nn.Linear(prev_dim, input_dim))

        self.encoder = nn.Sequential(*encoder_layers)
        self.latent_norm = nn.LayerNorm(latent_dim)
        self.decoder = nn.Sequential(*decoder_layers)
        self.output_norm = nn.LayerNorm(input_dim)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.nan_to_num(x, nan=0.0, posinf=1e4, neginf=-1e4)
        z = self.encoder(x)
        return self.latent_norm(z)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        z = torch.nan_to_num(z, nan=0.0, posinf=1e4, neginf=-1e4)
        reconstruction = self.decoder(z)
        return self.output_norm(reconstruction)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(x))


class GeneExpressionAE(GeneExpressionEncoderDecoder):
    pass
    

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
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        nhead: int = 8,
        n_chunks: int = 16,
        dropout: bool = True,
        return_attn: bool = False,
        film_scale: float = 0.1,
    ):
        super().__init__()

        assert hidden_dim % nhead == 0, "hidden_dim must be divisible by nhead"

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.n_chunks = n_chunks
        self.return_attn = return_attn
        self.film_scale = film_scale

        # pad input so every feature is used in chunking
        self.padded_dim = math.ceil(input_dim / n_chunks) * n_chunks
        self.chunk_size = self.padded_dim // n_chunks
        self.h3_dim = hidden_dim // 2

        self.input_norm = nn.LayerNorm(input_dim)

        # project each chunk independently: (chunk_size -> hidden_dim)
        self.chunk_proj = spectral_norm(nn.Linear(self.chunk_size, hidden_dim))
        self.context_attn = nn.MultiheadAttention(
            hidden_dim,
            nhead,
            batch_first=True,
            dropout=0.1 if dropout else 0.0,
        )
        self.context_norm = nn.LayerNorm(hidden_dim)

        # FiLM params:
        # fc1: gamma,beta -> hidden_dim each
        # fc2: gamma,beta -> hidden_dim each
        # fc3: gamma,beta -> hidden_dim//2 each
        film_dim = 4 * hidden_dim + 2 * self.h3_dim

        self.film_generator = nn.Sequential(
            spectral_norm(nn.Linear(hidden_dim, hidden_dim)),
            nn.GELU(),
            nn.Linear(hidden_dim, film_dim),
        )

        # nice initialization: start near plain MLP
        nn.init.zeros_(self.film_generator[-1].weight)
        nn.init.zeros_(self.film_generator[-1].bias)

        self.fc1 = spectral_norm(nn.Linear(input_dim, hidden_dim))
        self.fc2 = spectral_norm(nn.Linear(hidden_dim, hidden_dim))
        self.fc3 = spectral_norm(nn.Linear(hidden_dim, self.h3_dim))
        self.out = spectral_norm(nn.Linear(self.h3_dim, 1))

        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.norm3 = nn.LayerNorm(self.h3_dim)
        self.drop = nn.Dropout(0.1 if dropout else 0.0)

    def forward(self, x):
        x_n = self.input_norm(x)  # (B, input_dim)
        B = x_n.shape[0]

        # ---- context path ----
        if self.padded_dim > self.input_dim:
            x_pad = F.pad(x_n, (0, self.padded_dim - self.input_dim))
        else:
            x_pad = x_n

        chunks = x_pad.view(B, self.n_chunks, self.chunk_size)  # (B, n_chunks, chunk_size)
        tokens = F.gelu(self.chunk_proj(chunks))                # (B, n_chunks, hidden_dim)

        ctx, attn = self.context_attn(
            tokens, tokens, tokens,
            need_weights=self.return_attn,
            average_attn_weights=False,
        )
        ctx = self.context_norm(tokens + ctx)
        ctx_pooled = ctx.mean(dim=1)  # (B, hidden_dim)

        # keep FiLM gentle at initialization / during early training
        film_params = self.film_scale * torch.tanh(self.film_generator(ctx_pooled))

        sizes = [
            self.hidden_dim, self.hidden_dim,
            self.hidden_dim, self.hidden_dim,
            self.h3_dim, self.h3_dim
        ]
        g1, b1, g2, b2, g3, b3 = torch.split(film_params, sizes, dim=-1)

        # ---- main path ----
        h = self.fc1(x_n)
        h = self.norm1(h * (1.0 + g1) + b1)
        h = self.drop(F.gelu(h))

        h = self.fc2(h)
        h = self.norm2(h * (1.0 + g2) + b2)
        h = self.drop(F.gelu(h))

        h = self.fc3(h)
        h = self.norm3(h * (1.0 + g3) + b3)
        h = self.drop(F.gelu(h))

        out = self.out(h).squeeze(-1)

        if self.return_attn:
            return out, attn
        return out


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

# The hypernetwork generates the final layer weights and biases of
# the encoder based on the conditioning. Given the encoder output h ∈ Rd and conditioning c, the
# d×nhypernetwork H is a shallow MLP that generates parameters: [W, b] = H(c), where W ∈ R , b ∈
# Rn. The final output is then computed as: y = hW + b. Unlike in feature modulation, generating
# weights allows fundamentally different transformations per condition, essential for optimal transport
# where different conditions require distinct mapping strategies, providing the expressiveness of separate
# networks per condition without its increased computational cost.
class TransportMapHyperNet(TransportMapAttn):
  
 
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        nhead: int = 8,
        dropout: bool = True,
        output_dim: int | None = None,
        return_attn: bool = False,
        max_num_perts: int | None = None,
        perturbation_embeddings: torch.Tensor | None = None,
        freeze_pert_gradients: bool = False,
        hyper_hidden_dim: int | None = None,
    ):
        super().__init__(
            input_dim, hidden_dim, nhead, dropout, output_dim,
            return_attn, max_num_perts,
        )
 
        self.hidden_dim = hidden_dim

        self.expr_encoder = nn.Parameter(torch.randn(input_dim, hidden_dim))
 
        if perturbation_embeddings is not None:
            self.perturbation_embeddings: nn.Parameter = nn.Parameter(
                perturbation_embeddings
            )
            if freeze_pert_gradients:
                self.perturbation_embeddings.requires_grad = False
        else:
            self.perturbation_embeddings: nn.Parameter = nn.Parameter(
                torch.randn(input_dim, hidden_dim)
            )
 
        embedding_size: int = self.perturbation_embeddings.shape[-1]
 
        # ------------------------------------------------------------------
        # Shared trunk: maps encoded + expression features → hidden_dim.
        # This replaces the first half of the old concatenation decoder.
        # Input size is hidden_dim (encoder output) + hidden_dim (expr_emb),
        # because we no longer concatenate the perturbation embedding here.
        # ------------------------------------------------------------------
        self.trunk = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
        )
 
        # ------------------------------------------------------------------
        # Hypernetwork H: perturbation embedding → (W, b) for the final
        # gene-wise linear map  R^{hidden_dim} → R^1.
        #
        # Output size = hidden_dim (weights) + 1 (bias) = hidden_dim + 1.
        # We use a 2-layer MLP with SiLU activations as in the paper.
        # ------------------------------------------------------------------
        hyper_h = hyper_hidden_dim if hyper_hidden_dim is not None else hidden_dim
        self.hyper_out_dim = hidden_dim + 1          # W: hidden_dim, b: 1
        self.hypernetwork = nn.Sequential(
            nn.Linear(embedding_size, hyper_h),
            nn.SiLU(),
            nn.Linear(hyper_h, self.hyper_out_dim),  # generates W and b
        )
 

        if hasattr(self, "decoder"):
            del self.decoder
 

 
    # -----------------------------------------------------------------------
    # Forward pass
    # -----------------------------------------------------------------------
    def forward(
        self,
        x: torch.Tensor,
        pert_num: torch.Tensor,
        return_attn: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        batch_size = x.shape[0]
        device = x.device
        ctrl_expr = x
 
        # ------------------------------------------------------------------
        # 1. Layer-normalise input and build per-gene expression embeddings.
        # ------------------------------------------------------------------
        x_norm = self.layer_norm(x)                                     # (B, G+noise)
        expr_emb = torch.einsum("bg,gh->bgh", x_norm, self.expr_encoder)
        # expr_emb: (B, input_dim, hidden_dim)
 
        # ------------------------------------------------------------------
        # 2. Positional (gene identity) embeddings + noise padding.
        # ------------------------------------------------------------------
        ## sets-style architecture 
        gene_ids = torch.arange(self.ngenes, device=device).expand(batch_size, -1)
        pos_emb = self.gene_identity(gene_ids)                          # (B, ngenes, H)
 
        noise_dim = self.input_dim - self.ngenes
        noise_vectors = torch.randn(batch_size, noise_dim, self.hidden_dim,
                                    device=device)
        pos_emb = torch.cat([pos_emb, noise_vectors], dim=1)            # (B, input_dim, H)
 
        # ------------------------------------------------------------------
        # 3. Attention encoder over gene tokens.
        # ------------------------------------------------------------------
        encoder_input = pos_emb + expr_emb                              # (B, input_dim, H)
        encoded_features, attn_weights = self.encoder(encoder_input)   # (B, input_dim, H)
 
        # ------------------------------------------------------------------
        # 4. Shared trunk: concat encoded + expression features, project.
        # ------------------------------------------------------------------
        trunk_input = torch.cat([encoded_features, expr_emb], dim=-1)  # (B, G, 2H)
        h = self.trunk(trunk_input)                                     # (B, G, H)
 
        # ------------------------------------------------------------------
        # 5. Hypernetwork: generate per-sample (W, b) from pert embedding.
        #
        #    W : (B, hidden_dim)   — weight vector for the gene-wise dot
        #    b : (B, 1)            — scalar bias
        #
        #    Final gene-wise output: y_g = h_g · W + b  (scalar per gene)
        #    which is equivalent to a Linear(hidden_dim → 1) whose
        #    parameters differ for every perturbation condition.
        # ------------------------------------------------------------------
        gene_indices = pert_num.view(-1).long()                         # (B,)
        pert_embs = self.perturbation_embeddings[gene_indices]          # (B, emb_size)
 
        hyper_params = self.hypernetwork(pert_embs)                     # (B, H+1)
        W = hyper_params[:, : self.hidden_dim]                          # (B, H)
        b = hyper_params[:, self.hidden_dim :]                          # (B, 1)
 
        # Expand W and b over the gene dimension and apply.
        # h: (B, input_dim, H);  W: (B, H) → (B, 1, H) for broadcast
        W_exp = W.unsqueeze(1)                                          # (B, 1, H)
        b_exp = b.unsqueeze(1)                                          # (B, 1, 1)
        gene_out = (h * W_exp).sum(dim=-1, keepdim=True) + b_exp       # (B, input_dim, 1)
        gene_out = gene_out.squeeze(-1)                                 # (B, input_dim)
 
        # ------------------------------------------------------------------
        # 6. Optional dropout + residual skip (same as TransportMapAttnv2).
        # ------------------------------------------------------------------
        gene_out = self.dropout(gene_out)
        output = gene_out + ctrl_expr                                   # residual
 
        # ------------------------------------------------------------------
        # 7. Slice to output_dim if requested.
        # ------------------------------------------------------------------
        if self.output_dim:
            output = output[:, : self.output_dim]
 
        if self.return_attn or return_attn:
            return output, attn_weights
        return output
 
    # -----------------------------------------------------------------------
    # Utility — identical to TransportMapAttnv2.get_perturbation_embeddings
    # -----------------------------------------------------------------------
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

import torch
import torch.nn as nn
from torch_geometric.nn import GATv2Conv


class TransportMapPCNet(torch.nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        n_heads: int,
        lora_dim: float,
        hidden_channels: int,
        pcnet_graph: torch.Tensor,
        perturbation_embeddings: torch.Tensor | None = None,
        freeze_pert_gradients: bool = False,
    ):
        super().__init__()

        if hidden_dim % n_heads != 0:
            raise ValueError("hidden_dim must be divisible by n_heads")

        self.input_dim = input_dim  # includes any extra latent dims
        self.ngenes = output_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.n_heads = n_heads
        self.hidden_channels = hidden_channels

        self.gene_identity = nn.Embedding(input_dim, hidden_dim)
        self.layer_norm = nn.LayerNorm(normalized_shape=input_dim)

        low_rank_dim = max(1, int(hidden_dim * lora_dim))

        self.expression_encoder = nn.Sequential(
            nn.Linear(1, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, hidden_dim),
            nn.SiLU(),
        )

        self.global_encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, low_rank_dim),
            nn.Linear(low_rank_dim, hidden_dim),
            nn.SiLU(),
        )

        self.attention_mixer = GATv2Conv(
            in_channels=hidden_dim,
            out_channels=hidden_dim // n_heads,
            heads=n_heads,
            concat=True,
        )

        self.local_head = nn.Linear(hidden_dim, 1)
        self.graph_head = nn.Linear(hidden_dim, 1)
        self.global_head = nn.Linear(hidden_dim, output_dim)

        self.decoder = nn.Sequential(
            nn.Conv1d(in_channels=3, out_channels=4, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(in_channels=4, out_channels=1, kernel_size=3, padding=1),
        )

        if perturbation_embeddings is not None:
            self.perturbation_embeddings = nn.Parameter(perturbation_embeddings)
            if freeze_pert_gradients:
                self.perturbation_embeddings.requires_grad = False
        else:
            self.perturbation_embeddings = nn.Parameter(torch.randn(output_dim, hidden_dim))

        self.register_buffer("edge_index", pcnet_graph.long())

    def _batch_edge_index(self, batch_size: int, num_nodes: int, device: torch.device):
        edge_index = self.edge_index.to(device)

        if batch_size == 1:
            return edge_index

        offsets = torch.arange(batch_size, device=device).view(batch_size, 1, 1) * num_nodes
        batched_edge_index = edge_index.unsqueeze(0) + offsets  # [B, 2, E]
        batched_edge_index = batched_edge_index.permute(1, 0, 2).reshape(2, -1)

        return batched_edge_index

    def forward(
        self,
        x: torch.Tensor,
        pert_num: torch.Tensor | None = None,
        edge_index: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # x: [B, input_dim]
        x = self.layer_norm(x)

        gene_x = x[:, :self.ngenes]  # [B, G]
        batch_size, num_genes = gene_x.shape

        gene_ids = torch.arange(num_genes, device=x.device)
        gene_id_feat = self.gene_identity(gene_ids).unsqueeze(0).expand(batch_size, -1, -1)  # [B, G, H]

        expr_feat = self.expression_encoder(gene_x.unsqueeze(-1))  # [B, G, H]

        global_feat = self.global_encoder(x)  # [B, H]
        global_feat_expanded = global_feat.unsqueeze(1).expand(-1, num_genes, -1)  # [B, G, H]

        node_feat = gene_id_feat + expr_feat + global_feat_expanded  # [B, G, H]

        flat_node_feat = node_feat.reshape(batch_size * num_genes, self.hidden_dim)  # [B*G, H]
        if edge_index is None:
            batched_edge_index = self._batch_edge_index(batch_size, num_genes, x.device)
        else:
            batched_edge_index = edge_index.to(x.device)

        graph_feat = self.attention_mixer(flat_node_feat, batched_edge_index)  # [B*G, H]
        graph_feat = graph_feat.view(batch_size, num_genes, self.hidden_dim)  # [B, G, H]

        local_stream = self.local_head(expr_feat + gene_id_feat).squeeze(-1)  # [B, G]
        graph_stream = self.graph_head(graph_feat).squeeze(-1)  # [B, G]
        global_stream = self.global_head(global_feat)  # [B, G]

        streams = torch.stack([local_stream, graph_stream, global_stream], dim=1)  # [B, 3, G]
        delta = self.decoder(streams).squeeze(1)  # [B, G]

        return gene_x + delta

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
