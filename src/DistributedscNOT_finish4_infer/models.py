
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


def entmax_bisect(
    logits: torch.Tensor,
    *,
    alpha: float | torch.Tensor = 1.5,
    dim: int = -1,
    n_iter: int = 50,
) -> torch.Tensor:
    """Map logits to sparse probabilities with differentiable bisection.

    This implements alpha-entmax without an external dependency.  ``alpha``
    may be a scalar tensor, which lets the retrieval model learn one global
    alpha.  The bisection interval follows directly from the entmax threshold
    equation and remains valid for every alpha in ``(1, 2]``.
    """
    if logits.numel() == 0:
        return logits
    if n_iter < 1:
        raise ValueError("entmax n_iter must be positive")

    alpha_tensor = torch.as_tensor(alpha, dtype=logits.dtype, device=logits.device)
    if alpha_tensor.numel() != 1:
        raise ValueError("entmax alpha must be a scalar")
    if not bool(((alpha_tensor > 1.0) & (alpha_tensor <= 2.0)).detach().item()):
        raise ValueError("entmax alpha must be in (1, 2]")

    # Entmax is translation invariant.  Centering the largest logit at zero
    # gives the tight, data-independent bracket [-1/(alpha-1), 0].
    centered = logits - logits.max(dim=dim, keepdim=True).values
    alpha_minus_one = alpha_tensor - 1.0
    inv_alpha_minus_one = alpha_minus_one.reciprocal()
    tau_lo = torch.zeros_like(centered.sum(dim=dim, keepdim=True)) - inv_alpha_minus_one
    tau_hi = torch.zeros_like(tau_lo)

    for _ in range(n_iter):
        tau_mid = (tau_lo + tau_hi) * 0.5
        probabilities = torch.clamp(
            alpha_minus_one * (centered - tau_mid),
            min=0.0,
        ).pow(inv_alpha_minus_one)
        mass = probabilities.sum(dim=dim, keepdim=True)
        tau_lo = torch.where(mass > 1.0, tau_mid, tau_lo)
        tau_hi = torch.where(mass <= 1.0, tau_mid, tau_hi)

    tau = (tau_lo + tau_hi) * 0.5
    probabilities = torch.clamp(
        alpha_minus_one * (centered - tau),
        min=0.0,
    ).pow(inv_alpha_minus_one)
    return probabilities / probabilities.sum(dim=dim, keepdim=True).clamp_min(
        torch.finfo(probabilities.dtype).tiny
    )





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


class BiologicallyRoutedMoEDecoder(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        pert_embedding_dim: int,
        ctrl_input_dim: int,
        num_experts: int = 4,
        top_k: int = 2,
        router_hidden_dim: int | None = None,
        prior_weight: float = 0.75,
        dropout: float = 0.1,
        gene_expert_assignments: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        if num_experts < 2:
            raise ValueError("num_experts must be at least 2 for a mixture-of-experts decoder.")

        self.hidden_dim = hidden_dim
        self.num_experts = num_experts
        self.top_k = min(max(1, top_k), num_experts)
        self.prior_weight = prior_weight

        router_hidden_dim = router_hidden_dim or hidden_dim
        expert_input_dim = hidden_dim * 2

        pathway_prior = torch.zeros(0, num_experts, dtype=torch.float32)
        if gene_expert_assignments is not None:
            if gene_expert_assignments.dim() != 1:
                raise ValueError("gene_expert_assignments must be a 1D tensor.")
            max_assignment = int(gene_expert_assignments.max().item()) if gene_expert_assignments.numel() > 0 else -1
            if max_assignment >= num_experts:
                raise ValueError(
                    f"gene_expert_assignments contains expert id {max_assignment}, but num_experts={num_experts}."
                )
            covered = gene_expert_assignments >= 0
            pathway_prior = torch.zeros(
                gene_expert_assignments.shape[0],
                num_experts,
                dtype=torch.float32,
            )
            if covered.any():
                covered_idx = covered.nonzero(as_tuple=False).squeeze(-1)
                pathway_prior[covered_idx, gene_expert_assignments[covered].long()] = 1.0
        self.register_buffer("pathway_prior", pathway_prior)

        self.control_encoder = nn.Sequential(
            nn.LayerNorm(ctrl_input_dim),
            nn.Linear(ctrl_input_dim, router_hidden_dim),
            nn.GELU(),
            nn.Linear(router_hidden_dim, hidden_dim),
        )
        self.adaptive_router = nn.Sequential(
            nn.Linear((hidden_dim * 3) + pert_embedding_dim, router_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(router_hidden_dim, num_experts),
        )
        self.experts = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(expert_input_dim, hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, 1),
                )
                for _ in range(num_experts)
            ]
        )

        self.last_aux_loss = torch.tensor(0.0)
        self.last_gate_entropy = 0.0
        self.last_gate_usage = torch.full((num_experts,), 1.0 / num_experts)

    def _apply_topk_mask(self, logits: torch.Tensor) -> torch.Tensor:
        if self.top_k >= self.num_experts:
            return logits
        topk_vals, topk_idx = torch.topk(logits, k=self.top_k, dim=-1)
        masked_logits = logits.new_full(logits.shape, float("-inf"))
        masked_logits.scatter_(-1, topk_idx, topk_vals)
        return masked_logits

    def forward(
        self,
        encoded_features: torch.Tensor,
        expr_emb: torch.Tensor,
        pert_embs: torch.Tensor,
        ctrl_expr: torch.Tensor,
    ) -> torch.Tensor:
        expert_context = torch.cat([encoded_features, expr_emb], dim=-1)
        ctrl_summary = self.control_encoder(ctrl_expr)
        ctrl_summary = ctrl_summary.unsqueeze(1).expand(-1, expert_context.size(1), -1)
        pert_expanded = pert_embs.unsqueeze(1).expand(-1, expert_context.size(1), -1)

        adaptive_input = torch.cat(
            [encoded_features, expr_emb, ctrl_summary, pert_expanded],
            dim=-1,
        )
        adaptive_logits = self.adaptive_router(adaptive_input)

        prior_logits = adaptive_logits.new_zeros(adaptive_logits.shape)
        if self.pathway_prior.numel() > 0:
            num_pathway_tokens = min(self.pathway_prior.size(0), expert_context.size(1))
            pathway_prior = self.pathway_prior[:num_pathway_tokens].to(device=adaptive_logits.device)
            prior_logits[:, :num_pathway_tokens, :] = pathway_prior.unsqueeze(0).expand(
                adaptive_logits.size(0),
                -1,
                -1,
            )

        router_logits = adaptive_logits + (self.prior_weight * prior_logits)
        router_logits = self._apply_topk_mask(router_logits)
        router_weights = torch.softmax(router_logits, dim=-1)

        expert_outputs = torch.stack(
            [expert(expert_context).squeeze(-1) for expert in self.experts],
            dim=-1,
        )
        mixed_output = (expert_outputs * router_weights).sum(dim=-1)

        gate_usage = router_weights.mean(dim=(0, 1))
        balance_target = torch.full_like(gate_usage, 1.0 / self.num_experts)
        balance_loss = ((gate_usage - balance_target) ** 2).sum() * self.num_experts

        entropy = -(router_weights * torch.log(router_weights.clamp_min(1e-8))).sum(dim=-1).mean()
        normalized_entropy = entropy / math.log(self.num_experts)
        self.last_aux_loss = balance_loss + 0.05 * (1.0 - normalized_entropy)
        self.last_gate_entropy = float(normalized_entropy.detach().cpu().item())
        self.last_gate_usage = gate_usage.detach().cpu()
        return mixed_output


class TransportMapMoE(TransportMapAttnv2):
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
        moe_num_experts: int = 4,
        moe_top_k: int = 2,
        moe_prior_weight: float = 0.75,
        moe_router_hidden_dim: int | None = None,
        gene_expert_assignments: torch.Tensor | None = None,
    ) -> None:
        super().__init__(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            nhead=nhead,
            dropout=dropout,
            output_dim=output_dim,
            return_attn=return_attn,
            max_num_perts=max_num_perts,
            perturbation_embeddings=perturbation_embeddings,
            freeze_pert_gradients=freeze_pert_gradients,
        )
        self.moe_decoder = BiologicallyRoutedMoEDecoder(
            hidden_dim=hidden_dim,
            pert_embedding_dim=self.perturbation_embeddings.shape[-1],
            ctrl_input_dim=input_dim,
            num_experts=moe_num_experts,
            top_k=moe_top_k,
            router_hidden_dim=moe_router_hidden_dim,
            prior_weight=moe_prior_weight,
            dropout=0.1 if dropout else 0.0,
            gene_expert_assignments=gene_expert_assignments,
        )

    def forward(self, x, pert_num, return_attn: bool = False):
        batch_size = x.shape[0]
        device = x.device
        ctrl_expr = x
        x = self.layer_norm(x)
        expr_emb = torch.einsum("bg,gh->bgh", x, self.expr_encoder)

        gene_ids = torch.arange(self.ngenes, device=device).expand(batch_size, -1)
        pos_emb = self.gene_identity(gene_ids)

        noise_dim = self.input_dim - self.ngenes
        noise_vectors = torch.randn(size=[batch_size, noise_dim, self.hidden_dim], device=device)
        pos_emb = torch.cat([pos_emb, noise_vectors], dim=1)

        gene_indices = pert_num.view(-1).long()
        pert_embs = self.perturbation_embeddings[gene_indices]
        encoder_input = pos_emb + expr_emb
        encoded_features, attn_weights = self.encoder(encoder_input)

        delta = self.moe_decoder(
            encoded_features=encoded_features,
            expr_emb=expr_emb,
            pert_embs=pert_embs,
            ctrl_expr=ctrl_expr,
        )
        output = self.dropout(delta) + ctrl_expr
        if self.output_dim:
            output = output[:, :self.output_dim]

        if self.return_attn or return_attn:
            return output, attn_weights
        return output

    def get_aux_loss(self) -> torch.Tensor:
        return self.moe_decoder.last_aux_loss.to(self.perturbation_embeddings.device)

    def get_last_routing_stats(self) -> dict[str, float]:
        return {
            "gate_entropy": self.moe_decoder.last_gate_entropy,
            **{
                f"expert_usage_{idx}": float(value)
                for idx, value in enumerate(self.moe_decoder.last_gate_usage.tolist())
            },
        }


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


class LowRankLinear(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, rank: int, bias: bool = True) -> None:
        super().__init__()
        self.left = nn.Linear(input_dim, rank, bias=False)
        self.right = nn.Linear(rank, output_dim, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.right(self.left(x))


class LoRALinear(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        rank: int,
        dropout: float = 0.0,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.base = nn.Linear(input_dim, output_dim, bias=bias)
        self.lora_down = nn.Linear(input_dim, rank, bias=False)
        self.lora_up = nn.Linear(rank, output_dim, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.scaling = 1.0 / max(rank, 1)
        nn.init.zeros_(self.lora_up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.lora_up(self.dropout(self.lora_down(x))) * self.scaling


class MetricAlignedResidualPerturbationModel(nn.Module):
    def __init__(
        self,
        *,
        n_genes: int,
        pert_input_dims: list[int],
        hidden_dim: int,
        latent_dim: int,
        pert_latent_dim: int,
        noise_dim: int,
        low_rank: int,
        lora_rank: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.n_genes = n_genes
        self.pert_latent_dim = pert_latent_dim
        self.noise_dim = noise_dim

        self.cell_encoder = nn.Sequential(
            nn.LayerNorm(n_genes),
            nn.Linear(n_genes, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.control_decoder = nn.Sequential(
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_genes),
        )
        self.pert_adapters = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(input_dim),
                    LoRALinear(input_dim, hidden_dim, rank=lora_rank, dropout=dropout),
                    nn.GELU(),
                    LoRALinear(hidden_dim, pert_latent_dim, rank=max(1, lora_rank // 2), dropout=dropout),
                )
                for input_dim in pert_input_dims
            ]
        )
        self.embs_weight_net = nn.Sequential(
            nn.Linear(pert_latent_dim, pert_latent_dim),
            nn.GELU(),
            nn.Linear(pert_latent_dim, 1),
        )
        self.fusion = nn.Sequential(
            nn.LayerNorm(latent_dim + pert_latent_dim),
            nn.Linear(latent_dim + pert_latent_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.noise_proj = nn.Linear(noise_dim, latent_dim)
        self.cell_delta_decoder = LowRankLinear(latent_dim, n_genes, rank=low_rank, bias=False)
        self.global_delta_decoder = LowRankLinear(pert_latent_dim, n_genes, rank=low_rank, bias=True)
        self.residual_gate = nn.Sequential(
            nn.Linear(latent_dim + pert_latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, n_genes),
            nn.Sigmoid(),
        )
        self.encoder = self.cell_encoder
        self.decoder = self.control_decoder

    def reconstruction_parameters(self):
        return list(self.cell_encoder.parameters()) + list(self.control_decoder.parameters())

    def aggregate_perturbation(self, gene_embs: list[torch.Tensor], gene_pert_idx) -> torch.Tensor:
        if gene_pert_idx is None:
            raise ValueError("gene_pert_idx is required for perturbation aggregation")
        pert_embs = []
        for adapter, emb_matrix in zip(self.pert_adapters, gene_embs):
            adapted = adapter(emb_matrix[gene_pert_idx])
            pert_embs.append(adapted)
        pert_stack = torch.stack(pert_embs, dim=0)
        source_weights = torch.softmax(self.embs_weight_net(pert_stack), dim=0)
        pert_emb = (pert_stack * source_weights).sum(dim=0).mean(dim=0, keepdim=True)
        return pert_emb

    def forward(self, x: torch.Tensor, gene_embs: list[torch.Tensor], gene_pert_idx):
        cell_latent = self.cell_encoder(x)
        if gene_pert_idx is None:
            return self.control_decoder(cell_latent)

        pert_latent = self.aggregate_perturbation(gene_embs, gene_pert_idx)
        pert_latent = pert_latent.repeat(x.shape[0], 1)
        fused = self.fusion(torch.cat([cell_latent, pert_latent], dim=-1))
        if self.noise_dim > 0:
            noise = torch.randn(x.shape[0], self.noise_dim, device=x.device, dtype=x.dtype)
            fused = fused + self.noise_proj(noise)
        base_expr = self.control_decoder(cell_latent)
        cell_delta = self.cell_delta_decoder(fused)
        global_delta = self.global_delta_decoder(pert_latent)
        gate = self.residual_gate(torch.cat([cell_latent, pert_latent], dim=-1))
        return base_expr + gate * (cell_delta + global_delta)


class MultiSourceLoRAPerturbationModel(nn.Module):
    def __init__(
        self,
        *,
        n_genes: int,
        pert_input_dims: list[int],
        hidden_dim: int,
        latent_dim: int,
        pert_latent_dim: int,
        noise_dim: int,
        low_rank: int,
        lora_rank: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.n_genes = n_genes
        self.noise_dim = noise_dim
        self.pert_latent_dim = pert_latent_dim

        self.cell_encoder = nn.Sequential(
            nn.LayerNorm(n_genes),
            nn.Linear(n_genes, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.control_encoder = nn.Sequential(
            nn.LayerNorm(n_genes),
            nn.Linear(n_genes, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.control_decoder = nn.Sequential(
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_genes),
        )
        self.source_adapters = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(input_dim),
                    LoRALinear(input_dim, hidden_dim, rank=lora_rank, dropout=dropout),
                    nn.GELU(),
                    LoRALinear(hidden_dim, pert_latent_dim, rank=max(1, lora_rank // 2), dropout=dropout),
                )
                for input_dim in pert_input_dims
            ]
        )
        self.source_score = nn.Sequential(
            nn.Linear(pert_latent_dim + latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.gene_score = nn.Sequential(
            nn.Linear(pert_latent_dim + latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.pert_context = nn.Sequential(
            nn.LayerNorm(pert_latent_dim + latent_dim),
            nn.Linear(pert_latent_dim + latent_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, pert_latent_dim),
        )
        self.delta_context = nn.Sequential(
            nn.LayerNorm((latent_dim * 2) + pert_latent_dim),
            nn.Linear((latent_dim * 2) + pert_latent_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.noise_proj = nn.Linear(noise_dim, latent_dim) if noise_dim > 0 else None
        self.delta_coeff = LoRALinear(latent_dim, low_rank, rank=max(1, lora_rank // 2), dropout=dropout, bias=True)
        self.delta_basis = nn.Parameter(torch.randn(n_genes, low_rank) * 0.02)
        self.global_delta_decoder = LowRankLinear(pert_latent_dim, n_genes, rank=low_rank, bias=True)
        self.control_residual = LowRankLinear(latent_dim, n_genes, rank=low_rank, bias=True)
        self.gene_gate = nn.Sequential(
            nn.Linear((latent_dim * 2) + pert_latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, n_genes),
            nn.Sigmoid(),
        )
        self.encoder = self.cell_encoder
        self.decoder = self.control_decoder

    def reconstruction_parameters(self):
        return (
            list(self.control_encoder.parameters())
            + list(self.control_decoder.parameters())
            + list(self.control_residual.parameters())
        )

    def aggregate_perturbation(self, x: torch.Tensor, gene_embs: list[torch.Tensor], gene_pert_idx) -> torch.Tensor:
        if gene_pert_idx is None:
            raise ValueError("gene_pert_idx is required for perturbation aggregation")
        if len(gene_embs) != len(self.source_adapters):
            raise ValueError("gene_embs and source_adapters length mismatch")
        cell_summary = self.cell_encoder(x).mean(dim=0, keepdim=True)
        source_latents = []
        source_scores = []
        for adapter, emb_matrix in zip(self.source_adapters, gene_embs):
            source_gene_latent = adapter(emb_matrix[gene_pert_idx])
            source_context = cell_summary.expand(source_gene_latent.shape[0], -1)
            score = self.source_score(torch.cat([source_gene_latent, source_context], dim=-1))
            source_latents.append(source_gene_latent)
            source_scores.append(score)
        source_stack = torch.stack(source_latents, dim=0)
        score_stack = torch.stack(source_scores, dim=0)
        source_weights = torch.softmax(score_stack, dim=0)
        mixed_gene_latent = (source_stack * source_weights).sum(dim=0)

        cell_context = cell_summary.expand(mixed_gene_latent.shape[0], -1)
        gene_weights = torch.softmax(
            self.gene_score(torch.cat([mixed_gene_latent, cell_context], dim=-1)).squeeze(-1),
            dim=0,
        ).unsqueeze(-1)
        pooled = (mixed_gene_latent * gene_weights).sum(dim=0, keepdim=True)
        return self.pert_context(torch.cat([pooled, cell_summary], dim=-1))

    def forward(self, x: torch.Tensor, gene_embs: list[torch.Tensor], gene_pert_idx):
        cell_latent = self.cell_encoder(x)
        ctrl_latent = self.control_encoder(x)
        base_expr = self.control_decoder(ctrl_latent) + self.control_residual(ctrl_latent)
        if gene_pert_idx is None:
            return base_expr

        pert_latent = self.aggregate_perturbation(x, gene_embs, gene_pert_idx).repeat(x.shape[0], 1)
        context = self.delta_context(torch.cat([cell_latent, ctrl_latent, pert_latent], dim=-1))
        if self.noise_proj is not None:
            noise = torch.randn(x.shape[0], self.noise_dim, device=x.device, dtype=x.dtype)
            context = context + self.noise_proj(noise)
        coeff = self.delta_coeff(context)
        cell_specific_delta = coeff @ self.delta_basis.T
        global_delta = self.global_delta_decoder(pert_latent)
        gate = self.gene_gate(torch.cat([cell_latent, ctrl_latent, pert_latent], dim=-1))
        return base_expr + gate * (cell_specific_delta + global_delta)


class SourcewiseLowRankResidualModel(nn.Module):
    def __init__(
        self,
        *,
        n_genes: int,
        pert_input_dims: list[int],
        hidden_dim: int,
        latent_dim: int,
        pert_latent_dim: int,
        noise_dim: int,
        low_rank: int,
        lora_rank: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.n_genes = n_genes
        self.noise_dim = noise_dim
        self.pert_latent_dim = pert_latent_dim
        self.num_sources = len(pert_input_dims)

        self.cell_encoder = nn.Sequential(
            nn.LayerNorm(n_genes),
            nn.Linear(n_genes, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.control_encoder = nn.Sequential(
            nn.LayerNorm(n_genes),
            nn.Linear(n_genes, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.control_decoder = nn.Sequential(
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_genes),
        )
        self.control_residual = LowRankLinear(latent_dim, n_genes, rank=low_rank, bias=True)

        self.source_adapters = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(input_dim),
                    LoRALinear(input_dim, hidden_dim, rank=lora_rank, dropout=dropout),
                    nn.GELU(),
                    LoRALinear(hidden_dim, pert_latent_dim, rank=max(1, lora_rank // 2), dropout=dropout),
                )
                for input_dim in pert_input_dims
            ]
        )
        self.source_scores = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(pert_latent_dim + latent_dim, hidden_dim),
                    nn.GELU(),
                    nn.Linear(hidden_dim, 1),
                )
                for _ in pert_input_dims
            ]
        )
        self.source_prior_heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(input_dim),
                    LowRankLinear(input_dim, n_genes, rank=max(8, min(low_rank, 64)), bias=True),
                )
                for input_dim in pert_input_dims
            ]
        )
        self.source_delta_contexts = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm((latent_dim * 2) + pert_latent_dim),
                    nn.Linear((latent_dim * 2) + pert_latent_dim, hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, latent_dim),
                )
                for _ in pert_input_dims
            ]
        )
        self.source_delta_coeffs = nn.ModuleList(
            [
                LoRALinear(latent_dim, low_rank, rank=max(1, lora_rank // 2), dropout=dropout, bias=True)
                for _ in pert_input_dims
            ]
        )
        self.source_delta_bases = nn.ParameterList(
            [nn.Parameter(torch.randn(n_genes, low_rank) * 0.02) for _ in pert_input_dims]
        )
        self.source_global_decoders = nn.ModuleList(
            [LowRankLinear(pert_latent_dim, n_genes, rank=low_rank, bias=True) for _ in pert_input_dims]
        )
        self.gene_gate = nn.Sequential(
            nn.Linear((latent_dim * 2) + pert_latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, n_genes),
        )
        self.prior_scale = nn.Parameter(torch.tensor(0.15))
        self.noise_proj = nn.Linear(noise_dim, latent_dim) if noise_dim > 0 else None
        self.encoder = self.control_encoder
        self.decoder = self.control_decoder

    def reconstruction_parameters(self):
        return (
            list(self.control_encoder.parameters())
            + list(self.control_decoder.parameters())
            + list(self.control_residual.parameters())
        )

    def _source_components(self, x: torch.Tensor, gene_embs: list[torch.Tensor], gene_pert_idx):
        if gene_pert_idx is None:
            raise ValueError("gene_pert_idx is required for perturbation aggregation")
        if len(gene_embs) != self.num_sources:
            raise ValueError("gene_embs and source modules length mismatch")

        cell_summary = self.cell_encoder(x).mean(dim=0, keepdim=True)
        source_latents = []
        source_scores = []
        source_priors = []
        for adapter, score_net, prior_net, emb_matrix in zip(
            self.source_adapters,
            self.source_scores,
            self.source_prior_heads,
            gene_embs,
        ):
            raw_source = emb_matrix[gene_pert_idx]
            latent = adapter(raw_source).mean(dim=0, keepdim=True)
            score = score_net(torch.cat([latent, cell_summary], dim=-1))
            prior = prior_net(raw_source).mean(dim=0, keepdim=True)
            source_latents.append(latent)
            source_scores.append(score)
            source_priors.append(prior)

        latent_stack = torch.cat(source_latents, dim=0)
        score_stack = torch.cat(source_scores, dim=0).squeeze(-1)
        prior_stack = torch.cat(source_priors, dim=0)
        weights = torch.softmax(score_stack, dim=0)
        pooled_pert = torch.sum(latent_stack * weights.unsqueeze(-1), dim=0, keepdim=True)
        pooled_prior = torch.sum(prior_stack * weights.unsqueeze(-1), dim=0, keepdim=True)
        pooled_prior = pooled_prior - pooled_prior.mean(dim=-1, keepdim=True)
        pooled_prior = pooled_prior / (pooled_prior.std(dim=-1, keepdim=True) + 1e-6)
        return latent_stack, weights, pooled_pert, pooled_prior

    def forward(self, x: torch.Tensor, gene_embs: list[torch.Tensor], gene_pert_idx):
        ctrl_latent = self.control_encoder(x)
        cell_latent = self.cell_encoder(x)
        base_expr = self.control_decoder(ctrl_latent) + self.control_residual(ctrl_latent)
        if gene_pert_idx is None:
            return base_expr

        latent_stack, weights, pooled_pert, pooled_prior = self._source_components(x, gene_embs, gene_pert_idx)
        pooled_pert_batch = pooled_pert.repeat(x.shape[0], 1)

        total_delta = 0.0
        for source_idx in range(self.num_sources):
            source_latent = latent_stack[source_idx : source_idx + 1].repeat(x.shape[0], 1)
            context = self.source_delta_contexts[source_idx](
                torch.cat([cell_latent, ctrl_latent, source_latent], dim=-1)
            )
            if self.noise_proj is not None:
                noise = torch.randn(x.shape[0], self.noise_dim, device=x.device, dtype=x.dtype)
                context = context + self.noise_proj(noise)
            coeff = self.source_delta_coeffs[source_idx](context)
            source_cell_delta = coeff @ self.source_delta_bases[source_idx].T
            source_global_delta = self.source_global_decoders[source_idx](source_latent)
            total_delta = total_delta + (weights[source_idx] * (source_cell_delta + source_global_delta))

        gate_logits = self.gene_gate(torch.cat([cell_latent, ctrl_latent, pooled_pert_batch], dim=-1))
        gate = torch.sigmoid(gate_logits + (self.prior_scale * pooled_prior.repeat(x.shape[0], 1)))
        return base_expr + gate * total_delta


class RetrievalPriorSourcewiseLowRankModel(nn.Module):
    def __init__(
        self,
        *,
        n_genes: int,
        pert_input_dims: list[int],
        hidden_dim: int,
        latent_dim: int,
        pert_latent_dim: int,
        noise_dim: int,
        low_rank: int,
        lora_rank: int,
        dropout: float,
        retrieval_topk: int = 8,
        retrieval_temperature: float = 0.2,
        retrieval_mode: str = "topk",
        retrieval_alpha: float = 1.5,
        learn_retrieval_alpha: bool = False,
        retrieval_alpha_min: float = 1.1,
        retrieval_alpha_max: float = 2.0,
        entmax_bisection_iterations: int = 50,
        signed_retrieval_mode: str = "none",
        signed_negative_ratio_max: float = 2.0,
        signed_negative_ratio_init: float = 0.05,
        signed_head_dim: int = 64,
        signed_correction_enabled: bool = True,
        signed_response_dim: int = 64,
        signed_negative_retrieval_alpha: float | None = None,
        signed_negative_retrieval_temperature: float | None = None,
        retrieval_confidence_gain_enabled: bool = False,
        retrieval_confidence_gain_min: float = 0.5,
        retrieval_confidence_gain_max: float = 1.5,
    ) -> None:
        super().__init__()
        self.n_genes = n_genes
        self.noise_dim = noise_dim
        self.pert_latent_dim = pert_latent_dim
        self.num_sources = len(pert_input_dims)
        self.retrieval_topk = retrieval_topk
        self.retrieval_temperature = retrieval_temperature
        self.retrieval_mode = str(retrieval_mode).lower()
        if self.retrieval_mode not in {"topk", "soft", "entmax"}:
            raise ValueError("retrieval_mode must be one of 'topk', 'soft', or 'entmax'")
        if self.retrieval_temperature <= 0:
            raise ValueError("retrieval_temperature must be positive")
        self.retrieval_alpha = float(retrieval_alpha)
        self.learn_retrieval_alpha = bool(learn_retrieval_alpha)
        self.retrieval_alpha_min = float(retrieval_alpha_min)
        self.retrieval_alpha_max = float(retrieval_alpha_max)
        self.entmax_bisection_iterations = int(entmax_bisection_iterations)
        self.signed_retrieval_mode = str(signed_retrieval_mode).lower()
        if self.signed_retrieval_mode not in {"none", "score_split", "dual_positive", "dual_signed", "residual_dual_signed"}:
            raise ValueError("signed_retrieval_mode must be one of 'none', 'score_split', 'dual_positive', 'dual_signed', or 'residual_dual_signed'")
        self.signed_negative_ratio_max = float(signed_negative_ratio_max)
        if self.signed_retrieval_mode == "residual_dual_signed" and signed_negative_ratio_max == 2.0:
            # v2's ratio is a bounded subtraction gate; legacy signed modes
            # retain their historical default of 2.0.
            self.signed_negative_ratio_max = 1.0
        self.signed_negative_ratio_init = float(signed_negative_ratio_init)
        self.signed_head_dim = int(signed_head_dim)
        self.signed_correction_enabled = bool(signed_correction_enabled)
        self.signed_response_dim = int(signed_response_dim)
        if self.signed_negative_ratio_max <= 0:
            raise ValueError("signed_negative_ratio_max must be positive")
        if not 0.0 <= self.signed_negative_ratio_init < self.signed_negative_ratio_max:
            raise ValueError("signed_negative_ratio_init must be in [0, signed_negative_ratio_max)")
        if self.signed_head_dim < 1:
            raise ValueError("signed_head_dim must be positive")
        if self.signed_response_dim < 1:
            raise ValueError("signed_response_dim must be positive")
        # S3: an independently sparse/dense Entmax setting for the negative
        # (signed) branch. Diagnosed by run a98c7a7c128e7e440
        # (root-cause investigation of S1/S2's negative-branch collapse):
        # sharing alpha=1.5/temperature=0.2 with the positive branch produced
        # negative_support_size == 1 for ~100% of ~2800 queries across every
        # S1/S2 fold, while the signed-ridge oracle needs 26-39 donors on
        # K562/RPE1. None keeps the legacy shared-scale behavior exactly.
        self.signed_negative_retrieval_alpha = (
            float(signed_negative_retrieval_alpha) if signed_negative_retrieval_alpha is not None else None
        )
        if self.signed_negative_retrieval_alpha is not None and not (1.0 < self.signed_negative_retrieval_alpha <= 2.0):
            raise ValueError("signed_negative_retrieval_alpha must be in (1, 2] when set")
        self.signed_negative_retrieval_temperature = (
            float(signed_negative_retrieval_temperature) if signed_negative_retrieval_temperature is not None else None
        )
        if self.signed_negative_retrieval_temperature is not None and self.signed_negative_retrieval_temperature <= 0:
            raise ValueError("signed_negative_retrieval_temperature must be positive when set")
        if not 1.0 < self.retrieval_alpha <= 2.0:
            raise ValueError("retrieval_alpha must be in (1, 2]")
        if not 1.0 < self.retrieval_alpha_min < self.retrieval_alpha_max <= 2.0:
            raise ValueError("retrieval alpha bounds must satisfy 1 < min < max <= 2")
        if self.entmax_bisection_iterations < 1:
            raise ValueError("entmax_bisection_iterations must be positive")
        if self.learn_retrieval_alpha:
            if not self.retrieval_alpha_min <= self.retrieval_alpha <= self.retrieval_alpha_max:
                raise ValueError("learned retrieval_alpha must start within its configured bounds")
            initial_fraction = (
                (self.retrieval_alpha - self.retrieval_alpha_min)
                / (self.retrieval_alpha_max - self.retrieval_alpha_min)
            )
            initial_fraction = min(max(initial_fraction, 1e-4), 1.0 - 1e-4)
            initial_logit = math.log(initial_fraction / (1.0 - initial_fraction))
            self.retrieval_alpha_unconstrained = nn.Parameter(torch.tensor(initial_logit))
        else:
            self.register_parameter("retrieval_alpha_unconstrained", None)
        self.uses_perturbation_bank = True

        self.cell_encoder = nn.Sequential(
            nn.LayerNorm(n_genes),
            nn.Linear(n_genes, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.control_encoder = nn.Sequential(
            nn.LayerNorm(n_genes),
            nn.Linear(n_genes, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.control_decoder = nn.Sequential(
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_genes),
        )
        self.control_residual = LowRankLinear(latent_dim, n_genes, rank=low_rank, bias=True)

        self.source_adapters = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(input_dim),
                    LoRALinear(input_dim, hidden_dim, rank=lora_rank, dropout=dropout),
                    nn.GELU(),
                    LoRALinear(hidden_dim, pert_latent_dim, rank=max(1, lora_rank // 2), dropout=dropout),
                )
                for input_dim in pert_input_dims
            ]
        )
        self.source_scores = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(pert_latent_dim + latent_dim, hidden_dim),
                    nn.GELU(),
                    nn.Linear(hidden_dim, 1),
                )
                for _ in pert_input_dims
            ]
        )
        self.source_prior_heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(input_dim),
                    LowRankLinear(input_dim, n_genes, rank=max(8, min(low_rank, 64)), bias=True),
                )
                for input_dim in pert_input_dims
            ]
        )
        self.source_delta_contexts = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm((latent_dim * 2) + pert_latent_dim),
                    nn.Linear((latent_dim * 2) + pert_latent_dim, hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, latent_dim),
                )
                for _ in pert_input_dims
            ]
        )
        self.source_delta_coeffs = nn.ModuleList(
            [
                LoRALinear(latent_dim, low_rank, rank=max(1, lora_rank // 2), dropout=dropout, bias=True)
                for _ in pert_input_dims
            ]
        )
        self.source_delta_bases = nn.ParameterList(
            [nn.Parameter(torch.randn(n_genes, low_rank) * 0.02) for _ in pert_input_dims]
        )
        self.source_global_decoders = nn.ModuleList(
            [LowRankLinear(pert_latent_dim, n_genes, rank=low_rank, bias=True) for _ in pert_input_dims]
        )
        if self.signed_retrieval_mode != "none":
            # The ratio gate deliberately uses the already-computed query
            # source representations and source mixture weights.  Keeping the
            # positive scale as the existing global retrieval scale avoids a
            # three-way scale ambiguity between gamma, g+, and g-.
            signed_context_dim = (self.num_sources * pert_latent_dim) + self.num_sources
            self.signed_negative_ratio_gate = nn.Sequential(
                nn.LayerNorm(signed_context_dim),
                nn.Linear(signed_context_dim, 64),
                nn.GELU(),
                nn.Linear(64, 1),
            )
            final_gate = self.signed_negative_ratio_gate[-1]
            nn.init.zeros_(final_gate.weight)
            init_fraction = min(max(self.signed_negative_ratio_init / self.signed_negative_ratio_max, 1e-5), 1.0 - 1e-5)
            nn.init.constant_(final_gate.bias, math.log(init_fraction / (1.0 - init_fraction)))
            if self.signed_retrieval_mode in {"dual_positive", "dual_signed"}:
                self.signed_positive_queries = nn.ModuleList(
                    [nn.Linear(pert_latent_dim, self.signed_head_dim, bias=False) for _ in pert_input_dims]
                )
                self.signed_positive_keys = nn.ModuleList(
                    [nn.Linear(pert_latent_dim, self.signed_head_dim, bias=False) for _ in pert_input_dims]
                )
                if self.signed_retrieval_mode == "dual_signed":
                    self.signed_negative_queries = nn.ModuleList(
                        [nn.Linear(pert_latent_dim, self.signed_head_dim, bias=False) for _ in pert_input_dims]
                    )
                    self.signed_negative_keys = nn.ModuleList(
                        [nn.Linear(pert_latent_dim, self.signed_head_dim, bias=False) for _ in pert_input_dims]
                    )
                else:
                    self.signed_negative_queries = None
                    self.signed_negative_keys = None
                self._initialize_signed_relation_heads()
            else:
                self.signed_positive_queries = None
                self.signed_positive_keys = None
                self.signed_negative_queries = None
                self.signed_negative_keys = None
            if self.signed_retrieval_mode == "residual_dual_signed":
                # The positive branch deliberately reuses source_adapters and
                # source_scores.  Only this response-conditioned negative head
                # is new, preserving the exact legacy E2 positive geometry.
                response_dim = self.signed_response_dim
                self.signed_response_encoder = nn.Sequential(
                    nn.LayerNorm(n_genes),
                    nn.Linear(n_genes, response_dim),
                    nn.GELU(),
                )
                signed_input_dim = (2 * self.pert_latent_dim) + (3 * response_dim)
                self.signed_negative_scorer = nn.Sequential(
                    nn.Linear(signed_input_dim, max(64, hidden_dim)),
                    nn.GELU(),
                    nn.Linear(max(64, hidden_dim), 1),
                )
            else:
                self.signed_response_encoder = None
                self.signed_negative_scorer = None
        else:
            self.signed_negative_ratio_gate = None
            self.signed_positive_queries = None
            self.signed_positive_keys = None
            self.signed_negative_queries = None
            self.signed_negative_keys = None
            self.signed_response_encoder = None
            self.signed_negative_scorer = None
        self.gene_gate = nn.Sequential(
            nn.Linear((latent_dim * 2) + pert_latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, n_genes),
        )
        self.prior_scale = nn.Parameter(torch.tensor(0.12))
        self.retrieved_delta_scale = nn.Parameter(torch.tensor(0.55))
        self.retrieval_confidence_gain_enabled = bool(retrieval_confidence_gain_enabled)
        self.retrieval_confidence_gain_min = float(retrieval_confidence_gain_min)
        self.retrieval_confidence_gain_max = float(retrieval_confidence_gain_max)
        if self.retrieval_confidence_gain_enabled:
            if self.retrieval_confidence_gain_min <= 0 or self.retrieval_confidence_gain_max <= self.retrieval_confidence_gain_min:
                raise ValueError(
                    "retrieval_confidence_gain_max must exceed retrieval_confidence_gain_min > 0"
                )
            # A 3-feature linear gate, zero-initialized so sigmoid(0)=0.5 starts
            # the gain at the midpoint of [min, max] and leaves the model
            # equivalent to the ungated baseline until training moves it.
            self.retrieval_confidence_gain_head = nn.Linear(3, 1)
            with torch.no_grad():
                self.retrieval_confidence_gain_head.weight.zero_()
                self.retrieval_confidence_gain_head.bias.zero_()
        else:
            self.retrieval_confidence_gain_head = None
        self.noise_proj = nn.Linear(noise_dim, latent_dim) if noise_dim > 0 else None
        self.encoder = self.control_encoder
        self.decoder = self.control_decoder

    def reconstruction_parameters(self):
        return (
            list(self.control_encoder.parameters())
            + list(self.control_decoder.parameters())
            + list(self.control_residual.parameters())
        )

    def _retrieval_confidence_gain(self, retrieval_debug: dict[str, object]) -> torch.Tensor | float:
        """Bounded, query-conditioned multiplier on the retrieved-delta scale.

        Uses only quantities already computed by retrieval (support size,
        effective neighbor count, response disagreement) as fixed features, so
        no gradient flows back into the retrieval attention itself -- only the
        small gate head is fit. Diffuse, disagreeing retrievals (large
        effective-neighbor-count/response-disagreement, as seen in the
        dominant "ranking"-failure population) can this way learn a smaller
        amplitude than sharp, well-supported ones, instead of sharing one
        global scale for every query.
        """
        if self.retrieval_confidence_gain_head is None:
            return 1.0
        reference = self.retrieved_delta_scale
        support_size = float(retrieval_debug.get("support_size", 0) or 0)
        effective_neighbor_count = float(retrieval_debug.get("effective_neighbor_count", 0.0) or 0.0)
        response_disagreement = float(retrieval_debug.get("response_disagreement", 0.0) or 0.0)
        features = torch.tensor(
            [
                math.log1p(max(support_size, 0.0)),
                math.log1p(max(effective_neighbor_count, 0.0)),
                response_disagreement,
            ],
            dtype=reference.dtype,
            device=reference.device,
        )
        gate = torch.sigmoid(self.retrieval_confidence_gain_head(features)).squeeze(-1)
        span = self.retrieval_confidence_gain_max - self.retrieval_confidence_gain_min
        return self.retrieval_confidence_gain_min + span * gate

    def metric_learning_parameters(self):
        parameters = list(self.source_adapters.parameters()) + list(self.source_scores.parameters())
        if self.signed_retrieval_mode != "none":
            parameters.extend(self.signed_negative_ratio_gate.parameters())
            for module in (
                self.signed_positive_queries,
                self.signed_positive_keys,
                self.signed_negative_queries,
                self.signed_negative_keys,
            ):
                if module is not None:
                    parameters.extend(module.parameters())
            if self.signed_response_encoder is not None:
                parameters.extend(self.signed_response_encoder.parameters())
            if self.signed_negative_scorer is not None:
                parameters.extend(self.signed_negative_scorer.parameters())
        return parameters

    def positive_retrieval_parameters(self):
        """Parameters that define the legacy (C0/E2) positive retrieval."""
        return list(self.source_adapters.parameters()) + list(self.source_scores.parameters())

    def signed_residual_parameters(self):
        modules = (
            self.signed_negative_scorer,
            self.signed_response_encoder,
            self.signed_negative_ratio_gate,
        )
        return [p for module in modules if module is not None for p in module.parameters()]

    def set_signed_correction_enabled(self, enabled: bool = True) -> None:
        """Enable/disable subtraction without changing positive retrieval."""
        self.signed_correction_enabled = bool(enabled)

    @staticmethod
    def _aggregate_bank_latents(
        adapter: nn.Module,
        emb_matrix: torch.Tensor,
        bank_gene_pert_idx: torch.Tensor,
        bank_gene_pert_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode a padded bank row by averaging its valid genes.

        One-dimensional indices retain the legacy single-gene behavior.  Rows
        with an empty mask safely produce a zero latent rather than indexing a
        padding sentinel.
        """
        if bank_gene_pert_idx.ndim == 1:
            return adapter(emb_matrix[bank_gene_pert_idx])
        if bank_gene_pert_idx.ndim != 2:
            raise ValueError("bank_gene_pert_idx must be one- or two-dimensional")
        safe_idx = bank_gene_pert_idx.clamp_min(0)
        encoded = adapter(emb_matrix[safe_idx])
        if bank_gene_pert_mask is None:
            mask = bank_gene_pert_idx.ge(0)
        else:
            mask = bank_gene_pert_mask.to(device=encoded.device, dtype=torch.bool)
            if mask.shape != bank_gene_pert_idx.shape:
                raise ValueError("bank_gene_pert_mask must match bank_gene_pert_idx")
        weights = mask.to(encoded.dtype).unsqueeze(-1)
        return (encoded * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)

    def _initialize_signed_relation_heads(self) -> None:
        """Start dual heads near the existing cosine score geometry."""
        modules = [self.signed_positive_queries, self.signed_positive_keys]
        if self.signed_negative_queries is not None and self.signed_negative_keys is not None:
            modules.extend([self.signed_negative_queries, self.signed_negative_keys])
        for module_list in modules:
            for module in module_list:
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.in_features == module.out_features:
                    nn.init.eye_(module.weight)
        if self.signed_negative_keys is not None:
            for module in self.signed_negative_keys:
                if module.in_features == module.out_features:
                    with torch.no_grad():
                        module.weight.mul_(-1.0)

    def _signed_negative_ratio(
        self,
        latent_stack: torch.Tensor,
        source_weights: torch.Tensor,
    ) -> torch.Tensor:
        if self.signed_negative_ratio_gate is None or not self.signed_correction_enabled:
            return source_weights.new_zeros(())
        context = torch.cat([latent_stack.reshape(-1), source_weights.reshape(-1)], dim=0).unsqueeze(0)
        return self.signed_negative_ratio_max * torch.sigmoid(self.signed_negative_ratio_gate(context)).squeeze()

    def _signed_relation_scores(
        self,
        *,
        gene_embs: list[torch.Tensor],
        query_gene_pert_idx,
        bank_gene_pert_idx: torch.Tensor,
        source_weights: torch.Tensor,
        branch: str,
        bank_gene_pert_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if branch == "positive":
            query_heads = self.signed_positive_queries
            bank_heads = self.signed_positive_keys
        else:
            query_heads = self.signed_negative_queries
            bank_heads = self.signed_negative_keys
        if query_heads is None or bank_heads is None:
            raise RuntimeError(f"signed relation branch {branch!r} is not initialized")
        similarity = None
        for source_idx, (adapter, emb_matrix, query_head, bank_head) in enumerate(
            zip(self.source_adapters, gene_embs, query_heads, bank_heads)
        ):
            query_latent = adapter(emb_matrix[query_gene_pert_idx]).mean(dim=0, keepdim=True)
            bank_latent = self._aggregate_bank_latents(
                adapter, emb_matrix, bank_gene_pert_idx, bank_gene_pert_mask
            )
            query_projected = F.normalize(query_head(query_latent), dim=-1)
            bank_projected = F.normalize(bank_head(bank_latent), dim=-1)
            source_similarity = torch.matmul(bank_projected, query_projected.T).squeeze(-1)
            weighted = source_weights[source_idx] * source_similarity
            similarity = weighted if similarity is None else similarity + weighted
        return similarity

    def _residual_negative_scores(
        self,
        *,
        query_semantic: torch.Tensor,
        positive_delta: torch.Tensor,
        gene_embs: list[torch.Tensor],
        query_gene_pert_idx,
        bank_gene_pert_idx: torch.Tensor,
        bank_gene_pert_mask: torch.Tensor | None,
        bank_deltas: torch.Tensor,
        source_weights: torch.Tensor,
    ) -> torch.Tensor:
        """Score negative donors from query/bank semantics and response encodings."""
        if self.signed_negative_scorer is None or self.signed_response_encoder is None:
            return bank_deltas.new_zeros(bank_deltas.shape[0])
        bank_sources = []
        for adapter, emb_matrix in zip(self.source_adapters, gene_embs):
            bank_sources.append(
                self._aggregate_bank_latents(
                    adapter, emb_matrix, bank_gene_pert_idx, bank_gene_pert_mask
                )
            )
        bank_semantic = torch.stack(
            [source_weights[idx] * values for idx, values in enumerate(bank_sources)], dim=0
        ).sum(dim=0)
        query_response = self.signed_response_encoder(positive_delta)
        bank_response = self.signed_response_encoder(bank_deltas)
        query_semantic = query_semantic.reshape(1, -1)
        q_sem = query_semantic.expand(bank_semantic.shape[0], -1)
        q_resp = query_response.reshape(1, -1).expand(bank_response.shape[0], -1)
        interaction = q_resp * bank_response
        features = torch.cat(
            [q_sem, bank_semantic, q_resp, bank_response, interaction], dim=-1
        )
        return self.signed_negative_scorer(features).squeeze(-1)

    @staticmethod
    def _masked_entmax(
        logits: torch.Tensor,
        valid_mask: torch.Tensor,
        *,
        alpha: torch.Tensor,
        temperature: float,
        n_iter: int,
    ) -> torch.Tensor:
        if logits.ndim != 1 or valid_mask.ndim != 1 or logits.shape[0] != valid_mask.shape[0]:
            raise ValueError("signed Entmax logits and mask must be matching one-dimensional vectors")
        weights = torch.zeros_like(logits)
        if not bool(valid_mask.any().item()):
            return weights
        selected = entmax_bisect(
            logits[valid_mask] / temperature,
            alpha=alpha,
            dim=0,
            n_iter=n_iter,
        )
        return weights.masked_scatter(valid_mask, selected)

    def _retrieve_signed_delta_prior(
        self,
        *,
        similarity: torch.Tensor,
        gene_embs: list[torch.Tensor],
        query_gene_pert_idx,
        bank_gene_pert_idx: torch.Tensor,
        bank_deltas: torch.Tensor,
        source_weights: torch.Tensor,
        latent_stack: torch.Tensor,
        bank_valid_mask: torch.Tensor | None,
        bank_gene_pert_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, object]]:
        valid_mask = (
            bank_valid_mask.bool()
            if bank_valid_mask is not None
            else torch.ones_like(similarity, dtype=torch.bool)
        )
        alpha = self.current_retrieval_alpha()
        if self.signed_retrieval_mode == "score_split":
            positive_scores = similarity
            negative_scores = -similarity
            positive_mask = valid_mask & (similarity > 0)
            negative_mask = valid_mask & (similarity < 0)
        elif self.signed_retrieval_mode == "dual_positive":
            positive_scores = self._signed_relation_scores(
                gene_embs=gene_embs,
                query_gene_pert_idx=query_gene_pert_idx,
                bank_gene_pert_idx=bank_gene_pert_idx,
                source_weights=source_weights,
                branch="positive",
                bank_gene_pert_mask=bank_gene_pert_mask,
            )
            negative_scores = torch.zeros_like(positive_scores)
            positive_mask = valid_mask
            negative_mask = torch.zeros_like(valid_mask)
        elif self.signed_retrieval_mode == "dual_signed":
            positive_scores = self._signed_relation_scores(
                gene_embs=gene_embs,
                query_gene_pert_idx=query_gene_pert_idx,
                bank_gene_pert_idx=bank_gene_pert_idx,
                source_weights=source_weights,
                branch="positive",
                bank_gene_pert_mask=bank_gene_pert_mask,
            )
            negative_scores = self._signed_relation_scores(
                gene_embs=gene_embs,
                query_gene_pert_idx=query_gene_pert_idx,
                bank_gene_pert_idx=bank_gene_pert_idx,
                source_weights=source_weights,
                branch="negative",
                bank_gene_pert_mask=bank_gene_pert_mask,
            )
            positive_mask = valid_mask
            negative_mask = valid_mask
        elif self.signed_retrieval_mode == "residual_dual_signed":
            # Positive scores are exactly the legacy E2 scores.  No additional
            # query/key projections are introduced on this branch.
            positive_scores = similarity
            positive_mask = valid_mask
            negative_mask = valid_mask
        else:
            raise RuntimeError(f"unsupported signed retrieval mode: {self.signed_retrieval_mode}")

        positive_weights = self._masked_entmax(
            positive_scores,
            positive_mask,
            alpha=alpha,
            temperature=self.retrieval_temperature,
            n_iter=self.entmax_bisection_iterations,
        )
        if self.signed_retrieval_mode == "residual_dual_signed":
            positive_retrieved = torch.matmul(positive_weights.unsqueeze(0), bank_deltas)
            query_semantic = torch.sum(latent_stack * source_weights.unsqueeze(-1), dim=0)
            negative_scores = self._residual_negative_scores(
                query_semantic=query_semantic,
                positive_delta=positive_retrieved,
                gene_embs=gene_embs,
                query_gene_pert_idx=query_gene_pert_idx,
                bank_gene_pert_idx=bank_gene_pert_idx,
                bank_gene_pert_mask=bank_gene_pert_mask,
                bank_deltas=bank_deltas,
                source_weights=source_weights,
            )
        negative_alpha = (
            torch.as_tensor(
                self.signed_negative_retrieval_alpha, dtype=alpha.dtype, device=alpha.device
            )
            if self.signed_negative_retrieval_alpha is not None
            else alpha
        )
        negative_temperature = (
            self.signed_negative_retrieval_temperature
            if self.signed_negative_retrieval_temperature is not None
            else self.retrieval_temperature
        )
        negative_weights = self._masked_entmax(
            negative_scores,
            negative_mask,
            alpha=negative_alpha,
            temperature=negative_temperature,
            n_iter=self.entmax_bisection_iterations,
        )
        negative_ratio = self._signed_negative_ratio(latent_stack, source_weights)
        if self.signed_retrieval_mode == "residual_dual_signed" and not self.signed_correction_enabled:
            negative_weights = torch.zeros_like(negative_weights)
            negative_ratio = negative_ratio * 0.0
        net_weights = positive_weights - (negative_ratio * negative_weights)
        retrieved = torch.matmul(net_weights.unsqueeze(0), bank_deltas)
        positive_retrieved = torch.matmul(positive_weights.unsqueeze(0), bank_deltas)
        negative_retrieved = torch.matmul(negative_weights.unsqueeze(0), bank_deltas)
        positive_support = positive_weights > 0
        negative_support = negative_weights > 0
        net_support = net_weights.abs() > 1e-8
        positive_norm = positive_retrieved.norm().clamp_min(1e-8)
        negative_norm = negative_retrieved.norm().clamp_min(1e-8)
        branch_overlap = (
            torch.sum(positive_weights * negative_weights)
            / (positive_weights.norm() * negative_weights.norm()).clamp_min(1e-8)
            if bool(positive_support.any().item()) and bool(negative_support.any().item())
            else positive_weights.new_zeros(())
        )
        branch_cosine = F.cosine_similarity(positive_retrieved, negative_retrieved, dim=1, eps=1e-8).mean()
        negative_support_probs = negative_weights[negative_support]
        negative_weight_entropy = (
            -(negative_support_probs * negative_support_probs.clamp_min(1e-8).log()).sum()
            if bool(negative_support.any().item())
            else negative_weights.sum() * 0.0
        )
        debug = {
            "retrieval_mode": self.signed_retrieval_mode,
            "retrieval_temperature": self.retrieval_temperature,
            "retrieval_alpha": float(alpha.detach().item()),
            "negative_retrieval_alpha": float(negative_alpha.detach().item()),
            "negative_retrieval_temperature": float(negative_temperature),
            # Gradient-bearing raw (pre-entmax) negative score, full bank
            # length -- used by _pretrain_signed_negative_prior's pairwise
            # rank-consistency loss (Stage B's mechanism ported to this
            # branch). Never detached/serialized directly.
            "negative_raw_scores_tensor": negative_scores,
            "negative_weight_entropy_tensor": negative_weight_entropy,
            "negative_weight_entropy": float(negative_weight_entropy.detach().item()),
            "full_bank_weights": net_weights.detach(),
            "full_bank_coefficients": net_weights.detach(),
            "positive_full_bank_weights": positive_weights.detach(),
            "negative_full_bank_weights": negative_weights.detach(),
            # Keep a private gradient-bearing view for S2 oracle
            # supervision; the public diagnostic fields above remain detached
            # so they can be serialized directly to JSON.
            "negative_full_bank_weights_tensor": negative_weights,
            "positive_support_size": int(positive_support.sum().item()),
            "negative_support_size": int(negative_support.sum().item()),
            "support_size": int(net_support.sum().item()),
            "positive_max_weight": float(positive_weights.max().detach().item()) if positive_weights.numel() else 0.0,
            "negative_max_weight": float(negative_weights.max().detach().item()) if negative_weights.numel() else 0.0,
            "negative_ratio": float(negative_ratio.detach().item()),
            "negative_ratio_tensor": negative_ratio,
            "positive_norm": float(positive_norm.detach().item()),
            "negative_norm": float(negative_ratio.detach().item() * negative_norm.detach().item()),
            "branch_overlap": float(branch_overlap.detach().item()),
            "branch_response_cosine": float(branch_cosine.detach().item()),
            "signed_overlap_penalty": negative_ratio * branch_overlap,
            "negative_branch_empty": not bool(negative_support.any().item()),
            "positive_branch_empty": not bool(positive_support.any().item()),
            "excluded_count": int((~valid_mask).sum().item()),
            "used_exclusion": bank_valid_mask is not None,
        }
        top_k = min(8, int(net_support.sum().item()))
        if top_k:
            _, top_indices = torch.topk(net_weights.abs(), k=top_k)
            debug["top_indices"] = [int(idx) for idx in top_indices.detach().cpu().tolist()]
            debug["attention_weights"] = [float(net_weights[idx].detach().item()) for idx in top_indices]
        else:
            debug["top_indices"] = []
            debug["attention_weights"] = []
        return retrieved, None, debug

    def set_metric_learning_frozen(self, frozen: bool = True) -> None:
        for parameter in self.metric_learning_parameters():
            parameter.requires_grad_(not frozen)

    def current_retrieval_alpha(self) -> torch.Tensor:
        """Return the fixed or globally learned entmax alpha."""
        if self.retrieval_alpha_unconstrained is None:
            return torch.as_tensor(
                self.retrieval_alpha,
                dtype=self.retrieved_delta_scale.dtype,
                device=self.retrieved_delta_scale.device,
            )
        fraction = torch.sigmoid(self.retrieval_alpha_unconstrained)
        return self.retrieval_alpha_min + (
            (self.retrieval_alpha_max - self.retrieval_alpha_min) * fraction
        )

    def encode_bank_retrieval_keys(
        self,
        *,
        gene_embs: list[torch.Tensor],
        bank_gene_pert_idx: torch.Tensor,
        bank_gene_pert_mask: torch.Tensor | None = None,
        control_x: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if bank_gene_pert_idx.numel() == 0:
            return torch.zeros((0, self.pert_latent_dim), device=bank_gene_pert_idx.device)
        if len(gene_embs) != self.num_sources:
            raise ValueError("gene_embs and source modules length mismatch")

        source_latents = []
        source_scores = []
        if control_x is not None:
            # Metric pretraining optimizes retrieval adapters/scores only.
            # Detaching avoids accumulating unused control-encoder gradients.
            cell_summary = self.cell_encoder(control_x).mean(dim=0, keepdim=True).detach()
            cell_summary = cell_summary.repeat(bank_gene_pert_idx.shape[0], 1)
        else:
            cell_summary = None

        for adapter, score_net, emb_matrix in zip(
            self.source_adapters,
            self.source_scores,
            gene_embs,
        ):
            latent = self._aggregate_bank_latents(
                adapter, emb_matrix, bank_gene_pert_idx, bank_gene_pert_mask
            )
            source_latents.append(latent)
            if cell_summary is not None:
                score = score_net(torch.cat([latent, cell_summary], dim=-1))
                source_scores.append(score)

        latent_stack = torch.stack(source_latents, dim=1)
        if source_scores:
            score_stack = torch.cat(source_scores, dim=1)
            weights = torch.softmax(score_stack, dim=1)
        else:
            weights = torch.full(
                (bank_gene_pert_idx.shape[0], self.num_sources),
                1.0 / max(self.num_sources, 1),
                device=latent_stack.device,
                dtype=latent_stack.dtype,
            )
        pooled = torch.sum(latent_stack * weights.unsqueeze(-1), dim=1)
        return F.normalize(pooled, dim=-1)

    def bank_retrieval_similarity_matrix(
        self,
        *,
        gene_embs: list[torch.Tensor],
        bank_gene_pert_idx: torch.Tensor,
        bank_gene_pert_mask: torch.Tensor | None = None,
        control_x: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return the exact query-weighted sourcewise scores used at retrieval."""
        if bank_gene_pert_idx.numel() == 0:
            return torch.zeros((0, 0), device=bank_gene_pert_idx.device)
        if len(gene_embs) != self.num_sources:
            raise ValueError("gene_embs and source modules length mismatch")

        if control_x is not None:
            cell_summary = self.cell_encoder(control_x).mean(dim=0, keepdim=True).detach()
        else:
            latent_dim = self.source_scores[0][0].in_features - self.pert_latent_dim
            cell_summary = torch.zeros(
                (1, latent_dim),
                dtype=gene_embs[0].dtype,
                device=gene_embs[0].device,
            )
        cell_summary = cell_summary.repeat(bank_gene_pert_idx.shape[0], 1)

        source_similarities = []
        source_score_logits = []
        for adapter, score_net, emb_matrix in zip(
            self.source_adapters,
            self.source_scores,
            gene_embs,
        ):
            latent = self._aggregate_bank_latents(
                adapter, emb_matrix, bank_gene_pert_idx, bank_gene_pert_mask
            )
            normalized = F.normalize(latent, dim=-1)
            source_similarities.append(torch.matmul(normalized, normalized.T))
            source_score_logits.append(
                score_net(torch.cat([latent, cell_summary], dim=-1))
            )

        # source_weights[q, r] is precisely the weight used when bank item q
        # acts as the leave-one-out query in _retrieve_delta_prior.
        source_weights = torch.softmax(torch.cat(source_score_logits, dim=1), dim=1)
        similarity_stack = torch.stack(source_similarities, dim=1)
        return torch.sum(similarity_stack * source_weights.unsqueeze(-1), dim=1)

    def _source_components(self, x: torch.Tensor, gene_embs: list[torch.Tensor], gene_pert_idx):
        if gene_pert_idx is None:
            raise ValueError("gene_pert_idx is required for perturbation aggregation")
        if len(gene_embs) != self.num_sources:
            raise ValueError("gene_embs and source modules length mismatch")

        cell_summary = self.cell_encoder(x).mean(dim=0, keepdim=True)
        source_latents = []
        source_scores = []
        source_priors = []
        for adapter, score_net, prior_net, emb_matrix in zip(
            self.source_adapters,
            self.source_scores,
            self.source_prior_heads,
            gene_embs,
        ):
            raw_source = emb_matrix[gene_pert_idx]
            latent = adapter(raw_source).mean(dim=0, keepdim=True)
            score = score_net(torch.cat([latent, cell_summary], dim=-1))
            prior = prior_net(raw_source).mean(dim=0, keepdim=True)
            source_latents.append(latent)
            source_scores.append(score)
            source_priors.append(prior)

        latent_stack = torch.cat(source_latents, dim=0)
        score_stack = torch.cat(source_scores, dim=0).squeeze(-1)
        prior_stack = torch.cat(source_priors, dim=0)
        weights = torch.softmax(score_stack, dim=0)
        pooled_pert = torch.sum(latent_stack * weights.unsqueeze(-1), dim=0, keepdim=True)
        pooled_prior = torch.sum(prior_stack * weights.unsqueeze(-1), dim=0, keepdim=True)
        pooled_prior = pooled_prior - pooled_prior.mean(dim=-1, keepdim=True)
        pooled_prior = pooled_prior / (pooled_prior.std(dim=-1, keepdim=True) + 1e-6)
        return latent_stack, weights, pooled_pert, pooled_prior

    def enable_target_self_knockdown(
        self,
        *,
        pert_gene_expr_idx: torch.Tensor,
        bank_self_rho: torch.Tensor,
        ctrl_mean: torch.Tensor,
    ) -> None:
        """Write a retrieved self-knockdown at the query's own target gene.

        The retrieved prior's entry at the query target gene a is replaced by
        s * (sum_b w_b * rho_b) * ctrl_mean[a], where w are the retrieval
        weights over the bank, rho_b is bank item b's relative self-knockdown
        (self effect / control expression of b's target) and s is a learned
        scale. Unmeasured query targets (pert_gene_expr_idx == -1) are left
        unchanged.
        """
        self.register_buffer("ta_pert_gene_expr_idx", pert_gene_expr_idx.long().clone())
        self.register_buffer("ta_bank_self_rho", bank_self_rho.float().clone())
        self.register_buffer("ta_ctrl_mean", ctrl_mean.float().clone())
        self.ta_self_scale = nn.Parameter(torch.tensor(1.0))
        self.target_self_knockdown = True

    def _retrieve_delta_prior(self, **kwargs) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, object]]:
        self._last_full_bank_weights = None
        retrieved, support, debug = self._retrieve_delta_prior_untargeted(**kwargs)
        if not getattr(self, "target_self_knockdown", False):
            return retrieved, support, debug
        weights = self._last_full_bank_weights
        if weights is None or weights.numel() != self.ta_bank_self_rho.numel():
            return retrieved, support, debug
        query_idx = kwargs["query_gene_pert_idx"]
        query_idx = torch.as_tensor(query_idx, device=retrieved.device).reshape(-1)
        expr_idx = self.ta_pert_gene_expr_idx[query_idx]
        expr_idx = expr_idx[expr_idx >= 0]
        if expr_idx.numel() == 0:
            return retrieved, support, debug
        rho = torch.dot(weights, self.ta_bank_self_rho)
        retrieved = retrieved.clone()
        retrieved[0, expr_idx] = self.ta_self_scale * rho * self.ta_ctrl_mean[expr_idx]
        debug["target_self_knockdown_rho"] = float(rho.detach().item())
        return retrieved, support, debug

    def _retrieve_delta_prior_untargeted(
        self,
        *,
        gene_embs: list[torch.Tensor],
        query_gene_pert_idx,
        bank_gene_pert_idx: torch.Tensor | None,
        bank_deltas: torch.Tensor | None,
        source_weights: torch.Tensor,
        latent_stack: torch.Tensor | None = None,
        bank_valid_mask: torch.Tensor | None = None,
        bank_gene_pert_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, object]]:
        if bank_gene_pert_idx is None or bank_deltas is None or bank_gene_pert_idx.numel() == 0:
            zero_delta = torch.zeros(
                (1, self.n_genes),
                device=source_weights.device,
                dtype=source_weights.dtype,
            )
            return zero_delta, None, {
                "top_indices": [],
                "attention_weights": [],
                "full_bank_weights": torch.empty(0, device=source_weights.device),
                "support_size": 0,
                "max_weight": 0.0,
                "weight_entropy": 0.0,
                "effective_neighbor_count": 0.0,
                "response_disagreement": 0.0,
                "self_match_would_have_occurred": False,
                "excluded_count": 0,
                "used_exclusion": False,
                "retrieval_mode": self.retrieval_mode,
            }

        if self.signed_retrieval_mode != "none":
            if latent_stack is None:
                raise ValueError("latent_stack is required for signed retrieval")
            # Build the legacy score once.  score_split reuses it; dual-head
            # modes replace it with their branch-specific relation scores.
            similarity = None
            for source_idx, (adapter, emb_matrix) in enumerate(zip(self.source_adapters, gene_embs)):
                query_latent = adapter(emb_matrix[query_gene_pert_idx]).mean(dim=0, keepdim=True)
                bank_latent = self._aggregate_bank_latents(
                    adapter, emb_matrix, bank_gene_pert_idx, bank_gene_pert_mask
                )
                query_norm = F.normalize(query_latent, dim=-1)
                bank_norm = F.normalize(bank_latent, dim=-1)
                source_similarity = torch.matmul(bank_norm, query_norm.T).squeeze(-1)
                weighted = source_weights[source_idx] * source_similarity
                similarity = weighted if similarity is None else similarity + weighted
            return self._retrieve_signed_delta_prior(
                similarity=similarity,
                gene_embs=gene_embs,
                query_gene_pert_idx=query_gene_pert_idx,
                bank_gene_pert_idx=bank_gene_pert_idx,
                bank_deltas=bank_deltas,
                source_weights=source_weights,
                latent_stack=latent_stack,
                bank_valid_mask=bank_valid_mask,
                bank_gene_pert_mask=bank_gene_pert_mask,
            )

        similarity = None
        for source_idx, (adapter, emb_matrix) in enumerate(zip(self.source_adapters, gene_embs)):
            query_latent = adapter(emb_matrix[query_gene_pert_idx]).mean(dim=0, keepdim=True)
            bank_latent = self._aggregate_bank_latents(
                adapter, emb_matrix, bank_gene_pert_idx, bank_gene_pert_mask
            )
            query_norm = F.normalize(query_latent, dim=-1)
            bank_norm = F.normalize(bank_latent, dim=-1)
            source_similarity = torch.matmul(bank_norm, query_norm.T).squeeze(-1)
            weighted = source_weights[source_idx] * source_similarity
            similarity = weighted if similarity is None else (similarity + weighted)

        return self._retrieve_from_similarity(
            similarity=similarity,
            bank_deltas=bank_deltas,
            bank_valid_mask=bank_valid_mask,
        )

    def _retrieve_from_similarity(
        self,
        *,
        similarity: torch.Tensor,
        bank_deltas: torch.Tensor,
        bank_valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, object]]:
        if similarity.numel() == 0 or bank_deltas.numel() == 0:
            zero_delta = torch.zeros(
                (1, self.n_genes),
                device=bank_deltas.device,
                dtype=bank_deltas.dtype,
            )
            return zero_delta, None, {
                "top_indices": [],
                "attention_weights": [],
                "full_bank_weights": torch.empty(0, device=bank_deltas.device),
                "full_bank_similarity": similarity.detach(),
                "support_size": 0,
                "max_weight": 0.0,
                "weight_entropy": 0.0,
                "effective_neighbor_count": 0.0,
                "response_disagreement": 0.0,
                "self_match_would_have_occurred": False,
                "excluded_count": 0,
                "used_exclusion": False,
                "retrieval_mode": self.retrieval_mode,
            }
        if similarity.ndim != 1:
            raise ValueError("retrieval similarity must be a one-dimensional bank score vector")
        if bank_deltas.ndim != 2 or bank_deltas.shape[0] != similarity.shape[0]:
            raise ValueError("bank_deltas must have one row per retrieval similarity score")

        raw_top_index = int(torch.argmax(similarity).item()) if similarity.numel() > 0 else None
        self_match_would_have_occurred = (
            bool(bank_valid_mask is not None and raw_top_index is not None and not bool(bank_valid_mask[raw_top_index].item()))
        )

        effective_similarity = similarity
        effective_bank_deltas = bank_deltas
        effective_bank_indices = torch.arange(bank_deltas.shape[0], device=bank_deltas.device)
        excluded_count = 0
        used_exclusion = bank_valid_mask is not None
        if bank_valid_mask is not None:
            if bank_valid_mask.shape[0] != similarity.shape[0]:
                raise ValueError("bank_valid_mask length mismatch with bank similarity scores")
            excluded_count = int((~bank_valid_mask).sum().item())
            if bool(bank_valid_mask.any().item()):
                effective_similarity = similarity[bank_valid_mask]
                effective_bank_deltas = bank_deltas[bank_valid_mask]
                effective_bank_indices = effective_bank_indices[bank_valid_mask]
            else:
                zero_delta = torch.zeros(
                    (1, self.n_genes),
                    device=bank_deltas.device,
                    dtype=bank_deltas.dtype,
                )
                return zero_delta, None, {
                    "top_indices": [],
                    "attention_weights": [],
                    "full_bank_weights": torch.zeros_like(similarity).detach(),
                    "full_bank_similarity": similarity.detach(),
                    "support_size": 0,
                    "max_weight": 0.0,
                    "weight_entropy": 0.0,
                    "effective_neighbor_count": 0.0,
                    "response_disagreement": 0.0,
                    "self_match_would_have_occurred": self_match_would_have_occurred,
                    "excluded_count": excluded_count,
                    "used_exclusion": used_exclusion,
                    "retrieval_mode": self.retrieval_mode,
                }

        if (
            self.retrieval_mode == "topk"
            and self.retrieval_topk > 0
            and effective_similarity.numel() > self.retrieval_topk
        ):
            top_values, top_local_indices = torch.topk(effective_similarity, k=self.retrieval_topk)
            selected_attn = torch.softmax(top_values / self.retrieval_temperature, dim=0)
            attn = torch.zeros_like(effective_similarity).scatter(0, top_local_indices, selected_attn)
        elif self.retrieval_mode == "entmax":
            attn = entmax_bisect(
                effective_similarity / self.retrieval_temperature,
                alpha=self.current_retrieval_alpha(),
                dim=0,
                n_iter=self.entmax_bisection_iterations,
            )
        else:
            attn = torch.softmax(effective_similarity / self.retrieval_temperature, dim=0)

        retrieved = torch.matmul(attn.unsqueeze(0), effective_bank_deltas)
        support_mask = attn > 0
        support_local_indices = torch.nonzero(support_mask, as_tuple=False).flatten()
        support_indices = effective_bank_indices[support_local_indices]
        support_size = int(support_local_indices.numel())

        full_bank_weights = torch.zeros_like(similarity)
        full_bank_weights = full_bank_weights.scatter(0, effective_bank_indices, attn)
        # Differentiable full-bank weights for the target self-knockdown term.
        self._last_full_bank_weights = full_bank_weights

        debug_k = min(8, support_size)
        if debug_k > 0:
            _, debug_local_indices = torch.topk(attn, k=debug_k)
        else:
            debug_local_indices = torch.empty(0, dtype=torch.long, device=attn.device)
        debug_indices = effective_bank_indices[debug_local_indices]
        debug_attn = attn[debug_local_indices]

        positive_attn = attn[support_mask]
        entropy = -torch.sum(positive_attn * positive_attn.log()) if support_size else attn.new_tensor(0.0)
        effective_neighbor_count = attn.square().sum().clamp_min(torch.finfo(attn.dtype).tiny).reciprocal()
        if support_size:
            normalized_responses = F.normalize(effective_bank_deltas[support_mask], dim=-1)
            response_consensus = torch.sum(positive_attn.unsqueeze(-1) * normalized_responses, dim=0)
            # This equals the expected pairwise cosine disagreement between
            # two independently drawn donors from the entmax distribution.
            response_disagreement = (1.0 - response_consensus.square().sum()).clamp(min=0.0, max=2.0)
        else:
            response_disagreement = attn.new_tensor(0.0)

        debug = {
            "top_indices": [int(idx) for idx in debug_indices.detach().cpu().tolist()],
            "attention_weights": [float(weight) for weight in debug_attn.detach().cpu().tolist()],
            "full_bank_weights": full_bank_weights.detach(),
            "full_bank_similarity": similarity.detach(),
            "support_size": support_size,
            "max_weight": float(attn.max().detach().item()),
            "weight_entropy": float(entropy.detach().item()),
            "effective_neighbor_count": float(effective_neighbor_count.detach().item()),
            "response_disagreement": float(response_disagreement.detach().item()),
            "response_disagreement_kind": "weighted_pairwise_cosine",
            "self_match_would_have_occurred": self_match_would_have_occurred,
            "excluded_count": excluded_count,
            "used_exclusion": used_exclusion,
            "retrieval_mode": self.retrieval_mode,
            "retrieval_temperature": self.retrieval_temperature,
            "retrieval_alpha": (
                float(self.current_retrieval_alpha().detach().item())
                if self.retrieval_mode == "entmax"
                else None
            ),
        }
        return retrieved, support_indices, debug

    def forward(
        self,
        x: torch.Tensor,
        gene_embs: list[torch.Tensor],
        gene_pert_idx,
        *,
        bank_gene_pert_idx: torch.Tensor | None = None,
        bank_gene_pert_mask: torch.Tensor | None = None,
        bank_deltas: torch.Tensor | None = None,
        bank_valid_mask: torch.Tensor | None = None,
        return_aux: bool = False,
    ):
        ctrl_latent = self.control_encoder(x)
        cell_latent = self.cell_encoder(x)
        base_expr = self.control_decoder(ctrl_latent) + self.control_residual(ctrl_latent)
        if gene_pert_idx is None:
            return base_expr

        latent_stack, weights, pooled_pert, pooled_prior = self._source_components(x, gene_embs, gene_pert_idx)
        pooled_pert_batch = pooled_pert.repeat(x.shape[0], 1)
        retrieved_prior, _, retrieval_debug = self._retrieve_delta_prior(
            gene_embs=gene_embs,
            query_gene_pert_idx=gene_pert_idx,
            bank_gene_pert_idx=bank_gene_pert_idx,
            bank_deltas=bank_deltas,
            source_weights=weights,
            latent_stack=latent_stack,
            bank_valid_mask=bank_valid_mask,
            bank_gene_pert_mask=bank_gene_pert_mask,
        )

        total_delta = 0.0
        for source_idx in range(self.num_sources):
            source_latent = latent_stack[source_idx : source_idx + 1].repeat(x.shape[0], 1)
            context = self.source_delta_contexts[source_idx](
                torch.cat([cell_latent, ctrl_latent, source_latent], dim=-1)
            )
            if self.noise_proj is not None:
                noise = torch.randn(x.shape[0], self.noise_dim, device=x.device, dtype=x.dtype)
                context = context + self.noise_proj(noise)
            coeff = self.source_delta_coeffs[source_idx](context)
            source_cell_delta = coeff @ self.source_delta_bases[source_idx].T
            source_global_delta = self.source_global_decoders[source_idx](source_latent)
            total_delta = total_delta + (weights[source_idx] * (source_cell_delta + source_global_delta))

        gate_logits = self.gene_gate(torch.cat([cell_latent, ctrl_latent, pooled_pert_batch], dim=-1))
        gate = torch.sigmoid(gate_logits + (self.prior_scale * pooled_prior.repeat(x.shape[0], 1)))
        retrieved_batch = retrieved_prior.repeat(x.shape[0], 1)
        confidence_gain = self._retrieval_confidence_gain(retrieval_debug)
        pred = base_expr + (self.retrieved_delta_scale * confidence_gain * retrieved_batch) + (gate * total_delta)
        if return_aux:
            return {
                "pred": pred,
                "gate": gate,
                "gate_logits": gate_logits,
                "retrieved_delta_prior": retrieved_prior,
                "source_weights": weights,
                "retrieval_debug": retrieval_debug,
            }
        return pred


class PerturbationGraphMixer(nn.Module):
    def __init__(
        self,
        *,
        latent_dim: int,
        hidden_dim: int,
        num_layers: int = 2,
        topk: int = 8,
        temperature: float = 0.2,
        dropout: float = 0.05,
        retrieval_mode: str = "topk",
    ) -> None:
        super().__init__()
        self.num_layers = max(1, int(num_layers))
        self.topk = max(1, int(topk))
        self.temperature = float(temperature)
        self.retrieval_mode = str(retrieval_mode).lower()
        if self.retrieval_mode not in {"topk", "soft"}:
            raise ValueError("retrieval_mode must be either 'topk' or 'soft'")
        self.message_mlps = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(latent_dim * 2),
                    nn.Linear(latent_dim * 2, hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, latent_dim),
                )
                for _ in range(self.num_layers)
            ]
        )
        self.node_norms = nn.ModuleList([nn.LayerNorm(latent_dim) for _ in range(self.num_layers)])

    def _build_knn_graph(
        self,
        node_latents: torch.Tensor,
        bank_valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        node_norm = F.normalize(node_latents, dim=-1)
        similarity = torch.matmul(node_norm, node_norm.T)
        num_nodes = similarity.shape[0]
        similarity.fill_diagonal_(-1e9)
        if bank_valid_mask is not None and bank_valid_mask.numel() > 0:
            valid_nodes = torch.cat(
                [torch.ones(1, dtype=torch.bool, device=bank_valid_mask.device), bank_valid_mask.bool()],
                dim=0,
            )
            similarity = similarity.masked_fill(~valid_nodes.unsqueeze(0), -1e9)
        if self.retrieval_mode == "soft":
            allowed = torch.ones_like(similarity, dtype=torch.bool)
            allowed.fill_diagonal_(False)
            if bank_valid_mask is not None and bank_valid_mask.numel() > 0:
                valid_nodes = torch.cat(
                    [torch.ones(1, dtype=torch.bool, device=bank_valid_mask.device), bank_valid_mask.bool()],
                    dim=0,
                )
                allowed &= valid_nodes.unsqueeze(0)
            dense_logits = similarity.masked_fill(~allowed, float("-inf"))
            edge_weights = torch.softmax(dense_logits / max(self.temperature, 1e-4), dim=-1)
            edge_weights = torch.nan_to_num(edge_weights, nan=0.0)
            return None, edge_weights, similarity

        effective_topk = min(self.topk, max(num_nodes - 1, 1))
        top_values, top_indices = torch.topk(similarity, k=effective_topk, dim=-1)
        edge_weights = torch.softmax(top_values / max(self.temperature, 1e-4), dim=-1)
        return top_indices, edge_weights, similarity

    def forward(
        self,
        *,
        query_latent: torch.Tensor,
        bank_latents: torch.Tensor,
        bank_valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, object]]:
        if bank_latents.numel() == 0:
            return query_latent, bank_latents, {"num_bank_nodes": 0, "graph_topk": 0}

        nodes = torch.cat([query_latent, bank_latents], dim=0)
        top_indices = None
        edge_weights = None
        similarity = None
        for mlp, norm in zip(self.message_mlps, self.node_norms):
            top_indices, edge_weights, similarity = self._build_knn_graph(nodes, bank_valid_mask=bank_valid_mask)
            if self.retrieval_mode == "soft":
                message = torch.matmul(edge_weights, nodes)
            else:
                gathered = nodes.index_select(0, top_indices.reshape(-1)).view(nodes.shape[0], top_indices.shape[1], nodes.shape[1])
                message = torch.sum(edge_weights.unsqueeze(-1) * gathered, dim=1)
            update = mlp(torch.cat([nodes, message], dim=-1))
            nodes = norm(nodes + update)
        return nodes[:1], nodes[1:], {
            "num_bank_nodes": int(bank_latents.shape[0]),
            "graph_topk": int(top_indices.shape[1]) if top_indices is not None else 0,
            "graph_mode": self.retrieval_mode,
            "query_neighbor_indices": [int(idx) - 1 for idx in top_indices[0].detach().cpu().tolist()] if top_indices is not None else [],
            "query_neighbor_weights": [float(weight) for weight in edge_weights[0].detach().cpu().tolist()] if edge_weights is not None else [],
            "query_neighbor_similarities": [float(val) for val in similarity[0, top_indices[0]].detach().cpu().tolist()] if similarity is not None and top_indices is not None else [],
        }


class RetrievalGraphMixedPriorSourcewiseLowRankModel(RetrievalPriorSourcewiseLowRankModel):
    def __init__(
        self,
        *,
        n_genes: int,
        pert_input_dims: list[int],
        hidden_dim: int,
        latent_dim: int,
        pert_latent_dim: int,
        noise_dim: int,
        low_rank: int,
        lora_rank: int,
        dropout: float,
        retrieval_topk: int = 8,
        retrieval_temperature: float = 0.2,
        retrieval_mode: str = "topk",
        graph_mix_layers: int = 2,
        graph_mix_topk: int = 8,
        graph_mix_temperature: float = 0.2,
    ) -> None:
        super().__init__(
            n_genes=n_genes,
            pert_input_dims=pert_input_dims,
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
            pert_latent_dim=pert_latent_dim,
            noise_dim=noise_dim,
            low_rank=low_rank,
            lora_rank=lora_rank,
            dropout=dropout,
            retrieval_topk=retrieval_topk,
            retrieval_temperature=retrieval_temperature,
            retrieval_mode=retrieval_mode,
        )
        self.graph_mixer = PerturbationGraphMixer(
            latent_dim=pert_latent_dim,
            hidden_dim=hidden_dim,
            num_layers=graph_mix_layers,
            topk=graph_mix_topk,
            temperature=graph_mix_temperature,
            dropout=dropout,
            retrieval_mode=retrieval_mode,
        )

    def forward(
        self,
        x: torch.Tensor,
        gene_embs: list[torch.Tensor],
        gene_pert_idx,
        *,
        bank_gene_pert_idx: torch.Tensor | None = None,
        bank_gene_pert_mask: torch.Tensor | None = None,
        bank_deltas: torch.Tensor | None = None,
        bank_valid_mask: torch.Tensor | None = None,
        return_aux: bool = False,
    ):
        ctrl_latent = self.control_encoder(x)
        cell_latent = self.cell_encoder(x)
        base_expr = self.control_decoder(ctrl_latent) + self.control_residual(ctrl_latent)
        if gene_pert_idx is None:
            return base_expr

        latent_stack, weights, pooled_pert, pooled_prior = self._source_components(x, gene_embs, gene_pert_idx)
        query_key = F.normalize(pooled_pert, dim=-1)
        bank_keys = self.encode_bank_retrieval_keys(
            gene_embs=gene_embs,
            bank_gene_pert_idx=bank_gene_pert_idx if bank_gene_pert_idx is not None else torch.empty(0, dtype=torch.long, device=x.device),
            bank_gene_pert_mask=bank_gene_pert_mask,
            control_x=x,
        ) if bank_gene_pert_idx is not None else torch.zeros((0, self.pert_latent_dim), device=x.device, dtype=x.dtype)
        mixed_query_key, mixed_bank_keys, graph_debug = self.graph_mixer(
            query_latent=query_key,
            bank_latents=bank_keys,
            bank_valid_mask=bank_valid_mask,
        )
        pooled_pert_batch = mixed_query_key.repeat(x.shape[0], 1)
        retrieved_prior = torch.zeros((1, self.n_genes), device=x.device, dtype=x.dtype)
        retrieval_debug: dict[str, object] = {
            "top_indices": [],
            "attention_weights": [],
            "self_match_would_have_occurred": False,
            "excluded_count": 0,
            "used_exclusion": False,
        }
        if bank_deltas is not None and mixed_bank_keys.numel() > 0:
            similarity = torch.matmul(F.normalize(mixed_bank_keys, dim=-1), F.normalize(mixed_query_key, dim=-1).T).squeeze(-1)
            retrieved_prior, _, retrieval_debug = self._retrieve_from_similarity(
                similarity=similarity,
                bank_deltas=bank_deltas,
                bank_valid_mask=bank_valid_mask,
            )

        total_delta = 0.0
        mixed_query_delta = mixed_query_key - query_key
        for source_idx in range(self.num_sources):
            source_latent = latent_stack[source_idx : source_idx + 1].repeat(x.shape[0], 1)
            context = self.source_delta_contexts[source_idx](
                torch.cat([cell_latent, ctrl_latent, source_latent + mixed_query_delta.repeat(x.shape[0], 1)], dim=-1)
            )
            if self.noise_proj is not None:
                noise = torch.randn(x.shape[0], self.noise_dim, device=x.device, dtype=x.dtype)
                context = context + self.noise_proj(noise)
            coeff = self.source_delta_coeffs[source_idx](context)
            source_cell_delta = coeff @ self.source_delta_bases[source_idx].T
            source_global_delta = self.source_global_decoders[source_idx](source_latent + mixed_query_delta)
            total_delta = total_delta + (weights[source_idx] * (source_cell_delta + source_global_delta))

        gate_logits = self.gene_gate(torch.cat([cell_latent, ctrl_latent, pooled_pert_batch], dim=-1))
        gate = torch.sigmoid(gate_logits + (self.prior_scale * pooled_prior.repeat(x.shape[0], 1)))
        retrieved_batch = retrieved_prior.repeat(x.shape[0], 1)
        pred = base_expr + (self.retrieved_delta_scale * retrieved_batch) + (gate * total_delta)
        if return_aux:
            retrieval_debug = dict(retrieval_debug)
            retrieval_debug["graph_mixing"] = graph_debug
            return {
                "pred": pred,
                "gate": gate,
                "gate_logits": gate_logits,
                "retrieved_delta_prior": retrieved_prior,
                "source_weights": weights,
                "retrieval_debug": retrieval_debug,
            }
        return pred


class RetrievalComposedDeltaModel(RetrievalPriorSourcewiseLowRankModel):
    def __init__(
        self,
        *,
        n_genes: int,
        pert_input_dims: list[int],
        hidden_dim: int,
        latent_dim: int,
        pert_latent_dim: int,
        noise_dim: int,
        low_rank: int,
        lora_rank: int,
        dropout: float,
        retrieval_topk: int = 8,
        retrieval_temperature: float = 0.2,
        retrieval_mode: str = "topk",
        retrieval_alpha: float = 1.5,
        learn_retrieval_alpha: bool = False,
        retrieval_alpha_min: float = 1.1,
        retrieval_alpha_max: float = 2.0,
        entmax_bisection_iterations: int = 50,
        signed_retrieval_mode: str = "none",
        signed_negative_ratio_max: float = 2.0,
        signed_negative_ratio_init: float = 0.05,
        signed_head_dim: int = 64,
        signed_correction_enabled: bool = True,
        signed_response_dim: int = 64,
        signed_negative_retrieval_alpha: float | None = None,
        signed_negative_retrieval_temperature: float | None = None,
        retrieval_confidence_gain_enabled: bool = False,
        retrieval_confidence_gain_min: float = 0.5,
        retrieval_confidence_gain_max: float = 1.5,
    ) -> None:
        super().__init__(
            n_genes=n_genes,
            pert_input_dims=pert_input_dims,
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
            pert_latent_dim=pert_latent_dim,
            noise_dim=noise_dim,
            low_rank=low_rank,
            lora_rank=lora_rank,
            dropout=dropout,
            retrieval_topk=retrieval_topk,
            retrieval_temperature=retrieval_temperature,
            retrieval_mode=retrieval_mode,
            retrieval_alpha=retrieval_alpha,
            learn_retrieval_alpha=learn_retrieval_alpha,
            retrieval_alpha_min=retrieval_alpha_min,
            retrieval_alpha_max=retrieval_alpha_max,
            entmax_bisection_iterations=entmax_bisection_iterations,
            signed_retrieval_mode=signed_retrieval_mode,
            signed_negative_ratio_max=signed_negative_ratio_max,
            signed_negative_ratio_init=signed_negative_ratio_init,
            signed_head_dim=signed_head_dim,
            signed_correction_enabled=signed_correction_enabled,
            signed_response_dim=signed_response_dim,
            signed_negative_retrieval_alpha=signed_negative_retrieval_alpha,
            signed_negative_retrieval_temperature=signed_negative_retrieval_temperature,
            retrieval_confidence_gain_enabled=retrieval_confidence_gain_enabled,
            retrieval_confidence_gain_min=retrieval_confidence_gain_min,
            retrieval_confidence_gain_max=retrieval_confidence_gain_max,
        )
        self.retrieved_delta_encoder = nn.Sequential(
            nn.LayerNorm(n_genes),
            LowRankLinear(n_genes, latent_dim, rank=max(8, min(low_rank, 64)), bias=True),
            nn.GELU(),
        )
        self.delta_refiner = nn.Sequential(
            nn.LayerNorm((latent_dim * 3) + pert_latent_dim),
            nn.Linear((latent_dim * 3) + pert_latent_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.delta_refiner_coeff = LoRALinear(
            latent_dim,
            low_rank,
            rank=max(1, lora_rank // 2),
            dropout=dropout,
            bias=True,
        )
        self.delta_refiner_basis = nn.Parameter(torch.randn(n_genes, low_rank) * 0.02)
        self.retrieved_delta_scale = nn.Parameter(torch.tensor(0.90))
        self.residual_delta_scale = nn.Parameter(torch.tensor(0.10))

    def forward(
        self,
        x: torch.Tensor,
        gene_embs: list[torch.Tensor],
        gene_pert_idx,
        *,
        bank_gene_pert_idx: torch.Tensor | None = None,
        bank_gene_pert_mask: torch.Tensor | None = None,
        bank_deltas: torch.Tensor | None = None,
        bank_valid_mask: torch.Tensor | None = None,
        return_aux: bool = False,
    ):
        ctrl_latent = self.control_encoder(x)
        cell_latent = self.cell_encoder(x)
        base_expr = self.control_decoder(ctrl_latent) + self.control_residual(ctrl_latent)
        if gene_pert_idx is None:
            return base_expr

        latent_stack, weights, pooled_pert, _ = self._source_components(x, gene_embs, gene_pert_idx)
        pooled_pert_batch = pooled_pert.repeat(x.shape[0], 1)
        retrieved_prior, _, retrieval_debug = self._retrieve_delta_prior(
            gene_embs=gene_embs,
            query_gene_pert_idx=gene_pert_idx,
            bank_gene_pert_idx=bank_gene_pert_idx,
            bank_deltas=bank_deltas,
            source_weights=weights,
            latent_stack=latent_stack,
            bank_valid_mask=bank_valid_mask,
            bank_gene_pert_mask=bank_gene_pert_mask,
        )
        retrieved_batch = retrieved_prior.repeat(x.shape[0], 1)
        retrieved_latent = self.retrieved_delta_encoder(retrieved_batch)
        refine_context = self.delta_refiner(
            torch.cat([cell_latent, ctrl_latent, pooled_pert_batch, retrieved_latent], dim=-1)
        )
        residual_coeff = self.delta_refiner_coeff(refine_context)
        residual_delta = residual_coeff @ self.delta_refiner_basis.T

        confidence_gain = self._retrieval_confidence_gain(retrieval_debug)
        pred = (
            base_expr
            + (self.retrieved_delta_scale * confidence_gain * retrieved_batch)
            + (self.residual_delta_scale * residual_delta)
        )
        if return_aux:
            return {
                "pred": pred,
                "retrieved_delta_prior": retrieved_prior,
                "residual_delta": residual_delta.mean(dim=0, keepdim=True),
                "source_weights": weights,
                "retrieval_debug": retrieval_debug,
            }
        return pred


class RetrievalComposedDeltaEntmaxModel(RetrievalComposedDeltaModel):
    """Composed-delta retrieval with adaptive sparse alpha-entmax weights."""

    def __init__(
        self,
        *,
        n_genes: int,
        pert_input_dims: list[int],
        hidden_dim: int,
        latent_dim: int,
        pert_latent_dim: int,
        noise_dim: int,
        low_rank: int,
        lora_rank: int,
        dropout: float,
        retrieval_temperature: float = 0.2,
        retrieval_alpha: float = 1.5,
        learn_retrieval_alpha: bool = False,
        retrieval_alpha_min: float = 1.1,
        retrieval_alpha_max: float = 2.0,
        entmax_bisection_iterations: int = 50,
        signed_retrieval_mode: str = "none",
        signed_negative_ratio_max: float = 2.0,
        signed_negative_ratio_init: float = 0.05,
        signed_head_dim: int = 64,
        signed_correction_enabled: bool = True,
        signed_response_dim: int = 64,
        signed_negative_retrieval_alpha: float | None = None,
        signed_negative_retrieval_temperature: float | None = None,
        retrieval_confidence_gain_enabled: bool = False,
        retrieval_confidence_gain_min: float = 0.5,
        retrieval_confidence_gain_max: float = 1.5,
    ) -> None:
        super().__init__(
            n_genes=n_genes,
            pert_input_dims=pert_input_dims,
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
            pert_latent_dim=pert_latent_dim,
            noise_dim=noise_dim,
            low_rank=low_rank,
            lora_rank=lora_rank,
            dropout=dropout,
            retrieval_topk=0,
            retrieval_temperature=retrieval_temperature,
            retrieval_mode="entmax",
            retrieval_alpha=retrieval_alpha,
            learn_retrieval_alpha=learn_retrieval_alpha,
            retrieval_alpha_min=retrieval_alpha_min,
            retrieval_alpha_max=retrieval_alpha_max,
            entmax_bisection_iterations=entmax_bisection_iterations,
            signed_retrieval_mode=signed_retrieval_mode,
            signed_negative_ratio_max=signed_negative_ratio_max,
            signed_negative_ratio_init=signed_negative_ratio_init,
            signed_head_dim=signed_head_dim,
            signed_correction_enabled=signed_correction_enabled,
            signed_response_dim=signed_response_dim,
            signed_negative_retrieval_alpha=signed_negative_retrieval_alpha,
            signed_negative_retrieval_temperature=signed_negative_retrieval_temperature,
            retrieval_confidence_gain_enabled=retrieval_confidence_gain_enabled,
            retrieval_confidence_gain_min=retrieval_confidence_gain_min,
            retrieval_confidence_gain_max=retrieval_confidence_gain_max,
        )


class RetrievalNoPriorSourcewiseLowRankModel(RetrievalPriorSourcewiseLowRankModel):
    def forward(
        self,
        x: torch.Tensor,
        gene_embs: list[torch.Tensor],
        gene_pert_idx,
        *,
        bank_gene_pert_idx: torch.Tensor | None = None,
        bank_gene_pert_mask: torch.Tensor | None = None,
        bank_deltas: torch.Tensor | None = None,
        bank_valid_mask: torch.Tensor | None = None,
        return_aux: bool = False,
    ):
        ctrl_latent = self.control_encoder(x)
        cell_latent = self.cell_encoder(x)
        base_expr = self.control_decoder(ctrl_latent) + self.control_residual(ctrl_latent)
        if gene_pert_idx is None:
            return base_expr

        latent_stack, weights, pooled_pert, pooled_prior = self._source_components(x, gene_embs, gene_pert_idx)
        pooled_pert_batch = pooled_pert.repeat(x.shape[0], 1)

        total_delta = 0.0
        for source_idx in range(self.num_sources):
            source_latent = latent_stack[source_idx : source_idx + 1].repeat(x.shape[0], 1)
            context = self.source_delta_contexts[source_idx](
                torch.cat([cell_latent, ctrl_latent, source_latent], dim=-1)
            )
            if self.noise_proj is not None:
                noise = torch.randn(x.shape[0], self.noise_dim, device=x.device, dtype=x.dtype)
                context = context + self.noise_proj(noise)
            coeff = self.source_delta_coeffs[source_idx](context)
            source_cell_delta = coeff @ self.source_delta_bases[source_idx].T
            source_global_delta = self.source_global_decoders[source_idx](source_latent)
            total_delta = total_delta + (weights[source_idx] * (source_cell_delta + source_global_delta))

        gate_logits = self.gene_gate(torch.cat([cell_latent, ctrl_latent, pooled_pert_batch], dim=-1))
        gate = torch.sigmoid(gate_logits + (self.prior_scale * pooled_prior.repeat(x.shape[0], 1)))
        pred = base_expr + (gate * total_delta)
        if return_aux:
            return {
                "pred": pred,
                "gate": gate,
                "gate_logits": gate_logits,
                "source_weights": weights,
            }
        return pred


class RetrievalOnlyDeltaModel(RetrievalPriorSourcewiseLowRankModel):
    def forward(
        self,
        x: torch.Tensor,
        gene_embs: list[torch.Tensor],
        gene_pert_idx,
        *,
        bank_gene_pert_idx: torch.Tensor | None = None,
        bank_gene_pert_mask: torch.Tensor | None = None,
        bank_deltas: torch.Tensor | None = None,
        bank_valid_mask: torch.Tensor | None = None,
        return_aux: bool = False,
    ):
        ctrl_latent = self.control_encoder(x)
        base_expr = self.control_decoder(ctrl_latent) + self.control_residual(ctrl_latent)
        if gene_pert_idx is None:
            return base_expr

        _, weights, _, _ = self._source_components(x, gene_embs, gene_pert_idx)
        retrieved_prior, _, retrieval_debug = self._retrieve_delta_prior(
            gene_embs=gene_embs,
            query_gene_pert_idx=gene_pert_idx,
            bank_gene_pert_idx=bank_gene_pert_idx,
            bank_gene_pert_mask=bank_gene_pert_mask,
            bank_deltas=bank_deltas,
            source_weights=weights,
            bank_valid_mask=bank_valid_mask,
        )
        confidence_gain = self._retrieval_confidence_gain(retrieval_debug)
        pred = base_expr + (self.retrieved_delta_scale * confidence_gain * retrieved_prior.repeat(x.shape[0], 1))
        if return_aux:
            return {
                "pred": pred,
                "retrieved_delta_prior": retrieved_prior,
                "source_weights": weights,
                "retrieval_debug": retrieval_debug,
            }
        return pred


class RetrievalUniformFusionSourcewiseLowRankModel(RetrievalPriorSourcewiseLowRankModel):
    def _source_components(self, x: torch.Tensor, gene_embs: list[torch.Tensor], gene_pert_idx):
        if gene_pert_idx is None:
            raise ValueError("gene_pert_idx is required for perturbation aggregation")
        if len(gene_embs) != self.num_sources:
            raise ValueError("gene_embs and source modules length mismatch")

        source_latents = []
        source_priors = []
        for adapter, prior_net, emb_matrix in zip(
            self.source_adapters,
            self.source_prior_heads,
            gene_embs,
        ):
            raw_source = emb_matrix[gene_pert_idx]
            latent = adapter(raw_source).mean(dim=0, keepdim=True)
            prior = prior_net(raw_source).mean(dim=0, keepdim=True)
            source_latents.append(latent)
            source_priors.append(prior)

        latent_stack = torch.cat(source_latents, dim=0)
        prior_stack = torch.cat(source_priors, dim=0)
        weights = torch.full(
            (self.num_sources,),
            1.0 / max(self.num_sources, 1),
            device=latent_stack.device,
            dtype=latent_stack.dtype,
        )
        pooled_pert = torch.sum(latent_stack * weights.unsqueeze(-1), dim=0, keepdim=True)
        pooled_prior = torch.sum(prior_stack * weights.unsqueeze(-1), dim=0, keepdim=True)
        pooled_prior = pooled_prior - pooled_prior.mean(dim=-1, keepdim=True)
        pooled_prior = pooled_prior / (pooled_prior.std(dim=-1, keepdim=True) + 1e-6)
        return latent_stack, weights, pooled_pert, pooled_prior


class SourceAttentionHyperLoRAModel(nn.Module):
    def __init__(
        self,
        *,
        n_genes: int,
        pert_input_dims: list[int],
        hidden_dim: int,
        latent_dim: int,
        pert_latent_dim: int,
        noise_dim: int,
        low_rank: int,
        lora_rank: int,
        dropout: float,
        num_transformer_layers: int = 2,
        num_transformer_heads: int = 4,
    ) -> None:
        super().__init__()
        self.n_genes = n_genes
        self.noise_dim = noise_dim
        self.pert_latent_dim = pert_latent_dim
        self.num_sources = len(pert_input_dims)

        self.cell_encoder = nn.Sequential(
            nn.LayerNorm(n_genes),
            nn.Linear(n_genes, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.control_encoder = nn.Sequential(
            nn.LayerNorm(n_genes),
            nn.Linear(n_genes, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.control_decoder = nn.Sequential(
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_genes),
        )
        self.control_residual = LowRankLinear(latent_dim, n_genes, rank=low_rank, bias=True)
        self.source_adapters = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(input_dim),
                    LoRALinear(input_dim, hidden_dim, rank=lora_rank, dropout=dropout),
                    nn.GELU(),
                    LoRALinear(hidden_dim, pert_latent_dim, rank=max(1, lora_rank // 2), dropout=dropout),
                )
                for input_dim in pert_input_dims
            ]
        )
        self.source_prior_heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(input_dim),
                    LowRankLinear(input_dim, n_genes, rank=max(8, min(low_rank, 64)), bias=True),
                )
                for input_dim in pert_input_dims
            ]
        )
        self.cell_token_proj = nn.Linear(latent_dim, pert_latent_dim)
        self.ctrl_token_proj = nn.Linear(latent_dim, pert_latent_dim)
        self.source_type_embedding = nn.Embedding(self.num_sources + 2, pert_latent_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=pert_latent_dim,
            nhead=num_transformer_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.source_transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_transformer_layers)
        self.source_score = nn.Sequential(
            nn.Linear(pert_latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.pert_fusion = nn.Sequential(
            nn.LayerNorm(pert_latent_dim * 3),
            nn.Linear(pert_latent_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, pert_latent_dim),
        )
        self.delta_context = nn.Sequential(
            nn.LayerNorm((latent_dim * 2) + pert_latent_dim),
            nn.Linear((latent_dim * 2) + pert_latent_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.noise_proj = nn.Linear(noise_dim, latent_dim) if noise_dim > 0 else None
        self.delta_coeff = LoRALinear(latent_dim, low_rank, rank=max(1, lora_rank // 2), dropout=dropout, bias=True)
        self.delta_basis = nn.Parameter(torch.randn(n_genes, low_rank) * 0.02)
        self.global_delta_decoder = LowRankLinear(pert_latent_dim, n_genes, rank=low_rank, bias=True)
        self.gene_gate = nn.Sequential(
            nn.Linear((latent_dim * 2) + pert_latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, n_genes),
        )
        self.prior_scale = nn.Parameter(torch.tensor(0.10))
        self.encoder = self.control_encoder
        self.decoder = self.control_decoder

    def reconstruction_parameters(self):
        return (
            list(self.control_encoder.parameters())
            + list(self.control_decoder.parameters())
            + list(self.control_residual.parameters())
        )

    def aggregate_sources(self, x: torch.Tensor, gene_embs: list[torch.Tensor], gene_pert_idx):
        if gene_pert_idx is None:
            raise ValueError("gene_pert_idx is required for perturbation aggregation")
        if len(gene_embs) != len(self.source_adapters):
            raise ValueError("gene_embs and source_adapters length mismatch")

        cell_summary = self.cell_encoder(x).mean(dim=0, keepdim=True)
        ctrl_summary = self.control_encoder(x).mean(dim=0, keepdim=True)
        source_tokens = []
        source_priors = []
        for source_idx, (adapter, prior_head, emb_matrix) in enumerate(
            zip(self.source_adapters, self.source_prior_heads, gene_embs)
        ):
            raw_source = emb_matrix[gene_pert_idx]
            token = adapter(raw_source).mean(dim=0, keepdim=True)
            token = token + self.source_type_embedding.weight[source_idx + 2].unsqueeze(0)
            source_tokens.append(token)
            prior = prior_head(raw_source).mean(dim=0, keepdim=True)
            source_priors.append(prior)

        source_tokens_tensor = torch.cat(source_tokens, dim=0).unsqueeze(0)
        cell_token = self.cell_token_proj(cell_summary) + self.source_type_embedding.weight[0].unsqueeze(0)
        ctrl_token = self.ctrl_token_proj(ctrl_summary) + self.source_type_embedding.weight[1].unsqueeze(0)
        seq = torch.cat([cell_token.unsqueeze(0), ctrl_token.unsqueeze(0), source_tokens_tensor], dim=1)
        encoded = self.source_transformer(seq)
        encoded_sources = encoded[:, 2:, :]
        source_weights = torch.softmax(self.source_score(encoded_sources).squeeze(-1), dim=1)
        source_summary = torch.sum(encoded_sources * source_weights.unsqueeze(-1), dim=1)
        prior_stack = torch.cat(source_priors, dim=0)
        prior_bias = torch.sum(prior_stack * source_weights.squeeze(0).unsqueeze(-1), dim=0, keepdim=True)
        prior_bias = prior_bias - prior_bias.mean(dim=-1, keepdim=True)
        prior_bias = prior_bias / (prior_bias.std(dim=-1, keepdim=True) + 1e-6)
        pert_summary = self.pert_fusion(
            torch.cat([encoded[:, 0, :], encoded[:, 1, :], source_summary], dim=-1)
        )
        return pert_summary, prior_bias

    def forward(self, x: torch.Tensor, gene_embs: list[torch.Tensor], gene_pert_idx):
        ctrl_latent = self.control_encoder(x)
        cell_latent = self.cell_encoder(x)
        base_expr = self.control_decoder(ctrl_latent) + self.control_residual(ctrl_latent)
        if gene_pert_idx is None:
            return base_expr

        pert_summary, prior_bias = self.aggregate_sources(x, gene_embs, gene_pert_idx)
        pert_latent = pert_summary.repeat(x.shape[0], 1)
        context = self.delta_context(torch.cat([cell_latent, ctrl_latent, pert_latent], dim=-1))
        if self.noise_proj is not None:
            noise = torch.randn(x.shape[0], self.noise_dim, device=x.device, dtype=x.dtype)
            context = context + self.noise_proj(noise)
        coeff = self.delta_coeff(context)
        cell_delta = coeff @ self.delta_basis.T
        global_delta = self.global_delta_decoder(pert_latent)
        gate_logits = self.gene_gate(torch.cat([cell_latent, ctrl_latent, pert_latent], dim=-1))
        gate = torch.sigmoid(gate_logits + (self.prior_scale * prior_bias.repeat(x.shape[0], 1)))
        return base_expr + gate * (cell_delta + global_delta)
    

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
