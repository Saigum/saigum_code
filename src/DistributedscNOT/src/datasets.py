
## imports ##################################################

from __future__ import annotations
import os
import glob
from typing import Optional, Tuple, Dict, Any, List
import torch
import scanpy as sc
import numpy as np
import pandas as pd
from typing import Union, Optional
from torch_geometric.data import Data,HeteroData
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
from typing import Optional,Sequence,Tuple,Dict,Any,List,Iterable,Union
## we will be using DnaBert2base model from HuggingFace
## https://huggingface.co/zhihan1996/DNABERT-2-117M
import torch
from transformers import AutoTokenizer, AutoModel
import networkx as nx

###########################################################


        
def condition2pert(condition: str):
    parts = condition.split("+")
    non_ctrl = [p for p in parts if p.lower() != "ctrl"]
    if len(non_ctrl) == 0:
        return -1
    return non_ctrl[0]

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

        if hasattr(self.adata.var, 'ensembl_id'):
            self.ensembl_list = np.array(self.adata.var.ensembl_id) 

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
        self.ensembl2num = {key: idx for idx, key in enumerate(self.ensembl_list)}
        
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

            deidx = np.where(adata_.var["ensembl_id"].isin(de_genes))[0]
            ## pad deidx to size 20.
            padlen = num_degenes - len(deidx)
            deidx = np.pad(deidx,(0,padlen),constant_values=(-1))
            self.pert2de[self.gene2num.get(cond_map[cond],-1)] = deidx
        self.use_latents = use_latents
        print(f"Dataset Ready. Controls: {len(self.ctrl_idx)}, Perturbed: {self.n_perturbed}")

        self.pert_idx_set = set(self.pertnums)
        self.pert_idx_set.discard(-1)
        self.pert_idx_set = np.array(list(self.pert_idx_set))
        self.pertnums_pert = self.pertnums[self.pert_idx]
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
        # de_idx = np.vectorize(self.pert2de.get,otypes=[object])(pertnum)
        de_idx = self.pert2de[pertnum]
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

    def sample_same_type(self,num_samples:int):
        ## sample a certain type of index and learn using it.
        chosen_pert = np.random.choice(self.pert_idx_set,size=1)
        total_indexset = np.where(self.pertnums_pert == chosen_pert)[0] ## subset from pert_idx
        indices = np.random.choice(total_indexset,size= num_samples,replace=False)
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
    def sample_certain_type(
        self,
        num_samples:int,
        pertnum:int
        ):
        chosen_pert = pertnum ## placeholder code
        total_indexset = np.where(self.pertnums_pert == chosen_pert)[0] ## subset from pert_idx
        indices = np.random.choice(total_indexset,size= num_samples,replace=False)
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


import numpy as np
import torch

class PerturbationContrastiveDataset(PerturbationDataset):
    def __init__(
        self,
        *args,
        n_pos: int = 1,
        n_neg: int = 4,
        balanced_perts: bool = True,
        include_ctrl: bool = True,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        if len(self.pert_idx_set) < 2 and n_neg > 0:
            raise ValueError(
                "Need at least 2 perturbation types to sample negatives (got <2)."
            )

        self.n_pos = int(n_pos)
        self.n_neg = int(n_neg)
        self.balanced_perts = bool(balanced_perts)
        self.include_ctrl = bool(include_ctrl)
        self._pert_list = np.array(sorted(self.pert_idx_set.tolist()), dtype=int)
        self.pertnum2cellidx = {}
        for pn in self._pert_list:
            sub = np.where(self.pertnums_pert == pn)[0]  # indices into pert_idx
            self.pertnum2cellidx[pn] = self.pert_idx[sub]  # indices into adata

        # fast mask for "all other perts"
        self._pert_set = set(self._pert_list.tolist())

    def __len__(self):
        # Balanced sampling over perturbation TYPES, not over cells
        if self.balanced_perts:
            return len(self._pert_list)
        # Fallback: one item per perturbed cell (like your base dataset)
        return self.n_perturbed

    @staticmethod
    def _choice_excluding(pool: np.ndarray, exclude: int, size: int, replace_if_needed: bool = True):
        pool = np.asarray(pool)
        if pool.size == 0:
            raise ValueError("Empty pool for sampling.")
        if size <= 0:
            return np.array([], dtype=pool.dtype)

        if pool.size == 1 and pool[0] == exclude:
            # only possible choice is the excluded one
            return np.array([exclude] * size, dtype=pool.dtype)

        # filter exclude if possible
        filt = pool[pool != exclude]
        if filt.size == 0:
            filt = pool  # fallback (will include exclude)

        replace = replace_if_needed or (filt.size < size)
        return np.random.choice(filt, size=size, replace=replace)

    def _sample_ctrl(self):
        c_idx = int(np.random.choice(self.ctrl_idx))
        Xc, Xc_enc = self.retrieve_representation(c_idx)
        return Xc, Xc_enc

    def _sample_pert_cell(self, pertnum: int, exclude_cellidx: int = None):
        pool = self.pertnum2cellidx[int(pertnum)]
        if exclude_cellidx is None:
            p_idx = int(np.random.choice(pool))
        else:
            picked = self._choice_excluding(pool, int(exclude_cellidx), size=1, replace_if_needed=True)
            p_idx = int(picked[0])
        Xp, Xp_enc = self.retrieve_representation(p_idx)
        return p_idx, Xp, Xp_enc

    def _sample_neg_pertnums(self, anchor_pertnum: int, n_neg: int):
        if n_neg <= 0:
            return np.array([], dtype=int)

        others = self._pert_list[self._pert_list != int(anchor_pertnum)]
        if others.size == 0:
            return np.array([], dtype=int)

        replace = others.size < n_neg
        return np.random.choice(others, size=n_neg, replace=replace).astype(int)

    def __getitem__(self, idx: int):
        # Choose perturbation type (balanced) OR choose a specific perturbed cell (unbalanced)
        if self.balanced_perts:
            pertnum = int(self._pert_list[idx])
            anchor_cellidx, Xa, Xa_enc = self._sample_pert_cell(pertnum, exclude_cellidx=None)
        else:
            anchor_cellidx = int(self.pert_idx[idx])
            pertnum = int(self.pertnums[anchor_cellidx])
            Xa, Xa_enc = self.retrieve_representation(anchor_cellidx)

        # Positive(s): same perturbation, different cell if possible
        # If you set n_pos>1, you get multiple positives (views) from same pertnum
        pos_cellidxs = self._choice_excluding(
            self.pertnum2cellidx[pertnum],
            exclude=anchor_cellidx,
            size=max(self.n_pos, 1),
            replace_if_needed=True,
        )
        Xp_list, Xpenc_list = [], []
        for pc in pos_cellidxs:
            Xp, Xp_enc = self.retrieve_representation(int(pc))
            Xp_list.append(torch.from_numpy(Xp).float())
            if self.use_latents:
                Xpenc_list.append(torch.from_numpy(Xp_enc).float())

        # If n_pos==1, unwrap to a single tensor for convenience
        if self.n_pos <= 1:
            Xpos = Xp_list[0]
            Xpos_enc = Xpenc_list[0] if self.use_latents else None
        else:
            Xpos = torch.stack(Xp_list, dim=0)  # [n_pos, G]
            Xpos_enc = torch.stack(Xpenc_list, dim=0) if self.use_latents else None

        # Negatives: different perturbation types
        neg_perts = self._sample_neg_pertnums(pertnum, self.n_neg)
        Xn_list, Xnenc_list = [], []
        for pn in neg_perts:
            _, Xn, Xn_enc = self._sample_pert_cell(int(pn), exclude_cellidx=None)
            Xn_list.append(torch.from_numpy(Xn).float())
            if self.use_latents:
                Xnenc_list.append(torch.from_numpy(Xn_enc).float())

        if self.n_neg > 0:
            Xnegs = torch.stack(Xn_list, dim=0)  # [n_neg, G]
            Xnegs_enc = torch.stack(Xnenc_list, dim=0) if self.use_latents else None
        else:
            Xnegs = torch.empty((0, Xa.shape[0]), dtype=torch.float32)
            Xnegs_enc = torch.empty((0, Xa_enc.shape[0]), dtype=torch.float32) if self.use_latents else None

        # Optional ctrl sample for binary classification
        if self.include_ctrl:
            Xc, Xc_enc = self._sample_ctrl()
            Xc_t = torch.from_numpy(Xc).float()
            Xcenc_t = torch.from_numpy(Xc_enc).float() if self.use_latents else None
            y_ctrl = torch.tensor(0, dtype=torch.long)
        else:
            Xc_t, Xcenc_t, y_ctrl = None, None, None

        Xa_t = torch.from_numpy(Xa).float()
        Xaenc_t = torch.from_numpy(Xa_enc).float() if self.use_latents else None
        y_pert = torch.tensor(1, dtype=torch.long)

        de_idx = self.pert2de[pertnum]
        de_idx_t = torch.tensor(np.array(de_idx), dtype=torch.long)

        if self.use_latents:
            return (
                Xc_t, Xcenc_t, y_ctrl,
                Xa_t, Xaenc_t, y_pert,
                Xpos, Xpos_enc,
                Xnegs, Xnegs_enc,
                int(pertnum), de_idx_t
            )
        else:
            return (
                Xc_t, y_ctrl,
                Xa_t, y_pert,
                Xpos,
                Xnegs,
                int(pertnum), de_idx_t
            )
    def sample_batch(self, batch_size: int = 4):
        rand_idx = torch.randint(low=0, high=self.__len__(), size=(batch_size,)).tolist()

        if self.use_latents:
            Xposenc_list, Xcenc_t_list, Xnegsenc_list, Xaenc_t_list = [], [], [], []

        Xc_t_list, y_ctrl_list, Xa_t_list, y_pert_list = [], [], [], []
        Xpos_list, Xnegs_list, pertnum_list, de_idx_t_list = [], [], [], []

        for i in range(batch_size):
            if self.use_latents:
                (
                    Xc_t, Xcenc_t, y_ctrl,
                    Xa_t, Xaenc_t, y_pert,
                    Xpos, Xpos_enc,
                    Xnegs, Xnegs_enc,
                    pertnum, de_idx_t
                ) = self.__getitem__(rand_idx[i])
            else:
                (
                    Xc_t, y_ctrl,
                    Xa_t, y_pert,
                    Xpos, Xnegs,
                    pertnum, de_idx_t
                ) = self.__getitem__(rand_idx[i])

            Xc_t_list.append(Xc_t)
            y_ctrl_list.append(y_ctrl)
            Xa_t_list.append(Xa_t)
            y_pert_list.append(y_pert)
            Xpos_list.append(Xpos)
            Xnegs_list.append(Xnegs)
            pertnum_list.append(pertnum)
            de_idx_t_list.append(de_idx_t)

            if self.use_latents:
                Xcenc_t_list.append(Xcenc_t)
                Xaenc_t_list.append(Xaenc_t)
                Xposenc_list.append(Xpos_enc)
                Xnegsenc_list.append(Xnegs_enc)

        Xc_t = torch.stack(Xc_t_list, dim=0)
        y_ctrl = torch.stack(y_ctrl_list, dim=0) if torch.is_tensor(y_ctrl_list[0]) else torch.tensor(y_ctrl_list)
        Xa_t = torch.stack(Xa_t_list, dim=0)
        y_pert = torch.stack(y_pert_list, dim=0) if torch.is_tensor(y_pert_list[0]) else torch.tensor(y_pert_list)
        Xpos = torch.stack(Xpos_list, dim=0)
        Xnegs = torch.stack(Xnegs_list, dim=0)
        pertnum = torch.stack(pertnum_list, dim=0) if torch.is_tensor(pertnum_list[0]) else torch.tensor(pertnum_list)
        de_idx_t = torch.stack(de_idx_t_list, dim=0) if torch.is_tensor(de_idx_t_list[0]) else torch.tensor(de_idx_t_list)

        if self.use_latents:
            Xcenc_t = torch.stack(Xcenc_t_list, dim=0)
            Xaenc_t = torch.stack(Xaenc_t_list, dim=0)
            Xpos_enc = torch.stack(Xposenc_list, dim=0)
            Xnegs_enc = torch.stack(Xnegsenc_list, dim=0)

            return (
                Xc_t, Xcenc_t, y_ctrl,
                Xa_t, Xaenc_t, y_pert,
                Xpos, Xpos_enc,
                Xnegs, Xnegs_enc,
                pertnum, de_idx_t
            )

        return (
            Xc_t, y_ctrl,
            Xa_t, y_pert,
            Xpos, Xnegs,
            pertnum, de_idx_t
        )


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
        if self.use_latents:
            Xs,Xs_enc, Ys,Ys_enc, pertnum, de_idx = super().__getitem__(idx)
        else:
            Xs,Ys,pertnum, de_idx = super().__getitem__(idx)
        if pertnum.item() in self.genenum2embedding:
            pert_embedding = torch.from_numpy(self.genenum2embedding[pertnum.item()]).float()
        else:
            pert_embedding = torch.zeros((768,), dtype=torch.float32)
    
        ## appending the perturbation embedding to the input Xs
        if self.use_latents:
            Xs_enc = torch.cat([Xs_enc,pert_embedding])
            return Xs,Xs_enc, Ys,Ys_enc, pertnum, de_idx
        else:
            Xs = torch.cat([Xs, pert_embedding], dim=0)
            return Xs,Ys,pertnum, de_idx







def build_heterodata_from_root(
    root: str,
    *,
    graphml_path: Optional[str] = None,
    mapping_csv_path: Optional[str] = None,
    gene_col: str = "ensembl_gene_id",
    go_col: str = "go_id",
    go_name_attr: str = "name",
    make_undirected_ontology: bool = True,
    verbose: bool = True,
    total_gene_id:Optional[str] = None,
) -> Tuple[HeteroData, Dict[str, Any]]:
    """
    Build a HeteroData object from:
      - a GO DAG in .graphml
      - a CSV mapping genes -> GO terms

    Returns:
      (data, meta)
        data: HeteroData with edge_index for:
              ('gene', 'annotated_with', 'go_term')
              ('go_term', 'rev_annotated_with', 'gene')
              ('go_term', 'parent_of', 'go_term')
              ('go_term', 'child_of', 'go_term')  [optional but default True]
        meta: dictionaries for id mappings and file paths used

    Notes:
      - No train/val/test masks are created.
      - Node features are not created; only num_nodes is set for embedding layers.
      - Gene IDs are inferred from the CSV gene column (unique genes present).
      - GO IDs are inferred from the GraphML node attribute `go_name_attr` (default: "name")
        (and additionally we keep only GO IDs that appear in that set when building gene->GO edges).
    """
    root = os.path.abspath(root)
    if not os.path.isdir(root):
        raise FileNotFoundError(f"root folder not found: {root}")

    # --- auto-detect files if not provided ---
    if graphml_path is None:
        graphml_candidates = sorted(glob.glob(os.path.join(root, "*.graphml")))
        if len(graphml_candidates) != 1:
            raise FileNotFoundError(
                f"Expected exactly 1 .graphml in {root}, found {len(graphml_candidates)}: {graphml_candidates}"
            )
        graphml_path = graphml_candidates[0]

    if mapping_csv_path is None:
        csv_candidates = sorted(glob.glob(os.path.join(root, "*.csv")))
        if len(csv_candidates) != 1:
            raise FileNotFoundError(
                f"Expected exactly 1 .csv in {root}, found {len(csv_candidates)}: {csv_candidates}"
            )
        mapping_csv_path = csv_candidates[0]

    if verbose:
        print(f"[build_heterodata_from_root] graphml: {graphml_path}")
        print(f"[build_heterodata_from_root] mapping: {mapping_csv_path}")

    # --- load mapping CSV ---
    df = pd.read_csv(mapping_csv_path, dtype=str)
    if gene_col not in df.columns or go_col not in df.columns:
        raise KeyError(
            f"CSV must have columns gene_col='{gene_col}' and go_col='{go_col}'. "
            f"Found columns: {list(df.columns)}"
        )
    df = df[[gene_col, go_col]].dropna()
    df[gene_col] = df[gene_col].astype(str).str.strip()
    df[go_col] = df[go_col].astype(str).str.strip()
    df = df[(df[gene_col] != "") & (df[go_col] != "")]

    gene_ids: List[str] = sorted(df[gene_col].unique().tolist())
    gene_to_idx: Dict[str, int] = {g: i for i, g in enumerate(gene_ids)}

    # --- load GO DAG graphml ---
    G_go = nx.read_graphml(graphml_path)
    names = nx.get_node_attributes(G_go, go_name_attr)

    if len(names) == 0:
        # fallback: sometimes graphml uses node id already as GO id
        # in that case, node identifiers themselves can be GO IDs
        go_nodes = sorted(list(map(str, G_go.nodes())))
        if verbose:
            print(
                f"[build_heterodata_from_root] Warning: no '{go_name_attr}' attributes found; "
                f"using graph node ids as GO ids (n={len(go_nodes)})."
            )
        node_id_to_go = {str(n): str(n) for n in G_go.nodes()}
    else:
        # names maps internal node id -> GO ID (or human-readable ID)
        # make set of GO ids
        go_nodes = sorted(list(set(map(str, names.values()))))
        node_id_to_go = {str(node_id): str(go_id) for node_id, go_id in names.items()}

    go_to_idx: Dict[str, int] = {go_id: i for i, go_id in enumerate(go_nodes)}

    # --- build HeteroData ---
    data = HeteroData()
    data["gene"].num_nodes = len(gene_ids)
    data["go_term"].num_nodes = len(go_nodes)

    # --- Gene -> GO edges ---
    src_gene: List[int] = []
    dst_go: List[int] = []

    # keep only mappings where GO exists in ontology
    for g, go in zip(df[gene_col].tolist(), df[go_col].tolist()):
        if g in gene_to_idx and go in go_to_idx:
            src_gene.append(gene_to_idx[g])
            dst_go.append(go_to_idx[go])

    data["gene", "annotated_with", "go_term"].edge_index = torch.tensor(
        [src_gene, dst_go], dtype=torch.long
    )
    data["go_term", "rev_annotated_with", "gene"].edge_index = torch.tensor(
        [dst_go, src_gene], dtype=torch.long
    )

    # --- GO -> GO edges (parent_of) ---
    src_go_list: List[int] = []
    dst_go_list: List[int] = []

    for u, v in G_go.edges():
        u_go = node_id_to_go.get(str(u))
        v_go = node_id_to_go.get(str(v))
        if u_go is None or v_go is None:
            continue
        if u_go in go_to_idx and v_go in go_to_idx:
            src_go_list.append(go_to_idx[u_go])
            dst_go_list.append(go_to_idx[v_go])

    data["go_term", "parent_of", "go_term"].edge_index = torch.tensor(
        [src_go_list, dst_go_list], dtype=torch.long
    )

    if make_undirected_ontology:
        data["go_term", "child_of", "go_term"].edge_index = torch.tensor(
            [dst_go_list, src_go_list], dtype=torch.long
        )

    meta = {
        "root": root,
        "graphml_path": graphml_path,
        "mapping_csv_path": mapping_csv_path,
        "gene_col": gene_col,
        "go_col": go_col,
        "go_name_attr": go_name_attr,
        "gene_ids": gene_ids,
        "go_ids": go_nodes,
        "gene_to_idx": gene_to_idx,
        "go_to_idx": go_to_idx,
    }
    return data, meta





def build_heterodata_from_root_dummy(
    root: str,
    *,
    graphml_path: Optional[str] = None,
    mapping_csv_path: Optional[str] = None,
    gene_col: str = "ensembl_gene_id",
    go_col: str = "go_id",
    go_name_attr: str = "name",
    make_undirected_ontology: bool = True,
    verbose: bool = True,
    total_gene_id: Optional[Union[str, Iterable[str]]] = None,
    # new knobs
    add_dummy_go_node: bool = True,
    dummy_go_id: str = "GO:UNANNOTATED",
) -> Tuple[HeteroData, Dict[str, Any]]:

    def _read_gene_list(x: Union[str, Iterable[str]]) -> List[str]:
        # If it's a string and a path exists, read file; else treat as 1 id
        if isinstance(x, str):
            if os.path.exists(x) and os.path.isfile(x):
                with open(x, "r") as f:
                    txt = f.read()
                # allow newline or whitespace separated
                genes = [t.strip() for t in txt.replace(",", " ").split() if t.strip()]
                return genes
            else:
                return [x.strip()] if x.strip() else []
        else:
            return [str(g).strip() for g in x if str(g).strip()]

    root = os.path.abspath(root)
    if not os.path.isdir(root):
        raise FileNotFoundError(f"root folder not found: {root}")

    if graphml_path is None:
        graphml_candidates = sorted(glob.glob(os.path.join(root, "*.graphml")))
        if len(graphml_candidates) != 1:
            raise FileNotFoundError(
                f"Expected exactly 1 .graphml in {root}, found {len(graphml_candidates)}: {graphml_candidates}"
            )
        graphml_path = graphml_candidates[0]

    if mapping_csv_path is None:
        csv_candidates = sorted(glob.glob(os.path.join(root, "*.csv")))
        if len(csv_candidates) != 1:
            raise FileNotFoundError(
                f"Expected exactly 1 .csv in {root}, found {len(csv_candidates)}: {csv_candidates}"
            )
        mapping_csv_path = csv_candidates[0]

    if verbose:
        print(f"[build_heterodata_from_root] graphml: {graphml_path}")
        print(f"[build_heterodata_from_root] mapping: {mapping_csv_path}")

    df = pd.read_csv(mapping_csv_path, dtype=str)
    if gene_col not in df.columns or go_col not in df.columns:
        raise KeyError(
            f"CSV must have columns gene_col='{gene_col}' and go_col='{go_col}'. "
            f"Found columns: {list(df.columns)}"
        )
    df = df[[gene_col, go_col]].dropna()
    df[gene_col] = df[gene_col].astype(str).str.strip()
    df[go_col] = df[go_col].astype(str).str.strip()
    df = df[(df[gene_col] != "") & (df[go_col] != "")]

    genes_from_mapping: List[str] = df[gene_col].unique().tolist()

    genes_from_total: List[str] = []
    if total_gene_id is not None:
        genes_from_total = _read_gene_list(total_gene_id)

        gene_ids: List[str] = sorted(set(genes_from_mapping).union(genes_from_total))
    gene_to_idx: Dict[str, int] = {g: i for i, g in enumerate(gene_ids)}

    # --- load GO DAG graphml ---
    G_go = nx.read_graphml(graphml_path)
    names = nx.get_node_attributes(G_go, go_name_attr)

    if len(names) == 0:
        go_nodes = sorted(list(map(str, G_go.nodes())))
        if verbose:
            print(
                f"[build_heterodata_from_root] Warning: no '{go_name_attr}' attributes found; "
                f"using graph node ids as GO ids (n={len(go_nodes)})."
            )
        node_id_to_go = {str(n): str(n) for n in G_go.nodes()}
    else:
        go_nodes = sorted(list(set(map(str, names.values()))))
        node_id_to_go = {str(node_id): str(go_id) for node_id, go_id in names.items()}

    # --- optionally add dummy GO node for unannotated genes ---
    if add_dummy_go_node and (dummy_go_id not in go_nodes):
        go_nodes = go_nodes + [dummy_go_id]

    go_to_idx: Dict[str, int] = {go_id: i for i, go_id in enumerate(go_nodes)}

    # --- build HeteroData ---
    data = HeteroData()
    data["gene"].num_nodes = len(gene_ids)
    data["go_term"].num_nodes = len(go_nodes)

    # --- Gene -> GO edges ---
    src_gene: List[int] = []
    dst_go: List[int] = []

    # keep only mappings where GO exists in ontology
    for g, go in zip(df[gene_col].tolist(), df[go_col].tolist()):
        if g in gene_to_idx and go in go_to_idx:
            src_gene.append(gene_to_idx[g])
            dst_go.append(go_to_idx[go])

    # add edges for unannotated genes -> dummy GO node (optional)
    unannotated_genes: List[str] = []
    if add_dummy_go_node:
        annotated_gene_set = set(df[gene_col].tolist())
        unannotated_genes = [g for g in gene_ids if g not in annotated_gene_set]
        dummy_idx = go_to_idx[dummy_go_id]
        for g in unannotated_genes:
            src_gene.append(gene_to_idx[g])
            dst_go.append(dummy_idx)

    data["gene", "annotated_with", "go_term"].edge_index = torch.tensor(
        [src_gene, dst_go], dtype=torch.long
    )
    data["go_term", "rev_annotated_with", "gene"].edge_index = torch.tensor(
        [dst_go, src_gene], dtype=torch.long
    )

    # --- GO -> GO edges (parent_of) ---
    src_go_list: List[int] = []
    dst_go_list: List[int] = []

    for u, v in G_go.edges():
        u_go = node_id_to_go.get(str(u))
        v_go = node_id_to_go.get(str(v))
        if u_go is None or v_go is None:
            continue
        if u_go in go_to_idx and v_go in go_to_idx:
            src_go_list.append(go_to_idx[u_go])
            dst_go_list.append(go_to_idx[v_go])

    data["go_term", "parent_of", "go_term"].edge_index = torch.tensor(
        [src_go_list, dst_go_list], dtype=torch.long
    )

    if make_undirected_ontology:
        data["go_term", "child_of", "go_term"].edge_index = torch.tensor(
            [dst_go_list, src_go_list], dtype=torch.long
        )

    meta = {
        "root": root,
        "graphml_path": graphml_path,
        "mapping_csv_path": mapping_csv_path,
        "gene_col": gene_col,
        "go_col": go_col,
        "go_name_attr": go_name_attr,
        "gene_ids": gene_ids,
        "go_ids": go_nodes,
        "gene_to_idx": gene_to_idx,
        "go_to_idx": go_to_idx,
        "dummy_go_id": dummy_go_id if add_dummy_go_node else None,
        "num_unannotated_genes": len(unannotated_genes),
    }
    if verbose and total_gene_id is not None:
        print(f"[build_heterodata_from_root] genes in mapping: {len(set(genes_from_mapping))}")
        print(f"[build_heterodata_from_root] genes total (union): {len(gene_ids)}")
        if add_dummy_go_node:
            print(f"[build_heterodata_from_root] unannotated genes -> dummy: {len(unannotated_genes)}")

    return data, meta


