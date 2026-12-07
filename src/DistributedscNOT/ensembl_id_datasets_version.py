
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
from typing import Optional,Sequence
## we will be using DnaBert2base model from HuggingFace
## https://huggingface.co/zhihan1996/DNABERT-2-117M
import torch
from transformers import AutoTokenizer, AutoModel
###########################################################


## condition is a common name string, passing in gene_name: ensembl_id       


def ens_id_check(string: str) -> bool:
    return string.startswith("ENSG") or string.startswith("ENSMUSG") or string.startswith("ENS")

#################### CHANGING ORDERING TO ENSEMBL_ID BASED, AS OPPOSED TO COMMON GENE BECAUSE OH MY FUCKING GOD ASADASDASD ##########################
## adata.var will have a column: "ensembl_id" that maps to the ensembl gene ids.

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

        self.gene_list = np.array(self.adata.var.ensembl_id)
        ## defining it in this scope for it to use ensembl_ids: gene_name mapping
        ## gene_name is the index of adata.var
        common_to_ensembl = {}
        for idx, row in self.adata.var.iterrows():
            common_to_ensembl[row['gene_name']] = row['ensembl_id']
        
        def condition2pert(condition: str):
            parts = condition.split("+")
            non_ctrl = [p for p in parts if p.lower() != "ctrl"]
            if len(non_ctrl) == 0:
                return -1
            return common_to_ensembl.get(non_ctrl[0], -1)
        
        cond_map = {c: condition2pert(c) for c in unique_conditions}         
        
        # # Handle gene names safely
        # if hasattr(self.adata.var, 'gene_name'):
        #     self.gene_list = np.array(self.adata.var.gene_name)
        # else:
        #     self.gene_list = np.array(self.adata.var.index)
        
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
            
            
                
            # Find the integer indices in the CURRENT adata var list
            # We compare adata.var['ensembl_id'] against our list of DE Ensembl IDs
            # deidx = np.where(self.adata.var['ensembl_id'].isin(de_ids))[0]
            
            if cond == "ctrl":
                de_genes = np.full(shape=(num_degenes,),fill_value=-1)
            elif 'rank_genes_groups_cov_all' in adata_.uns:
                de_genes = adata_.uns['rank_genes_groups_cov_all'][cond_name][:num_degenes]
            else:
                de_genes = adata_.uns['rank_genes_groups']["names"][cond][:num_degenes]

            de_ids = [self.common_to_ensembl.get(g) for g in de_genes]
            de_ids = [x for x in de_ids if x is not None] # Filter out failures
            target_idx = self.gene2num.get(cond_map[cond], -1)

            ## convert de_genes to ensembl ids if necessary
            # print(de_genes)
            # if not ens_id_check(de_genes[0]):
            #     de_genes = [common_to_ensembl.get(gene, None) for gene in de_genes]
            #     de_genes = [gene for gene in de_genes if gene is not None]          

            deidx = np.where(adata_.var["ensembl_id"].isin(de_ids))[0]
            padlen = num_degenes - len(deidx)
            if padlen > 0:
                deidx = np.pad(deidx, (0, padlen), constant_values=(-1))
            else:
                deidx = deidx[:num_degenes]
                
            self.pert2de[target_idx] = deidx
            # ## pad deidx to size 20.
            # padlen = num_degenes - len(deidx)
            # deidx = np.pad(deidx,(0,padlen),constant_values=(-1))
            # self.pert2de[self.gene2num.get(cond_map[cond],-1)] = deidx
        self.use_latents = use_latents
        print(f"Dataset Ready. Controls: {len(self.ctrl_idx)}, Perturbed: {self.n_perturbed}")

        self.pertnums_pert = self.pertnums[self.pertnums !=-1 ] ## subset of pertnums corresponding
        self.pert_idx_set = set(self.pertnums)
        self.pert_idx_set.discard(-1)
        self.pert_idx_set = np.array(list(self.pert_idx_set))
        
        print(self.pert2de)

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
    def sample_same_type(self,num_samples:int):
        ## sample a certain type of index and learn using it.
        chosen_pert = np.random.choice(self.pert_idx_set,size=1)
        total_indexset = np.where(self.pertnums_pert == chosen_pert)[0]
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






