import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np

class MyDataset(Dataset):
    def __init__(self, ctrl_x, pert_x, gene_pert_idx, de_genes, all_perts, batch_size=64, max_batch_size=None):
        self.ctrl_x = torch.FloatTensor(ctrl_x)
        self.pert_x = [torch.FloatTensor(a) for a in pert_x]
        self.gene_pert_idx = gene_pert_idx
        self.de_genes = torch.FloatTensor(de_genes) if de_genes is not None else None
        self.batch_size = batch_size
        self.max_batch_size = max_batch_size
        self.pert_names = all_perts

    def __len__(self):
        return len(self.pert_x)

    def __getitem__(self, idx):
        if self.max_batch_size is not None:
            random_idx_ctrl = range(len(self.ctrl_x)) if len(self.ctrl_x) <= self.max_batch_size else np.random.choice(range(len(self.ctrl_x)), (self.max_batch_size,), replace=False)
            random_idx_pert = range(len(self.pert_x[idx])) if len(self.pert_x[idx]) <= self.max_batch_size else np.random.choice(range(len(self.pert_x[idx])), (self.max_batch_size,), replace=False)
            return self.ctrl_x[random_idx_ctrl], self.gene_pert_idx[idx], self.pert_x[idx][random_idx_pert], self.de_genes[idx] if self.de_genes is not None else None, self.pert_names[idx]

        if self.batch_size is not None:
            random_idx_ctrl = np.random.choice(range(len(self.ctrl_x)), (self.batch_size,), replace=len(self.ctrl_x) < self.batch_size)
            random_idx_pert = np.random.choice(range(len(self.pert_x[idx])), (self.batch_size,), replace=len(self.pert_x[idx]) < self.batch_size)
            return self.ctrl_x[random_idx_ctrl], self.gene_pert_idx[idx], self.pert_x[idx][random_idx_pert], self.de_genes[idx] if self.de_genes is not None else None, self.pert_names[idx]
        else:
            random_idx_ctrl = np.random.choice(range(len(self.ctrl_x)), (len(self.pert_x[idx]),), replace=len(self.ctrl_x) < len(self.pert_x[idx]))
            return self.ctrl_x[random_idx_ctrl], self.gene_pert_idx[idx], self.pert_x[idx], self.de_genes[idx] if self.de_genes is not None else None, self.pert_names[idx]

def get_data(adata_ctrl, adata_pert, gene_pert_idx, de_genes, pert_names, batch_size=64, max_batch_size=None):
    ctrl_x = adata_ctrl.X.toarray()
    pert_x = adata_pert.X.toarray()
    pert_x = [pert_x[adata_pert.obs["condition"].to_numpy() == p] for p in pert_names]
    gene_pert_idx = [gene_pert_idx[p] for p in pert_names]
    de_genes = np.stack([de_genes[p] for p in pert_names], axis=0) if de_genes is not None else None
    ds = MyDataset(ctrl_x, pert_x, gene_pert_idx, de_genes, pert_names, batch_size=batch_size, max_batch_size=max_batch_size)
    return ds

