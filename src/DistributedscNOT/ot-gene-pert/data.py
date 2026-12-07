import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np


def _dense_float32(matrix):
    """Materialize one float32 array without an intermediate float64 copy."""
    # AnnData commonly stores X as scipy sparse.  Converting the sparse matrix
    # to float32 before densifying avoids the large float64 peak caused by
    # ``X.toarray()`` followed by ``torch.FloatTensor``.
    if hasattr(matrix, "dtype") and matrix.dtype != np.float32:
        matrix = matrix.astype(np.float32)
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()
    return np.asarray(matrix, dtype=np.float32)


def _sample_indices(size, sample_size):
    """Fast equivalent of the old choice(..., replace=...) behavior."""
    if sample_size <= 0:
        return np.empty(0, dtype=np.int64)
    if size >= sample_size:
        return np.random.choice(size, sample_size, replace=False)
    return np.random.randint(size, size=sample_size, dtype=np.int64)

class MyDataset(Dataset):
    def __init__(
        self,
        ctrl_x,
        pert_x,
        gene_pert_idx,
        de_genes,
        all_perts,
        batch_size=64,
        max_batch_size=None,
        *,
        pert_matrix=None,
        pert_condition_indices=None,
    ):
        # from_numpy shares the already-materialized float32 storage.  The
        # previous FloatTensor(...) call copied every split a second time.
        self.ctrl_x = torch.from_numpy(np.asarray(ctrl_x, dtype=np.float32))
        self.pert_matrix = (
            torch.from_numpy(np.asarray(pert_matrix, dtype=np.float32))
            if pert_matrix is not None
            else None
        )
        self.pert_condition_indices = pert_condition_indices
        self.pert_x = (
            None
            if self.pert_matrix is not None and pert_condition_indices is not None
            else [torch.from_numpy(np.asarray(a, dtype=np.float32)) for a in pert_x]
        )
        self.gene_pert_idx = gene_pert_idx
        self.de_genes = torch.from_numpy(np.asarray(de_genes, dtype=np.float32)) if de_genes is not None else None
        self.batch_size = batch_size
        self.max_batch_size = max_batch_size
        self.pert_names = all_perts

    def __len__(self):
        return len(self.pert_condition_indices) if self.pert_condition_indices is not None else len(self.pert_x)

    def _perturbation_size(self, idx):
        if self.pert_condition_indices is not None:
            return len(self.pert_condition_indices[idx])
        return len(self.pert_x[idx])

    def _select_perturbations(self, idx, selection):
        if self.pert_condition_indices is not None:
            condition_indices = self.pert_condition_indices[idx]
            if isinstance(selection, np.ndarray):
                selection = condition_indices[selection]
            else:
                selection = condition_indices
            return self.pert_matrix[selection]
        return self.pert_x[idx][selection]

    def __getitem__(self, idx):
        if self.max_batch_size is not None:
            random_idx_ctrl = np.arange(len(self.ctrl_x)) if len(self.ctrl_x) <= self.max_batch_size else _sample_indices(len(self.ctrl_x), self.max_batch_size)
            random_idx_pert = np.arange(self._perturbation_size(idx)) if self._perturbation_size(idx) <= self.max_batch_size else _sample_indices(self._perturbation_size(idx), self.max_batch_size)
            return self.ctrl_x[random_idx_ctrl], self.gene_pert_idx[idx], self._select_perturbations(idx, random_idx_pert), self.de_genes[idx] if self.de_genes is not None else None, self.pert_names[idx]

        if self.batch_size is not None:
            random_idx_ctrl = _sample_indices(len(self.ctrl_x), self.batch_size)
            random_idx_pert = _sample_indices(self._perturbation_size(idx), self.batch_size)
            return self.ctrl_x[random_idx_ctrl], self.gene_pert_idx[idx], self._select_perturbations(idx, random_idx_pert), self.de_genes[idx] if self.de_genes is not None else None, self.pert_names[idx]
        else:
            random_idx_ctrl = _sample_indices(len(self.ctrl_x), self._perturbation_size(idx))
            return self.ctrl_x[random_idx_ctrl], self.gene_pert_idx[idx], self._select_perturbations(idx, None), self.de_genes[idx] if self.de_genes is not None else None, self.pert_names[idx]

def get_data(adata_ctrl, adata_pert, gene_pert_idx, de_genes, pert_names, batch_size=64, max_batch_size=None):
    ctrl_x = _dense_float32(adata_ctrl.X)
    pert_matrix = _dense_float32(adata_pert.X)
    conditions = adata_pert.obs["condition"].to_numpy()
    pert_condition_indices = [np.flatnonzero(conditions == p) for p in pert_names]
    gene_pert_idx = [gene_pert_idx[p] for p in pert_names]
    de_genes = np.stack([de_genes[p] for p in pert_names], axis=0) if de_genes is not None else None
    ds = MyDataset(
        ctrl_x,
        None,
        gene_pert_idx,
        de_genes,
        pert_names,
        batch_size=batch_size,
        max_batch_size=max_batch_size,
        pert_matrix=pert_matrix,
        pert_condition_indices=pert_condition_indices,
    )
    return ds
