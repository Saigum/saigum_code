"""Optional in-memory expression cache for cell_load PerturbationDataset.

cell_load reads every cell row from the H5AD through h5py (several object
lookups per row, single-threaded with ``num_workers=0``).  For full-gene
benchmarks of modest size (e.g. Norman: ~56k cells x 5k genes = ~1.1 GB
dense float32) this dominates the training step time.  When enabled, ``X`` is
densified once per file and rows are served from memory.  Values are identical
to ``PerturbationDataset._fetch_gene_expression_raw``; downsampling and obsm
embeddings keep the original code path.

Enable with ``STATE_IN_MEMORY_X=1``.
"""

from __future__ import annotations

import logging
import os

import numpy as np
import torch

logger = logging.getLogger(__name__)

_DENSE_X: dict[str, np.ndarray] = {}
_PATCHED = False


def _load_dense_x(h5_path: str) -> np.ndarray:
    matrix = _DENSE_X.get(h5_path)
    if matrix is not None:
        return matrix
    import h5py
    import scipy.sparse as sp

    with h5py.File(h5_path, "r") as handle:
        group = handle["X"]
        if isinstance(group, h5py.Group) and group.attrs.get("encoding-type") == "csr_matrix":
            shape = tuple(int(v) for v in group.attrs["shape"])
            csr = sp.csr_matrix(
                (
                    np.asarray(group["data"], dtype=np.float32),
                    np.asarray(group["indices"]),
                    np.asarray(group["indptr"]),
                ),
                shape=shape,
            )
            matrix = csr.toarray()
        elif isinstance(group, h5py.Dataset):
            matrix = np.asarray(group, dtype=np.float32)
        else:
            raise ValueError(f"Unsupported X encoding in {h5_path}: {dict(group.attrs)}")
    matrix = np.ascontiguousarray(matrix, dtype=np.float32)
    matrix.setflags(write=False)
    logger.info("Loaded dense X %s (%.2f GB) from %s", matrix.shape, matrix.nbytes / 1024**3, h5_path)
    _DENSE_X[h5_path] = matrix
    return matrix


def maybe_enable_in_memory_x() -> bool:
    """Patch PerturbationDataset row fetching if STATE_IN_MEMORY_X is set."""
    global _PATCHED
    if os.environ.get("STATE_IN_MEMORY_X", "0").lower() not in ("1", "true", "yes"):
        return False
    if _PATCHED:
        return True
    from cell_load.dataset._perturbation import PerturbationDataset

    original_fetch = PerturbationDataset.fetch_gene_expression

    def fetch_gene_expression(self, idx: int) -> torch.Tensor:
        if self.downsample is not None and self.downsample != 1.0:
            return original_fetch(self, idx)
        matrix = _load_dense_x(str(self.h5_path))
        return torch.from_numpy(matrix[int(idx)].copy())

    PerturbationDataset.fetch_gene_expression = fetch_gene_expression
    _PATCHED = True
    print("STATE_IN_MEMORY_X=1: serving cell_load expression rows from a dense in-memory X")
    return True


def preload_in_memory_x(data_module) -> None:
    """Densify X in the parent process so forked loader workers share it."""
    if not _PATCHED:
        return
    for subsets in (data_module.train_datasets, data_module.val_datasets, data_module.test_datasets):
        for subset in subsets or []:
            _load_dense_x(str(subset.dataset.h5_path))
