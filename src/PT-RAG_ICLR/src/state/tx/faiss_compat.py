"""Small NumPy fallback for the subset of FAISS used by PT-RAG.

The benchmark uses ``IndexFlatL2`` only for a small perturbation bank.  If
faiss-cpu is installed, the repository continues to use it; otherwise this
fallback keeps the training and prediction paths functional without changing
the retrieval semantics.
"""

from __future__ import annotations

import pickle
import types

import numpy as np


def normalize_L2(array: np.ndarray) -> None:
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    array /= np.maximum(norms, 1e-12)


class IndexFlatL2:
    def __init__(self, dimension: int):
        self.dimension = int(dimension)
        self.vectors = np.empty((0, self.dimension), dtype=np.float32)

    @property
    def ntotal(self) -> int:
        return int(self.vectors.shape[0])

    def reset(self) -> None:
        self.vectors = np.empty((0, self.dimension), dtype=np.float32)

    def add(self, vectors: np.ndarray) -> None:
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[1] != self.dimension:
            raise ValueError(f"Expected [N, {self.dimension}] vectors; got {vectors.shape}")
        self.vectors = np.concatenate((self.vectors, vectors), axis=0)

    def search(self, queries: np.ndarray, k: int):
        queries = np.asarray(queries, dtype=np.float32)
        if self.ntotal == 0:
            return (
                np.full((len(queries), k), np.inf, dtype=np.float32),
                np.zeros((len(queries), k), dtype=np.int64),
            )
        distances = ((queries[:, None, :] - self.vectors[None, :, :]) ** 2).sum(axis=2)
        order = np.argsort(distances, axis=1)[:, : min(k, self.ntotal)]
        values = np.take_along_axis(distances, order, axis=1)
        if order.shape[1] < k:
            pad = k - order.shape[1]
            order = np.pad(order, ((0, 0), (0, pad)), constant_values=0)
            values = np.pad(values, ((0, 0), (0, pad)), constant_values=np.inf)
        return values.astype(np.float32), order.astype(np.int64)

    def reconstruct_n(self, start: int, count: int) -> np.ndarray:
        return self.vectors[start : start + count].copy()


def write_index(index: IndexFlatL2, path: str) -> None:
    with open(path, "wb") as handle:
        pickle.dump(index, handle)


def read_index(path: str) -> IndexFlatL2:
    with open(path, "rb") as handle:
        return pickle.load(handle)


faiss = types.SimpleNamespace(
    IndexFlatL2=IndexFlatL2,
    normalize_L2=normalize_L2,
    write_index=write_index,
    read_index=read_index,
)
