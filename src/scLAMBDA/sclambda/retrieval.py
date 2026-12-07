"""Retrieval memory for control-centered perturbation deltas."""

from __future__ import annotations

from typing import Iterable, Optional

import numpy as np
import torch


class DeltaRetrievalBank:
    """A detached cosine Top-K bank of perturbation embeddings and deltas."""

    def __init__(self, top_k: int = 5, temperature: float = 0.1):
        if top_k < 1:
            raise ValueError("top_k must be positive")
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.top_k = int(top_k)
        self.temperature = float(temperature)
        self.keys = np.empty((0, 0), dtype=np.float32)
        self.deltas = np.empty((0, 0), dtype=np.float32)
        self.labels: list[str] = []

    @property
    def available(self) -> bool:
        return self.keys.ndim == 2 and self.keys.shape[0] > 0

    def set(self, keys: np.ndarray, deltas: np.ndarray, labels: Iterable[str]) -> None:
        keys = np.asarray(keys, dtype=np.float32)
        deltas = np.asarray(deltas, dtype=np.float32)
        labels = [str(label) for label in labels]
        if keys.ndim != 2 or deltas.ndim != 2:
            raise ValueError("retrieval keys and deltas must be rank-2 arrays")
        if keys.shape[0] != deltas.shape[0] or keys.shape[0] != len(labels):
            raise ValueError("retrieval keys, deltas, and labels must have equal length")
        if keys.shape[0] == 0:
            raise ValueError("retrieval bank cannot be empty")
        self.keys = keys
        self.deltas = deltas
        self.labels = labels

    def query(
        self,
        queries: torch.Tensor,
        exclude_labels: Optional[Iterable[object]] = None,
        exclude_exact: bool = False,
    ) -> torch.Tensor:
        if not self.available:
            return queries.new_zeros((queries.shape[0], 0))
        keys = torch.as_tensor(self.keys, dtype=queries.dtype, device=queries.device)
        deltas = torch.as_tensor(self.deltas, dtype=queries.dtype, device=queries.device)
        query_norm = torch.nn.functional.normalize(queries, dim=-1)
        key_norm = torch.nn.functional.normalize(keys, dim=-1)
        scores = query_norm @ key_norm.T

        if exclude_exact:
            exact = torch.isclose(
                scores, torch.ones_like(scores), atol=1e-6, rtol=1e-6
            )
            scores = scores.masked_fill(exact, -torch.inf)

        if exclude_labels is not None:
            exclude_labels = list(exclude_labels)
            if len(exclude_labels) != queries.shape[0]:
                raise ValueError("exclude_labels must have one entry per query")
            for row, label in enumerate(exclude_labels):
                if label is None:
                    continue
                mask = torch.tensor(
                    [candidate != str(label) for candidate in self.labels],
                    dtype=torch.bool,
                    device=queries.device,
                )
                if mask.any():
                    scores[row, ~mask] = -torch.inf

        k = min(self.top_k, scores.shape[1])
        top_scores, top_indices = torch.topk(scores, k=k, dim=-1)
        valid = torch.isfinite(top_scores)
        safe_scores = torch.where(valid, top_scores, torch.zeros_like(top_scores))
        weights = torch.softmax(safe_scores / self.temperature, dim=-1)
        weights = torch.where(valid, weights, torch.zeros_like(weights))
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        return (
            weights.unsqueeze(-1) * deltas[top_indices]
        ).sum(dim=1)
