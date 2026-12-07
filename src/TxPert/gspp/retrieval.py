"""Small, dependency-free retrieval memory for perturbation deltas."""

from __future__ import annotations

from typing import Iterable, Optional, Sequence

import torch
import torch.nn.functional as F


class DeltaRetrievalBank:
    """Cosine Top-K retrieval over detached embedding/delta pairs.

    The bank is intentionally a plain object rather than a trainable module.
    Embedding keys and deltas are snapshots of the training set; the model can
    refresh the keys as its perturbation encoder changes.
    """

    def __init__(self, top_k: int = 5, temperature: float = 0.1):
        if top_k < 1:
            raise ValueError("top_k must be positive")
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.top_k = int(top_k)
        self.temperature = float(temperature)
        self.keys = torch.empty(0)
        self.deltas = torch.empty(0)
        self.labels: list[str] = []

    @property
    def available(self) -> bool:
        return self.keys.ndim == 2 and self.keys.shape[0] > 0

    def set(self, keys: torch.Tensor, deltas: torch.Tensor, labels: Iterable[str]) -> None:
        keys = torch.as_tensor(keys).detach().float()
        deltas = torch.as_tensor(deltas).detach().float()
        labels = [str(label) for label in labels]
        if keys.ndim != 2 or deltas.ndim != 2:
            raise ValueError("retrieval keys and deltas must be rank-2 tensors")
        if keys.shape[0] != deltas.shape[0] or keys.shape[0] != len(labels):
            raise ValueError("retrieval keys, deltas, and labels must have equal length")
        if keys.shape[0] == 0:
            raise ValueError("retrieval bank cannot be empty")
        self.keys = keys
        self.deltas = deltas
        self.labels = labels

    def to(self, device: torch.device | str) -> "DeltaRetrievalBank":
        self.keys = self.keys.to(device)
        self.deltas = self.deltas.to(device)
        return self

    def query(
        self,
        queries: torch.Tensor,
        exclude_labels: Optional[Sequence[object]] = None,
    ) -> torch.Tensor:
        """Return a weighted average delta for each query.

        ``exclude_labels`` is used during training for leave-one-perturbation-
        out retrieval. The current perturbation is excluded by condition name,
        not by individual cell, preventing target leakage through replicate
        cells.
        """
        if not self.available:
            return queries.new_zeros((queries.shape[0], 0))
        if queries.ndim != 2 or queries.shape[1] != self.keys.shape[1]:
            raise ValueError(
                f"query dimension {tuple(queries.shape)} does not match "
                f"bank keys {tuple(self.keys.shape)}"
            )

        keys = self.keys.to(queries.device)
        deltas = self.deltas.to(queries.device)
        scores = F.normalize(queries, dim=-1) @ F.normalize(keys, dim=-1).T

        if exclude_labels is not None:
            if len(exclude_labels) != queries.shape[0]:
                raise ValueError("exclude_labels must have one entry per query")
            for row, label in enumerate(exclude_labels):
                if label is None:
                    continue
                excluded = torch.tensor(
                    [candidate != str(label) for candidate in self.labels],
                    dtype=torch.bool,
                    device=queries.device,
                )
                if excluded.any():
                    scores[row, ~excluded] = -torch.inf

        k = min(self.top_k, scores.shape[1])
        top_scores, top_indices = torch.topk(scores, k=k, dim=-1)
        valid = torch.isfinite(top_scores)
        safe_scores = torch.where(valid, top_scores, torch.zeros_like(top_scores))
        weights = torch.softmax(safe_scores / self.temperature, dim=-1)
        weights = torch.where(valid, weights, torch.zeros_like(weights))
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        retrieved = deltas[top_indices]
        return (weights.unsqueeze(-1) * retrieved).sum(dim=1)
