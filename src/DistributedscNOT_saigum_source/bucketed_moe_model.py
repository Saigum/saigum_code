from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans
from torch.nn import ModuleList


@dataclass
class BucketMetadata:
    hard_assignments: torch.Tensor
    soft_assignments: torch.Tensor
    centroids: torch.Tensor


def cluster_llm_embeddings(
    gene_llm: torch.Tensor,
    num_buckets: int,
    seed: int = 0,
    softmax_temperature: float = 0.35,
    normalize: bool = True,
) -> BucketMetadata:
    """
    Cluster perturbation-gene LLM embeddings into reusable functional buckets.

    Returns both hard labels and soft memberships so the model can use either.
    """
    if gene_llm.ndim != 2:
        raise ValueError(f"gene_llm must be rank-2, got shape={tuple(gene_llm.shape)}")
    if gene_llm.size(0) < num_buckets:
        raise ValueError(
            f"num_buckets={num_buckets} exceeds number of perturbation genes={gene_llm.size(0)}"
        )

    gene_llm_cpu = gene_llm.detach().float().cpu()
    if normalize:
        gene_llm_cpu = F.normalize(gene_llm_cpu, dim=-1)

    kmeans = KMeans(n_clusters=num_buckets, n_init=10, random_state=seed)
    hard_assignments_np = kmeans.fit_predict(gene_llm_cpu.numpy())
    centroids = torch.tensor(kmeans.cluster_centers_, dtype=torch.float32)

    if normalize:
        centroids = F.normalize(centroids, dim=-1)

    distances = torch.cdist(gene_llm_cpu, centroids, p=2)
    logits = -distances / max(float(softmax_temperature), 1e-6)
    soft_assignments = torch.softmax(logits, dim=-1)
    hard_assignments = torch.tensor(hard_assignments_np, dtype=torch.long)

    return BucketMetadata(
        hard_assignments=hard_assignments,
        soft_assignments=soft_assignments,
        centroids=centroids,
    )


class ExpertMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class BucketedMoEPertNet(nn.Module):
    """
    MoE perturbation model routed by learned/clustered functional bucket profiles.

    - Buckets are computed from perturbation-gene LLM embeddings.
    - A perturbation set is mapped to a soft bucket profile.
    - Experts share training across genes that land in similar buckets.
    """

    def __init__(
        self,
        n_genes: int,
        pert_adapters: list[nn.Module],
        bucket_soft_assignments: torch.Tensor,
        bucket_centroids: torch.Tensor,
        bucket_hard_assignments: torch.Tensor | None = None,
        gene_weight_net: nn.Module | None = None,
        embs_weight_net: nn.Module | None = None,
        x_latent_dim: int = 64,
        p_latent_dim: int = 64,
        hidden_dim: int = 128,
        dropout: float = 0.1,
        routing_mode: str = "soft",
        router_hidden_dim: int = 64,
        top_k: int = 2,
    ):
        super().__init__()
        self.n_genes = n_genes
        self.p_latent_dim = p_latent_dim
        self.x_latent_dim = x_latent_dim
        self.hidden_dim = hidden_dim
        self.routing_mode = routing_mode
        self.top_k = top_k

        self.pert_adapters = ModuleList(pert_adapters)
        self.gene_weight_net = gene_weight_net
        self.embs_weight_net = embs_weight_net

        self.register_buffer("bucket_soft_assignments", bucket_soft_assignments.float())
        self.register_buffer("bucket_centroids", bucket_centroids.float())
        if bucket_hard_assignments is None:
            bucket_hard_assignments = bucket_soft_assignments.argmax(dim=-1)
        self.register_buffer("bucket_hard_assignments", bucket_hard_assignments.long())

        self.num_buckets = bucket_soft_assignments.size(1)

        self.ctrl_encoder = nn.Sequential(
            nn.Linear(n_genes, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, x_latent_dim),
        )
        self.bucket_profile_proj = nn.Sequential(
            nn.Linear(self.num_buckets, router_hidden_dim),
            nn.GELU(),
        )
        self.bucket_centroid_proj = nn.Sequential(
            nn.Linear(bucket_centroids.size(1), p_latent_dim),
            nn.GELU(),
        )
        self.router = nn.Sequential(
            nn.Linear(x_latent_dim + p_latent_dim + router_hidden_dim, router_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(router_hidden_dim, self.num_buckets),
        )

        expert_input_dim = n_genes + x_latent_dim + p_latent_dim + router_hidden_dim
        self.experts = nn.ModuleList(
            [
                ExpertMLP(
                    input_dim=expert_input_dim,
                    hidden_dim=hidden_dim,
                    output_dim=n_genes,
                    dropout=dropout,
                )
                for _ in range(self.num_buckets)
            ]
        )
        self.output_layer_norm = nn.LayerNorm(n_genes)

        self.last_gene_weights: torch.Tensor | None = None
        self.last_bucket_profile: torch.Tensor | None = None
        self.last_router_weights: torch.Tensor | None = None

    def _aggregate_sources(self, gene_embs: list[torch.Tensor], idx_t: torch.Tensor) -> torch.Tensor:
        adapted = [adapter(gene_embs[i][idx_t]) for i, adapter in enumerate(self.pert_adapters)]
        stacked = torch.stack(adapted, dim=0)
        if self.embs_weight_net is not None:
            source_weights = torch.softmax(self.embs_weight_net(stacked), dim=0)
            return (stacked * source_weights).sum(dim=0)
        return stacked.mean(dim=0)

    def _aggregate_perturbation_set(
        self,
        gene_embs: list[torch.Tensor],
        gene_pert_idx,
        batch_size: int,
        device: torch.device,
    ):
        if gene_pert_idx is None or len(gene_pert_idx) == 0:
            zero_ctx = torch.zeros(batch_size, self.p_latent_dim, device=device)
            zero_bucket = torch.zeros(batch_size, self.num_buckets, device=device)
            zero_summary = torch.zeros(batch_size, self.p_latent_dim, device=device)
            self.last_gene_weights = None
            self.last_bucket_profile = None
            return zero_ctx, zero_bucket, zero_summary

        idx_t = torch.as_tensor(gene_pert_idx, dtype=torch.long, device=device)
        per_gene_embs = self._aggregate_sources(gene_embs, idx_t)

        if self.gene_weight_net is not None:
            gene_weights = torch.softmax(self.gene_weight_net(per_gene_embs), dim=0)
        else:
            gene_weights = torch.full(
                (idx_t.numel(), 1),
                1.0 / max(idx_t.numel(), 1),
                device=device,
            )

        pert_ctx = (per_gene_embs * gene_weights).sum(dim=0, keepdim=True)
        pert_ctx = pert_ctx.expand(batch_size, -1)

        bucket_memberships = self.bucket_soft_assignments.index_select(0, idx_t)
        bucket_profile = (bucket_memberships * gene_weights).sum(dim=0, keepdim=True)
        bucket_profile = bucket_profile.expand(batch_size, -1)

        centroid_summary = bucket_profile[:1] @ self.bucket_centroids
        centroid_summary = self.bucket_centroid_proj(centroid_summary).expand(batch_size, -1)

        self.last_gene_weights = gene_weights.detach().squeeze(-1).cpu()
        self.last_bucket_profile = bucket_profile[:1].detach().cpu()
        return pert_ctx, bucket_profile, centroid_summary

    def _route(self, router_logits: torch.Tensor, bucket_profile: torch.Tensor) -> torch.Tensor:
        if self.routing_mode == "hard":
            top_idx = router_logits.argmax(dim=-1)
            return F.one_hot(top_idx, num_classes=self.num_buckets).float()

        if self.routing_mode == "bucket_hard":
            top_idx = bucket_profile.argmax(dim=-1)
            return F.one_hot(top_idx, num_classes=self.num_buckets).float()

        if self.routing_mode == "topk":
            k = min(self.top_k, self.num_buckets)
            probs = torch.softmax(router_logits, dim=-1)
            top_vals, top_idx = torch.topk(probs, k=k, dim=-1)
            sparse = torch.zeros_like(probs)
            sparse.scatter_(1, top_idx, top_vals)
            return sparse / sparse.sum(dim=-1, keepdim=True).clamp_min(1e-8)

        if self.routing_mode == "bucket_soft":
            return bucket_profile

        return torch.softmax(router_logits, dim=-1)

    def forward(self, x, gene_embs, gene_pert_idx):
        batch_size = x.size(0)
        device = x.device

        ctrl_latent = self.ctrl_encoder(x)
        pert_ctx, bucket_profile, centroid_summary = self._aggregate_perturbation_set(
            gene_embs=gene_embs,
            gene_pert_idx=gene_pert_idx,
            batch_size=batch_size,
            device=device,
        )
        bucket_profile_hidden = self.bucket_profile_proj(bucket_profile)
        router_input = torch.cat([ctrl_latent, pert_ctx, bucket_profile_hidden], dim=-1)
        router_logits = self.router(router_input)
        router_weights = self._route(router_logits, bucket_profile)
        self.last_router_weights = router_weights[:1].detach().cpu()

        expert_input = torch.cat([x, ctrl_latent, pert_ctx + centroid_summary, bucket_profile_hidden], dim=-1)
        expert_outputs = torch.stack([expert(expert_input) for expert in self.experts], dim=1)
        mixed_delta = (expert_outputs * router_weights.unsqueeze(-1)).sum(dim=1)

        return x + self.output_layer_norm(mixed_delta)
