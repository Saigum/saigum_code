import torch
import torch.nn as nn
from torch.nn import ModuleList
from torch_geometric.nn import LayerNorm as PyGLayerNorm
from torch_geometric.nn import TransformerConv


class GraphTransformerEncoder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int,
        heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.dropout = dropout
        self.input_linear = nn.Linear(in_channels, hidden_channels)
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()

        for _ in range(num_layers):
            self.convs.append(
                TransformerConv(
                    in_channels=hidden_channels,
                    out_channels=hidden_channels // heads,
                    heads=heads,
                    concat=True,
                    beta=True,
                    dropout=dropout,
                )
            )
            self.norms.append(PyGLayerNorm(hidden_channels))

        self.output_linear = nn.Linear(hidden_channels, out_channels)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = self.input_linear(x)
        for conv, norm in zip(self.convs, self.norms):
            x_res = x
            x = norm(x)
            x = conv(x, edge_index)
            x = torch.relu(x_res + x)
            x = nn.functional.dropout(x, p=self.dropout, training=self.training)
        return self.output_linear(x)


class PCNetFlexibleEmbs(nn.Module):
    """
    ModelFlexibleEmbs with a PCNet graph branch added on top of the strong latent path.

    The baseline MLP path remains intact for performance.
    The PCNet branch injects perturbation signal into the corresponding assay genes,
    diffuses it over the fixed graph, and contributes a gated residual correction.
    """

    def __init__(
        self,
        encoder: nn.Module,
        decoder: nn.Module,
        pert_adapters: list[nn.Module],
        gene_weight_net: nn.Module | None,
        embs_weight_net: nn.Module | None,
        edge_index: torch.Tensor,
        pert_to_gene_idx: torch.Tensor,
        n_genes: int,
        noise_dim: int = 10,
        x_latent_dim: int = 64,
        p_latent_dim: int = 64,
        graph_hidden_dim: int = 64,
        gnn_layers: int = 2,
        gnn_heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.pert_adapters = ModuleList(pert_adapters)
        self.gene_weight_net = gene_weight_net
        self.embs_weight_net = embs_weight_net
        self.noise_dim = noise_dim
        self.x_latent_dim = x_latent_dim
        self.p_latent_dim = p_latent_dim
        self.n_genes = n_genes
        self.graph_hidden_dim = graph_hidden_dim

        self.register_buffer("edge_index", edge_index.long())
        self.register_buffer("pert_to_gene_idx", pert_to_gene_idx.long())

        self.input_layer_norm = nn.LayerNorm(n_genes)
        self.expr_encoder = nn.Parameter(torch.randn(n_genes, graph_hidden_dim) * 0.02)
        self.gene_identity = nn.Embedding(n_genes, graph_hidden_dim)
        self.pert_to_graph = nn.Sequential(
            nn.Linear(p_latent_dim, graph_hidden_dim),
            nn.GELU(),
            nn.Linear(graph_hidden_dim, graph_hidden_dim),
        )
        self.gnn = GraphTransformerEncoder(
            in_channels=graph_hidden_dim,
            hidden_channels=graph_hidden_dim,
            out_channels=graph_hidden_dim,
            num_layers=gnn_layers,
            heads=gnn_heads,
            dropout=dropout,
        )
        self.graph_decoder = nn.Sequential(
            nn.Linear(graph_hidden_dim * 3, graph_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(graph_hidden_dim, 1),
        )
        self.graph_summary = nn.Sequential(
            nn.LayerNorm(graph_hidden_dim),
            nn.Linear(graph_hidden_dim, graph_hidden_dim),
            nn.GELU(),
        )
        self.fusion_gate = nn.Sequential(
            nn.Linear(x_latent_dim + p_latent_dim + graph_hidden_dim, graph_hidden_dim),
            nn.GELU(),
            nn.Linear(graph_hidden_dim, 1),
        )
        nn.init.constant_(self.fusion_gate[-1].bias, -2.0)
        self.dropout = nn.Dropout(dropout)

        self.last_pert_gene_weights: torch.Tensor | None = None
        self.last_seeded_gene_indices: torch.Tensor | None = None

    def _batch_edge_index(self, batch_size: int) -> torch.Tensor:
        if self.edge_index.numel() == 0:
            return self.edge_index
        offsets = torch.arange(batch_size, device=self.edge_index.device) * self.n_genes
        ei = self.edge_index.unsqueeze(0).expand(batch_size, -1, -1)
        return (ei + offsets.view(batch_size, 1, 1)).permute(1, 0, 2).reshape(2, -1)

    def _aggregate_perturbations(
        self,
        gene_embs: list[torch.Tensor],
        gene_pert_idx,
        batch_size: int,
        device: torch.device,
    ):
        if gene_pert_idx is None or len(gene_pert_idx) == 0:
            zero_ctx = torch.zeros(batch_size, self.p_latent_dim, device=device)
            self.last_pert_gene_weights = None
            self.last_seeded_gene_indices = None
            return zero_ctx, None, None, None

        idx_t = torch.as_tensor(gene_pert_idx, dtype=torch.long, device=device)
        per_source = []
        for i, adapter in enumerate(self.pert_adapters):
            per_source.append(adapter(gene_embs[i][idx_t]))
        pert_embs = torch.stack(per_source, dim=0)

        if self.embs_weight_net is not None:
            source_weights = torch.softmax(self.embs_weight_net(pert_embs), dim=0)
            per_gene_embs = (pert_embs * source_weights).sum(dim=0)
        else:
            per_gene_embs = pert_embs.mean(dim=0)

        if self.gene_weight_net is not None:
            gene_weights = torch.softmax(self.gene_weight_net(per_gene_embs), dim=0)
            pert_ctx = (per_gene_embs * (gene_weights * idx_t.numel())).sum(dim=0, keepdim=True)
        else:
            gene_weights = torch.full(
                (idx_t.numel(), 1),
                1.0 / max(idx_t.numel(), 1),
                device=device,
            )
            pert_ctx = per_gene_embs.sum(dim=0, keepdim=True)

        self.last_pert_gene_weights = gene_weights.detach().squeeze(-1).cpu()
        seeded_gene_idx = self.pert_to_gene_idx.index_select(0, idx_t)
        self.last_seeded_gene_indices = seeded_gene_idx.detach().cpu()
        return pert_ctx.expand(batch_size, -1), per_gene_embs, gene_weights, idx_t

    def forward(self, x, gene_embs, gene_pert_idx):
        batch_size = x.size(0)
        device = x.device

        pert_ctx, per_gene_embs, gene_weights, idx_t = self._aggregate_perturbations(
            gene_embs=gene_embs,
            gene_pert_idx=gene_pert_idx,
            batch_size=batch_size,
            device=device,
        )

        z = self.encoder(torch.cat([x, pert_ctx], dim=-1))
        noise = torch.randn((batch_size, self.noise_dim), device=device)
        baseline_pred = self.decoder(torch.cat([z, pert_ctx, noise], dim=-1))

        x_norm = self.input_layer_norm(x)
        expr_emb = torch.einsum("bg,gh->bgh", x_norm, self.expr_encoder)
        gene_ids = torch.arange(self.n_genes, device=device).unsqueeze(0).expand(batch_size, -1)
        pos_emb = self.gene_identity(gene_ids)
        graph_pert_ctx = self.pert_to_graph(pert_ctx).unsqueeze(1)
        node_input = pos_emb + expr_emb + graph_pert_ctx

        if (
            idx_t is not None
            and per_gene_embs is not None
            and gene_weights is not None
            and self.pert_to_gene_idx.numel() > 0
        ):
            seeded_gene_idx = self.pert_to_gene_idx.index_select(0, idx_t)
            valid_mask = seeded_gene_idx >= 0
            if valid_mask.any():
                seeded_gene_idx = seeded_gene_idx[valid_mask]
                seeded_gene_embs = self.pert_to_graph(per_gene_embs[valid_mask])
                seeded_gene_embs = seeded_gene_embs * gene_weights[valid_mask]
                node_input[:, seeded_gene_idx, :] = node_input[:, seeded_gene_idx, :] + seeded_gene_embs.unsqueeze(0)

        node_feats = node_input.reshape(batch_size * self.n_genes, self.graph_hidden_dim)
        graph_out = self.gnn(node_feats, self._batch_edge_index(batch_size))
        graph_out = graph_out.view(batch_size, self.n_genes, self.graph_hidden_dim)

        graph_delta = self.graph_decoder(
            torch.cat(
                [
                    graph_out,
                    expr_emb,
                    graph_pert_ctx.expand(-1, self.n_genes, -1),
                ],
                dim=-1,
            )
        ).squeeze(-1)

        graph_summary = self.graph_summary(graph_out.mean(dim=1))
        gate = torch.sigmoid(
            self.fusion_gate(torch.cat([z, pert_ctx, graph_summary], dim=-1))
        )
        return baseline_pred + gate * self.dropout(graph_delta)
