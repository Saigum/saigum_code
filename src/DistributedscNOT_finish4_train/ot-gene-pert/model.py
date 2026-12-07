import torch.nn as nn
import torch
import torch.nn.functional as F
from torch.nn import ModuleList
from torch_geometric.nn import GATConv, GATv2Conv, BatchNorm, GCN2Conv


class MLP(nn.Module):
    def __init__(self, input_dim, latent_size_list, output_dim, dropout=0):
        super().__init__()
        layer_list = []

        if latent_size_list is not None:
            layer_list.append(nn.Linear(input_dim, latent_size_list[0]))
            layer_list.append(nn.ReLU())
            layer_list.append(nn.Dropout(p=dropout))

            for i in range(len(latent_size_list) - 1):
                layer_list.append(nn.Linear(latent_size_list[i], latent_size_list[i + 1]))
                layer_list.append(nn.ReLU())
                layer_list.append(nn.Dropout(p=dropout))

            layer_list.append(nn.Linear(latent_size_list[-1], output_dim))
        else:
            layer_list.append(nn.Linear(input_dim, output_dim))
        self.net = nn.Sequential(*layer_list)

    def forward(self, x):
        return self.net(x)

class ModelFlexibleEmbs(nn.Module):
    def __init__(self, encoder, decoder, pert_adapters, gene_weight_net, embs_weight_net, noise_dim=10, x_latent_dim=64, p_latent_dim=64):
        super().__init__()

        self.encoder = encoder
        self.decoder = decoder
        self.pert_adapters = ModuleList(pert_adapters)
        self.gene_weight_net = gene_weight_net
        self.embs_weight_net = embs_weight_net
        self.noise_dim = noise_dim
        self.x_latent_dim = x_latent_dim
        self.p_latent_dim = p_latent_dim

    def forward(self, x, gene_embs, gene_pert_idx):
        if gene_pert_idx is not None:
            pert_embs = []
            n_embs = len(gene_embs)
            for i in range(n_embs):
                pert_embs.append(self.pert_adapters[i](gene_embs[i][gene_pert_idx])) # n_genes x latent
            pert_embs = torch.stack(pert_embs) # n_embs x n_genes x latent
            if self.embs_weight_net is not None:
                embs_weight = self.embs_weight_net(pert_embs) # n_embs x n_genes x 1
                embs_weight = torch.nn.Softmax(dim=0)(embs_weight) # n_embs x n_genes x 1
                pert_embs = (pert_embs * embs_weight).sum(0) # n_genes x latent
            else:
                pert_embs = pert_embs.mean(0) # n_genes x latent
            if self.gene_weight_net is not None:
                gene_weight = self.gene_weight_net(pert_embs) # n_genes x 1
                gene_weight = torch.nn.Softmax(dim=0)(gene_weight) * len(gene_pert_idx) # n_genes x 1
                pert = (pert_embs * gene_weight).sum(0, keepdim=True) # 1 x latent
            else:
                pert = pert_embs.sum(0, keepdim=True) # 1 x latent
            pert = pert.repeat(x.size(0), 1) # cells x latent
        else:
            pert = torch.zeros((x.size(0), self.p_latent_dim), device=x.device)
        z = self.encoder(torch.cat([x, pert], dim=-1))
        noise = torch.randn((x.size(0), self.noise_dim), device=x.device)
        pert_x = self.decoder(torch.cat([z, pert, noise], dim=-1))
        return pert_x
    
