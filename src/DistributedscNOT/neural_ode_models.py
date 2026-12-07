import torch
import torch.nn as nn


class StableMLPBlock(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, dropout: float = 0.1):
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim)
        self.norm = nn.LayerNorm(output_dim)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.linear(x)
        x = self.norm(x)
        x = self.activation(x)
        return self.dropout(x)


class GeneExpressionVAE(nn.Module):
    def __init__(
        self,
        input_dim: int,
        latent_dim: int = 64,
        hidden_dims: tuple[int, ...] = (1024, 512),
        dropout: float = 0.1,
    ):
        super().__init__()
        encoder_layers: list[nn.Module] = [nn.LayerNorm(input_dim)]
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            encoder_layers.append(StableMLPBlock(prev_dim, hidden_dim, dropout=dropout))
            prev_dim = hidden_dim
        self.encoder_backbone = nn.Sequential(*encoder_layers)
        self.mu_head = nn.Linear(prev_dim, latent_dim)
        self.logvar_head = nn.Linear(prev_dim, latent_dim)
        self.latent_norm = nn.LayerNorm(latent_dim)

        decoder_layers: list[nn.Module] = []
        prev_dim = latent_dim
        for hidden_dim in reversed(hidden_dims):
            decoder_layers.append(StableMLPBlock(prev_dim, hidden_dim, dropout=dropout))
            prev_dim = hidden_dim
        decoder_layers.append(nn.Linear(prev_dim, input_dim))
        self.decoder = nn.Sequential(*decoder_layers)
        self.output_norm = nn.LayerNorm(input_dim)
        self._reset_parameters()

    def _reset_parameters(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def encode_stats(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.nan_to_num(x, nan=0.0, posinf=1e4, neginf=-1e4)
        hidden = self.encoder_backbone(x)
        mu = self.latent_norm(self.mu_head(hidden))
        logvar = torch.clamp(self.logvar_head(hidden), min=-8.0, max=8.0)
        return mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std
        return torch.nan_to_num(z, nan=0.0, posinf=1e4, neginf=-1e4)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        z = torch.nan_to_num(z, nan=0.0, posinf=1e4, neginf=-1e4)
        reconstruction = self.decoder(z)
        return self.output_norm(reconstruction)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode_stats(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar, z


class ODEVectorField(nn.Module):
    def __init__(
        self,
        state_dim: int,
        hidden_dim: int,
        context_dim: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_norm = nn.LayerNorm(state_dim + context_dim)
        self.net = nn.Sequential(
            nn.Linear(state_dim + context_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, state_dim),
        )
        self._reset_parameters()

    def _reset_parameters(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, state: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        field_input = torch.cat([state, context], dim=-1)
        field_input = self.input_norm(field_input)
        derivative = self.net(field_input)
        return torch.nan_to_num(derivative, nan=0.0, posinf=1e4, neginf=-1e4)


class NeuralODETransport(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        max_num_perts: int,
        pert_embedding_dim: int = 64,
        ode_steps: int = 4,
        time_span: float = 1.0,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.ode_steps = max(1, int(ode_steps))
        self.time_span = float(time_span)
        self.input_norm = nn.LayerNorm(input_dim)
        self.pert_embedding = nn.Embedding(max_num_perts, pert_embedding_dim)
        self.vector_field = ODEVectorField(
            state_dim=input_dim,
            hidden_dim=hidden_dim,
            context_dim=pert_embedding_dim,
            dropout=dropout,
        )
        self.output_norm = nn.LayerNorm(input_dim)
        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.normal_(self.pert_embedding.weight, mean=0.0, std=0.02)

    def get_perturbation_embeddings(self, pertnums: torch.Tensor) -> torch.Tensor:
        return self.pert_embedding(pertnums)

    def _rk4_step(self, state: torch.Tensor, context: torch.Tensor, dt: float) -> torch.Tensor:
        k1 = self.vector_field(state, context)
        k2 = self.vector_field(state + 0.5 * dt * k1, context)
        k3 = self.vector_field(state + 0.5 * dt * k2, context)
        k4 = self.vector_field(state + dt * k3, context)
        next_state = state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return torch.nan_to_num(next_state, nan=0.0, posinf=1e4, neginf=-1e4)

    def forward(self, x: torch.Tensor, pertnums: torch.Tensor) -> torch.Tensor:
        state = torch.nan_to_num(x.float(), nan=0.0, posinf=1e4, neginf=-1e4)
        state = self.input_norm(state)
        context = self.get_perturbation_embeddings(pertnums)
        dt = self.time_span / float(self.ode_steps)

        for _ in range(self.ode_steps):
            state = self._rk4_step(state, context, dt)

        return self.output_norm(state)
