import argparse
import copy
import json
import os
from collections import defaultdict
from typing import Optional

os.environ.setdefault("NUMBA_CACHE_DIR", "./numba_cache")
os.environ.setdefault("MPLCONFIGDIR", "./matplotlib")

import numba

_original_numba_njit = numba.njit


def _non_caching_njit(*args, **kwargs):
    kwargs["cache"] = False
    return _original_numba_njit(*args, **kwargs)


numba.njit = _non_caching_njit

import numpy as np
import scanpy as sc
import torch
from geomloss import SamplesLoss
from pydantic import BaseModel, Field
from sklearn.model_selection import train_test_split
from torch.nn import functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
import yaml

from datasets import PerturbationDataset
from neural_ode_models import GeneExpressionVAE, NeuralODETransport
from utils import (
    CollectPValues,
    ExactEarthMoversDistanceAllPredictions,
    MMDAllPredictions,
    MeanAggregatedPseduoBulkMSE,
    PseudoBulkDeltaPearson,
    PseudoBulkPearson,
    PseudoBulkSignFlipPercentage,
    SinkhornAllPredictions,
    SlicedWassersteinAllPredictions,
    Wass2AllPredictions,
    perform_qc_log_data,
    pseudobulk_mse,
    valid_de_gene_indices,
)
import wandb


class _NoOpWandbRun:
    def log(self, *args, **kwargs):
        return None

    def finish(self):
        return None


def init_wandb_safely(**kwargs):
    try:
        return wandb.init(**kwargs)
    except Exception as exc:
        print(f"W&B disabled: {exc}")
        return _NoOpWandbRun()


class NeuralODEModelConfig(BaseModel):
    hidden_dim: int = 256
    use_latent: bool = True
    latent_dim: int = 64
    pert_embedding_dim: int = 64
    ode_steps: int = 4
    time_span: float = 1.0
    dropout: float = 0.1
    vae_hidden_dims: tuple[int, ...] = (1024, 512)
    vae_dropout: float = 0.1


class DataConfig(BaseModel):
    h5ad_path: str
    splits: dict = Field(default_factory=lambda: {"train": 0.8, "val": 0.1, "test": 0.1})
    subset_percent: Optional[float] = None
    use_hvg: bool = False


class TrainingConfig(BaseModel):
    batch_size: int = 32
    num_epochs: int = 10
    num_steps: int = 200
    lr: float = 1e-4
    weight_decay: float = 0.0
    use_sinkhorn: bool = True
    use_pseudobulk_mse: bool = False
    lambda_directionality: float = 0.2
    lambda_var_matching: float = 0.1
    lambda_cov_matching: float = 0.1
    validation_steps: Optional[int] = None
    test_steps: Optional[int] = None
    run_test: bool = True
    output_dir: str = "/scratch/saigum/ot_runs/neural_ode"
    vae_epochs: int = 25
    vae_batch_size: int = 256
    vae_lr: float = 1e-3
    vae_beta: float = 1e-3


class FullConfig(BaseModel):
    model: NeuralODEModelConfig
    data: DataConfig
    training: TrainingConfig
    seed: int = 0


def decode_predictions(prediction: torch.Tensor, decoder) -> torch.Tensor:
    return prediction if decoder is None else decoder(prediction)


def kl_divergence(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    return 0.5 * torch.mean(torch.sum(torch.exp(logvar) + mu.pow(2) - 1.0 - logvar, dim=1))


def train_vae(
    train_matrix: np.ndarray,
    val_matrix: np.ndarray,
    *,
    input_dim: int,
    latent_dim: int,
    hidden_dims: tuple[int, ...],
    dropout: float,
    epochs: int,
    batch_size: int,
    lr: float,
    beta: float,
    device: torch.device,
    output_dir: str,
) -> tuple[GeneExpressionVAE, dict]:
    vae = GeneExpressionVAE(
        input_dim=input_dim,
        latent_dim=latent_dim,
        hidden_dims=hidden_dims,
        dropout=dropout,
    ).to(device)
    optimizer = AdamW(vae.parameters(), lr=lr, weight_decay=0.0)

    train_tensor = torch.from_numpy(np.asarray(train_matrix, dtype=np.float32))
    val_tensor = torch.from_numpy(np.asarray(val_matrix, dtype=np.float32))
    train_loader = DataLoader(TensorDataset(train_tensor), batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(TensorDataset(val_tensor), batch_size=batch_size, shuffle=False, drop_last=False)

    best_state = copy.deepcopy(vae.state_dict())
    best_val_mse = float("inf")
    history = {"train_recon_mse": [], "val_recon_mse": [], "train_kl": [], "val_kl": []}

    for epoch in range(epochs):
        vae.train()
        train_recon_sum = 0.0
        train_kl_sum = 0.0
        train_batches = 0
        for (x_batch,) in train_loader:
            x_batch = x_batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            recon, mu, logvar, _ = vae(x_batch)
            recon_mse = F.mse_loss(recon, x_batch)
            kl = kl_divergence(mu, logvar)
            loss = recon_mse + beta * kl
            loss.backward()
            torch.nn.utils.clip_grad_norm_(vae.parameters(), 1.0)
            optimizer.step()
            train_recon_sum += float(recon_mse.item())
            train_kl_sum += float(kl.item())
            train_batches += 1

        vae.eval()
        val_recon_sum = 0.0
        val_kl_sum = 0.0
        val_batches = 0
        with torch.no_grad():
            for (x_batch,) in val_loader:
                x_batch = x_batch.to(device)
                recon, mu, logvar, _ = vae(x_batch)
                recon_mse = F.mse_loss(recon, x_batch)
                kl = kl_divergence(mu, logvar)
                val_recon_sum += float(recon_mse.item())
                val_kl_sum += float(kl.item())
                val_batches += 1

        train_recon = train_recon_sum / max(1, train_batches)
        train_kl = train_kl_sum / max(1, train_batches)
        val_recon = val_recon_sum / max(1, val_batches)
        val_kl = val_kl_sum / max(1, val_batches)
        history["train_recon_mse"].append(train_recon)
        history["val_recon_mse"].append(val_recon)
        history["train_kl"].append(train_kl)
        history["val_kl"].append(val_kl)
        print(
            f"[VAE epoch {epoch + 1}/{epochs}] "
            f"train_recon={train_recon:.5f} val_recon={val_recon:.5f} "
            f"train_kl={train_kl:.5f} val_kl={val_kl:.5f}"
        )

        if val_recon < best_val_mse:
            best_val_mse = val_recon
            best_state = copy.deepcopy(vae.state_dict())

    vae.load_state_dict(best_state)
    torch.save(best_state, os.path.join(output_dir, "best_vae_model.pth"))
    return vae, {"best_val_recon_mse": best_val_mse, **history}


def deg_mse(pred: torch.Tensor, target: torch.Tensor, de_idxs: torch.Tensor) -> torch.Tensor:
    valid_rows = []
    valid_targets = []
    for row_idx in range(pred.shape[0]):
        curr_idx = valid_de_gene_indices(de_idxs[row_idx].detach().cpu().numpy(), pred.shape[1])
        if len(curr_idx) == 0:
            continue
        idx_tensor = torch.as_tensor(curr_idx, device=pred.device, dtype=torch.long)
        valid_rows.append(pred[row_idx].index_select(0, idx_tensor))
        valid_targets.append(target[row_idx].index_select(0, idx_tensor))

    if not valid_rows:
        return pred.new_tensor(0.0)

    pred_flat = torch.cat(valid_rows, dim=0)
    target_flat = torch.cat(valid_targets, dim=0)
    return F.mse_loss(pred_flat, target_flat)


def gather_de_predictions(pred: torch.Tensor, de_idxs: torch.Tensor):
    gathered = []
    for row_idx in range(pred.shape[0]):
        curr_idx = valid_de_gene_indices(de_idxs[row_idx].detach().cpu().numpy(), pred.shape[1])
        if len(curr_idx) == 0:
            gathered.append(pred.new_empty((0,), device="cpu"))
            continue
        idx_tensor = torch.as_tensor(curr_idx, device=pred.device, dtype=torch.long)
        gathered.append(pred[row_idx].index_select(0, idx_tensor).detach().cpu())
    return gathered


def stabilize_ot_samples(x: torch.Tensor, y: torch.Tensor):
    x = torch.nan_to_num(x.float(), nan=0.0, posinf=1e4, neginf=-1e4)
    y = torch.nan_to_num(y.float(), nan=0.0, posinf=1e4, neginf=-1e4)
    pooled = torch.cat([x.detach(), y.detach()], dim=0)
    center = pooled.mean(dim=0, keepdim=True)
    scale = pooled.std(dim=0, keepdim=True, unbiased=False).clamp_min(1e-4)
    x = ((x - center) / scale).clamp(-20.0, 20.0).contiguous()
    y = ((y - center) / scale).clamp(-20.0, 20.0).contiguous()
    return x, y


def build_deg_weight_vector(
    de_idxs: torch.Tensor,
    output_dim: int,
    device: torch.device,
    deg_weight: float = 2.0,
):
    weight = torch.ones(output_dim, device=device, dtype=torch.float32)
    valid_idx = valid_de_gene_indices(de_idxs.detach().cpu().numpy(), output_dim)
    if len(valid_idx) > 0:
        idx_tensor = torch.as_tensor(valid_idx, device=device, dtype=torch.long)
        weight.index_fill_(0, idx_tensor, float(deg_weight) ** 0.5)
    return weight


def sinkhorn_transport_loss(
    sinkhorn_solver,
    pred_samples: torch.Tensor,
    true_samples: torch.Tensor,
    de_idxs: Optional[torch.Tensor] = None,
):
    pred_samples, true_samples = stabilize_ot_samples(pred_samples, true_samples)
    loss = sinkhorn_solver(true_samples, pred_samples)
    if de_idxs is not None:
        deg_factor = build_deg_weight_vector(
            de_idxs=de_idxs,
            output_dim=pred_samples.shape[1],
            device=pred_samples.device,
        )
        loss = loss + sinkhorn_solver(true_samples * deg_factor, pred_samples * deg_factor)
    return loss


def compute_distribution_metrics(
    pert_predictions: dict,
    eval_adata,
    idx2pert: dict,
    *,
    use_latent: bool,
    latent_key: str = "X_enc",
    seed: int = 0,
):
    wass2distance = Wass2AllPredictions(
        PertPredictions=pert_predictions,
        adata=eval_adata,
        idx2pert=idx2pert,
        use_latent=use_latent,
        latent_key=latent_key,
    )
    exact_emd = ExactEarthMoversDistanceAllPredictions(
        PertPredictions=pert_predictions,
        adata=eval_adata,
        idx2pert=idx2pert,
        use_latent=use_latent,
        latent_key=latent_key,
    )
    sinkhorn_eval = SinkhornAllPredictions(
        PertPredictions=pert_predictions,
        adata=eval_adata,
        idx2pert=idx2pert,
        use_latent=use_latent,
        latent_key=latent_key,
    )
    sliced_wasserstein = SlicedWassersteinAllPredictions(
        PertPredictions=pert_predictions,
        adata=eval_adata,
        idx2pert=idx2pert,
        seed=seed,
        use_latent=use_latent,
        latent_key=latent_key,
    )
    mmd = MMDAllPredictions(
        PertPredictions=pert_predictions,
        adata=eval_adata,
        idx2pert=idx2pert,
        seed=seed,
        use_latent=use_latent,
        latent_key=latent_key,
    )
    return {
        "wass2_mean": float(wass2distance["wass2_mean"]),
        "emd_mean": float(exact_emd["emd_mean"]),
        "sinkhorn_mean": float(sinkhorn_eval["sinkhorn_mean"]),
        "sliced_wasserstein_mean": float(sliced_wasserstein["sliced_wasserstein_mean"]),
        "mmd_mean": float(mmd["mmd_mean"]),
    }


def projected_covariance_matching_loss(
    pred_samples: torch.Tensor,
    true_samples: torch.Tensor,
    generator: torch.Generator,
    n_projections: int = 8,
):
    dim = pred_samples.shape[1]
    projections = torch.randn(dim, n_projections, device=pred_samples.device, generator=generator)
    projections = F.normalize(projections, dim=0)
    pred_proj = pred_samples @ projections
    true_proj = true_samples @ projections
    pred_var = pred_proj.var(dim=0, unbiased=False)
    true_var = true_proj.var(dim=0, unbiased=False)
    pred_cov = torch.cov(pred_proj.T)
    true_cov = torch.cov(true_proj.T)
    loss_var = F.mse_loss(pred_var, true_var)
    loss_cov = F.mse_loss(pred_cov, true_cov)
    return loss_var, loss_cov


def main(config: FullConfig):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)

    os.makedirs(config.training.output_dir, exist_ok=True)

    wandb_run = init_wandb_safely(
        project="neural-ode-genomics",
        config=config.model.model_dump() | config.training.model_dump() | config.data.model_dump() | {"seed": config.seed},
    )

    adata = sc.read_h5ad(config.data.h5ad_path)
    adata = perform_qc_log_data(adata)
    if config.data.use_hvg:
        adata = adata[:, adata.var["highly_variable"]]

    conds = list(adata.obs["condition"].unique())
    train_conds, test_conds = train_test_split(conds, test_size=config.data.splits.get("test", 0.1), random_state=config.seed)
    train_conds, val_conds = train_test_split(train_conds, test_size=config.data.splits.get("val", 0.1), random_state=config.seed)

    train_conds = list(set(train_conds) | {"ctrl"})
    test_conds = list(set(test_conds) | {"ctrl"})
    val_conds = list(set(val_conds) | {"ctrl"})

    with open(os.path.join(config.training.output_dir, "split.json"), "w") as f:
        json.dump({"train_conds": train_conds, "test_conds": test_conds, "val_conds": val_conds}, f, indent=2)

    train_adata = adata[adata.obs["condition"].isin(train_conds)]
    test_adata = adata[adata.obs["condition"].isin(test_conds)]
    val_adata = adata[adata.obs["condition"].isin(val_conds)]

    train_dataset = PerturbationDataset(train_adata, subset_percent=config.data.subset_percent, use_latents=config.model.use_latent)
    val_dataset = PerturbationDataset(val_adata, subset_percent=config.data.subset_percent, use_latents=config.model.use_latent)
    test_dataset = PerturbationDataset(test_adata, subset_percent=config.data.subset_percent, use_latents=config.model.use_latent)

    if val_dataset.n_perturbed == 0 and config.data.subset_percent is not None:
        val_dataset = PerturbationDataset(val_adata, subset_percent=None, use_latents=config.model.use_latent)
    if test_dataset.n_perturbed == 0 and config.data.subset_percent is not None:
        test_dataset = PerturbationDataset(test_adata, subset_percent=None, use_latents=config.model.use_latent)

    expression_dim = train_dataset._expr_cache.shape[1]
    vae = None
    decoder = None
    vae_stats = None
    if config.model.use_latent:
        vae, vae_stats = train_vae(
            train_matrix=train_dataset._expr_cache,
            val_matrix=val_dataset._expr_cache,
            input_dim=expression_dim,
            latent_dim=config.model.latent_dim,
            hidden_dims=config.model.vae_hidden_dims,
            dropout=config.model.vae_dropout,
            epochs=config.training.vae_epochs,
            batch_size=config.training.vae_batch_size,
            lr=config.training.vae_lr,
            beta=config.training.vae_beta,
            device=device,
            output_dir=config.training.output_dir,
        )
        vae.eval()
        for parameter in vae.parameters():
            parameter.requires_grad_(False)
        decoder = vae.decode
        print(f"Best VAE validation reconstruction MSE: {vae_stats['best_val_recon_mse']:.6f}")
        wandb_run.log({"vae/best_val_recon_mse": float(vae_stats["best_val_recon_mse"])})

    input_dim = config.model.latent_dim if config.model.use_latent else expression_dim
    idx2gene = {idx: gene for gene, idx in train_dataset.gene2num.items()}
    projection_generator = torch.Generator(device=device)
    projection_generator.manual_seed(config.seed)
    if config.model.use_latent:
        with torch.no_grad():
            ctrl_tensor = torch.from_numpy(train_dataset._expr_cache[train_dataset.ctrl_idx]).float().to(device)
            ctrl_mu, _ = vae.encode_stats(ctrl_tensor)
            global_control_source = ctrl_mu.mean(dim=0).detach().cpu().numpy().reshape(-1)
    else:
        global_control_source = np.asarray(adata[adata.obs["condition"] == "ctrl"].X.mean(axis=0)).reshape(-1)
    global_control_mean = torch.tensor(global_control_source, dtype=torch.float32, device=device)

    def pseudo_bulk_direction_loss(pred_batch: torch.Tensor, true_batch: torch.Tensor):
        mu_pred = pred_batch.mean(dim=0).reshape(-1)
        mu_true = true_batch.mean(dim=0).reshape(-1)
        delta_pred = mu_pred - global_control_mean
        delta_true = mu_true - global_control_mean
        cos_sim = F.cosine_similarity(delta_pred.unsqueeze(0), delta_true.unsqueeze(0), dim=1, eps=1e-8)
        return (1.0 - cos_sim).mean()

    model = NeuralODETransport(
        input_dim=input_dim,
        hidden_dim=config.model.hidden_dim,
        max_num_perts=max(1, len(train_dataset.gene2num)),
        pert_embedding_dim=config.model.pert_embedding_dim,
        ode_steps=config.model.ode_steps,
        time_span=config.model.time_span,
        dropout=config.model.dropout,
    ).to(device)

    optimizer = AdamW(model.parameters(), lr=config.training.lr, weight_decay=config.training.weight_decay)
    sinkhorn_loss = SamplesLoss(
        "sinkhorn",
        p=2,
        blur=0.05,
        scaling=0.5,
        debias=True,
        backend="tensorized",
    )
    expression_metrics_enabled = True

    best_val_mse = float("inf")
    best_val_w2 = float("inf")
    best_state = None

    for epoch in range(config.training.num_epochs):
        model.train()
        pbar = tqdm(range(config.training.num_steps), desc=f"ODE Epoch {epoch + 1}")
        for _ in pbar:
            batch = train_dataset.sample_same_type(config.training.batch_size)
            if config.model.use_latent:
                xs_raw = batch.x.to(device)
                ys_raw = batch.y.to(device)
                with torch.no_grad():
                    xs_mu, xs_logvar = vae.encode_stats(xs_raw)
                    ys_mu, ys_logvar = vae.encode_stats(ys_raw)
                    xs = vae.reparameterize(xs_mu, xs_logvar)
                    ys = vae.reparameterize(ys_mu, ys_logvar)
            else:
                xs = batch.x.to(device)
                ys = batch.y.to(device)
            pertnums = batch.pertnum.to(device)
            de_idxs = batch.de_idx.to(device)

            optimizer.zero_grad(set_to_none=True)
            pred = model(xs, pertnums)

            if config.training.use_sinkhorn:
                loss_transport = sinkhorn_transport_loss(
                    sinkhorn_loss,
                    pred_samples=pred,
                    true_samples=ys,
                    de_idxs=de_idxs[0] if de_idxs.ndim > 1 else de_idxs,
                )
            elif config.training.use_pseudobulk_mse:
                loss_transport = pseudobulk_mse(predicted_perturbed=pred, true_perturbed=ys)
            else:
                deg_factor = build_deg_weight_vector(
                    de_idxs=de_idxs[0] if de_idxs.ndim > 1 else de_idxs,
                    output_dim=pred.shape[1],
                    device=device,
                )
                loss_transport = F.mse_loss(pred * deg_factor, ys * deg_factor)

            loss_directionality = pseudo_bulk_direction_loss(pred, ys)
            loss_var, loss_cov = projected_covariance_matching_loss(pred, ys, projection_generator)
            total_loss = (
                loss_transport
                + config.training.lambda_directionality * loss_directionality
                + config.training.lambda_var_matching * loss_var
                + config.training.lambda_cov_matching * loss_cov
            )
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            pbar.set_postfix({"loss": float(total_loss.item())})

        model.eval()
        pert_predictions = defaultdict(list)
        val_mse_list = []
        val_demse_list = []
        current_validation_steps = config.training.validation_steps or config.training.num_steps

        for _ in range(current_validation_steps):
            batch = val_dataset.sample_same_type(config.training.batch_size)
            if config.model.use_latent:
                xs_raw = batch.x.to(device)
                ys_metric = batch.y.to(device)
                with torch.no_grad():
                    xs_mu, _ = vae.encode_stats(xs_raw)
                    xs = xs_mu
            else:
                xs = batch.x.to(device)
                ys_metric = batch.y.to(device)
            pertnums = batch.pertnum.to(device)
            de_idxs = batch.de_idx.to(device)
            with torch.no_grad():
                pred_latent = model(xs, pertnums)
                pred = decode_predictions(pred_latent, decoder)
            val_mse_list.append(float(F.mse_loss(pred, ys_metric).item()))
            val_demse_list.append(float(deg_mse(pred, ys_metric, de_idxs).item()))
            for pertnum_i, pred_sample in zip(pertnums.cpu().numpy(), pred.detach().cpu().numpy()):
                pert_predictions[pertnum_i].append(torch.from_numpy(pred_sample))

        distribution_metrics = compute_distribution_metrics(
            pert_predictions=pert_predictions,
            eval_adata=val_dataset.adata,
            idx2pert=idx2gene,
            use_latent=config.model.use_latent and decoder is None,
            seed=config.seed,
        )

        if expression_metrics_enabled:
            pdict = CollectPValues(pert_predictions, val_dataset)
            average_pvalue = float(np.mean([np.mean(v) for v in pdict.values()])) if pdict else float("nan")
            pseudobulk_mse_metrics = MeanAggregatedPseduoBulkMSE(
                PertPredictions=pert_predictions,
                adata=val_dataset.adata,
                Pert2De=val_dataset.pert2de,
                idx2pert=idx2gene,
            )
            signflip_metrics = PseudoBulkSignFlipPercentage(
                PertPredictions=pert_predictions,
                adata=val_dataset.adata,
                Pert2De=val_dataset.pert2de,
                idx2pert=idx2gene,
            )
            pearson_metrics = PseudoBulkPearson(
                PertPredictions=pert_predictions,
                adata=val_dataset.adata,
                idx2pert=idx2gene,
            )
            delta_pearson_metrics = PseudoBulkDeltaPearson(
                PertPredictions=pert_predictions,
                adata=val_dataset.adata,
                idx2pert=idx2gene,
            )
            curr_mse = float(pseudobulk_mse_metrics["pertwide_mse"])
            curr_demse = float(pseudobulk_mse_metrics["pertwide_demse"])
            val_pcc = float(pearson_metrics["pcc_mean_gears"])
            val_delta_pcc = float(delta_pearson_metrics["pcc_delta_mean"])
            val_signflip = float(signflip_metrics["pertwide_flip_all"])
            val_signflip_de = float(signflip_metrics["pertwide_flip_de"])
        else:
            average_pvalue = float("nan")
            curr_mse = float(np.mean(val_mse_list)) if val_mse_list else float("inf")
            curr_demse = float(np.mean(val_demse_list)) if val_demse_list else float("inf")
            val_pcc = float("nan")
            val_delta_pcc = float("nan")
            val_signflip = float("nan")
            val_signflip_de = float("nan")

        mean_wass2 = distribution_metrics["wass2_mean"]
        if mean_wass2 < best_val_w2 or (best_state is None and curr_mse < best_val_mse):
            best_val_w2 = mean_wass2
            best_val_mse = curr_mse
            best_state = copy.deepcopy(model.state_dict())

        wandb_run.log(
            {
                "epoch": epoch,
                "val/mse": curr_mse,
                "val/de_mse": curr_demse,
                "val/avg_pvalue": average_pvalue,
                "val/wass2_dist": mean_wass2,
                "val/emd_dist": distribution_metrics["emd_mean"],
                "val/sinkhorn_dist": distribution_metrics["sinkhorn_mean"],
                "val/sliced_wasserstein_dist": distribution_metrics["sliced_wasserstein_mean"],
                "val/mmd": distribution_metrics["mmd_mean"],
                "val/pseudo_bulked_pcc": val_pcc,
                "val/pseudo_bulked_delta_pcc": val_delta_pcc,
                "val/signflip_percentage": val_signflip,
                "val/signflip_percentage_de": val_signflip_de,
            }
        )
        torch.save(model.state_dict(), os.path.join(config.training.output_dir, f"neural_ode_epoch_{epoch}.pth"))

    if best_state is not None:
        model.load_state_dict(best_state)
        torch.save(best_state, os.path.join(config.training.output_dir, "best_neural_ode_model.pth"))

    if config.training.run_test:
        model.eval()
        pert_predictions = defaultdict(list)
        test_mse_list = []
        test_demse_list = []
        current_test_steps = config.training.test_steps or 240
        for _ in range(current_test_steps):
            batch = test_dataset.sample_same_type(config.training.batch_size)
            if config.model.use_latent:
                xs_raw = batch.x.to(device)
                ys_metric = batch.y.to(device)
                with torch.no_grad():
                    xs_mu, _ = vae.encode_stats(xs_raw)
                    xs = xs_mu
            else:
                xs = batch.x.to(device)
                ys_metric = batch.y.to(device)
            pertnums = batch.pertnum.to(device)
            de_idxs = batch.de_idx.to(device)
            with torch.no_grad():
                pred_latent = model(xs, pertnums)
                pred = decode_predictions(pred_latent, decoder)
            test_mse_list.append(float(F.mse_loss(pred, ys_metric).item()))
            test_demse_list.append(float(deg_mse(pred, ys_metric, de_idxs).item()))
            for pertnum_i, pred_sample in zip(pertnums.cpu().numpy(), pred.detach().cpu().numpy()):
                pert_predictions[pertnum_i].append(torch.from_numpy(pred_sample))

        distribution_metrics = compute_distribution_metrics(
            pert_predictions=pert_predictions,
            eval_adata=test_dataset.adata,
            idx2pert=idx2gene,
            use_latent=config.model.use_latent and decoder is None,
            seed=config.seed,
        )

        if expression_metrics_enabled:
            pdict = CollectPValues(pert_predictions, test_dataset)
            average_pvalue = float(np.mean([np.mean(v) for v in pdict.values()])) if pdict else float("nan")
            pseudobulk_mse_metrics = MeanAggregatedPseduoBulkMSE(
                PertPredictions=pert_predictions,
                adata=test_dataset.adata,
                Pert2De=test_dataset.pert2de,
                idx2pert=idx2gene,
            )
            signflip_metrics = PseudoBulkSignFlipPercentage(
                PertPredictions=pert_predictions,
                adata=test_dataset.adata,
                Pert2De=test_dataset.pert2de,
                idx2pert=idx2gene,
            )
            pearson_metrics = PseudoBulkPearson(
                PertPredictions=pert_predictions,
                adata=test_dataset.adata,
                idx2pert=idx2gene,
            )
            delta_pearson_metrics = PseudoBulkDeltaPearson(
                PertPredictions=pert_predictions,
                adata=test_dataset.adata,
                idx2pert=idx2gene,
            )
            curr_mse = float(pseudobulk_mse_metrics["pertwide_mse"])
            curr_demse = float(pseudobulk_mse_metrics["pertwide_demse"])
            test_pcc = float(pearson_metrics["pcc_mean_gears"])
            test_delta_pcc = float(delta_pearson_metrics["pcc_delta_mean"])
            test_signflip = float(signflip_metrics["pertwide_flip_all"])
            test_signflip_de = float(signflip_metrics["pertwide_flip_de"])
        else:
            average_pvalue = float("nan")
            curr_mse = float(np.mean(test_mse_list)) if test_mse_list else float("inf")
            curr_demse = float(np.mean(test_demse_list)) if test_demse_list else float("inf")
            test_pcc = float("nan")
            test_delta_pcc = float("nan")
            test_signflip = float("nan")
            test_signflip_de = float("nan")

        wandb_run.log(
            {
                "test/mse": curr_mse,
                "test/de_mse": curr_demse,
                "test/avg_pvalue": average_pvalue,
                "test/wass2_dist": distribution_metrics["wass2_mean"],
                "test/emd_dist": distribution_metrics["emd_mean"],
                "test/sinkhorn_dist": distribution_metrics["sinkhorn_mean"],
                "test/sliced_wasserstein_dist": distribution_metrics["sliced_wasserstein_mean"],
                "test/mmd": distribution_metrics["mmd_mean"],
                "test/pseudo_bulked_pcc": test_pcc,
                "test/pseudo_bulked_delta_pcc": test_delta_pcc,
                "test/signflip_percentage": test_signflip,
                "test/signflip_percentage_de": test_signflip_de,
            }
        )

    wandb_run.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_path", type=str, required=True)
    args = parser.parse_args()

    with open(args.config_path, "r") as f:
        config_dict = yaml.safe_load(f)

    main(FullConfig(**config_dict))
