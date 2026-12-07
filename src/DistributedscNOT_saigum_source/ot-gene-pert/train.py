import torch
import itertools
from tqdm import tqdm
import random
from utils import mse
from torch import optim
import copy
from utils import SinkhornLoss
import numpy as np
import math

def train_flexible_embs(
    model,
    train_loader,
    val_loader,
    gene_embs,
    max_epochs=200,
    lr=1e-3,
    pretrain_epochs=100,
    pretrain_lr=1e-3,
    early_stop_patience=5,
    weight_decay=0,
    de_genes_coeff=1,
    mean_mse_coeff=0,
    recon_coeff=0.01,
    device='cuda',
    use_sinkhorn_loss=True,
    only_sinkhorn_val=False,
    separate_deg_loss=True
):

    model = model.to(device)
    gene_embs = [i.to(device) for i in gene_embs]

    # ----------------- PRE-TRAINING X -----------------

    optimizer_pretrain = torch.optim.Adam(params=itertools.chain(model.encoder.parameters(), model.decoder.parameters()), \
                                          lr=pretrain_lr)
    pretrain_pbar = tqdm(range(pretrain_epochs), desc="[ Pre-Training X ]")
    for epoch in pretrain_pbar:
        model.train()
        indices = list(range(len(train_loader)))
        random.shuffle(indices)
        loss_epoch = 0
        for i in indices:
            x, _, y, _, _ = train_loader[i]
            x = x.to(device)
            y = y.to(device)
            x_y = torch.cat([x, y], dim=0)
            optimizer_pretrain.zero_grad()
            x_y_recon = model(x_y, None, None)
            loss = mse(x_y, x_y_recon)
            loss.backward()
            optimizer_pretrain.step()
            loss_epoch += loss.item()
        pretrain_pbar.set_postfix({"Loss": "VAE_Loss={:.3f}".format(loss_epoch / len(train_loader))})


    # ----------------- TRAINING -----------------

    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.2)

    best_val_loss = float('inf')
    best_model_state = copy.deepcopy(model.state_dict())
    no_improve_epochs = 0

    history = {"train_loss": [], "val_loss": []}

    pbar = tqdm(range(max_epochs), desc="[ Training ]")

    for epoch in pbar:
        model.train()
        total_train_loss = 0.0
        num_train_batches = 0

        indices = list(range(len(train_loader)))
        random.shuffle(indices)

        for i in indices:
            x, gene_pert_idx, y, degs, _ = train_loader[i]
            # Move to device
            x = x.to(device)
            y = y.to(device)
            degs = degs.bool() if degs is not None else None

            optimizer.zero_grad()

            # Forward pass
            pred = model(x, gene_embs, gene_pert_idx)

            x_y = torch.cat([x, y], dim=0)
            x_y_recon = model(x_y, None, None)

            mean_y = y.mean(0, keepdim=True)
            mean_pred = pred.mean(0, keepdim=True)
            if use_sinkhorn_loss:
                if separate_deg_loss:
                    loss = SinkhornLoss(y, pred) \
                        + (de_genes_coeff*SinkhornLoss(y[:,degs], pred[:,degs]) if degs is not None else 0) \
                        + recon_coeff * mse(x_y, x_y_recon) \
                        + mean_mse_coeff * mse(mean_y, mean_pred)
                else:
                    factor = torch.ones((y.shape[-1]), device=device)
                    factor[degs] = factor[degs] * math.sqrt(de_genes_coeff)
                    loss = SinkhornLoss(y*factor, pred*factor) \
                        + recon_coeff * mse(x_y, x_y_recon) \
                        + mean_mse_coeff * mse(mean_y, mean_pred)
            else:
                factor = torch.ones((y.shape[-1]), device=device)
                factor[degs] = factor[degs] * math.sqrt(de_genes_coeff)
                loss = mse(y*factor, pred*factor) + recon_coeff * mse(x_y, x_y_recon)

            loss.backward()
            optimizer.step()

            total_train_loss += loss.item()
            num_train_batches += 1

        avg_train_loss = total_train_loss / num_train_batches

        # ----------------- VALIDATION -----------------
        model.eval()
        total_val_loss = 0.0
        num_val_batches = 0

        with torch.no_grad():
            for x, gene_pert_idx, y, degs, _ in val_loader:
                x = x.to(device)
                y = y.to(device)
                degs = degs.bool() if degs is not None else None

                pred = model(x, gene_embs, gene_pert_idx)

                if use_sinkhorn_loss:
                    if only_sinkhorn_val:
                        if separate_deg_loss:
                            loss_val = SinkhornLoss(y, pred) + (de_genes_coeff*SinkhornLoss(y[:,degs], pred[:,degs]) if degs is not None else 0)
                        else:
                            factor = torch.ones((y.shape[-1]), device=device)
                            factor[degs] = factor[degs] * math.sqrt(de_genes_coeff)
                            loss_val = SinkhornLoss(y*factor, pred*factor)

                    else:
                        x_y = torch.cat([x, y], dim=0)
                        x_y_recon = model(x_y, None, None)

                        mean_y = y.mean(0, keepdim=True)
                        mean_pred = pred.mean(0, keepdim=True)

                        if separate_deg_loss:
                            loss_val = SinkhornLoss(y, pred) \
                            + (de_genes_coeff*SinkhornLoss(y[:,degs], pred[:,degs]) if degs is not None else 0) \
                            + recon_coeff * mse(x_y, x_y_recon) \
                            + mean_mse_coeff * mse(mean_y, mean_pred)
                        else:
                            factor = torch.ones((y.shape[-1]), device=device)
                            factor[degs] = factor[degs] * math.sqrt(de_genes_coeff)
                            loss_val = SinkhornLoss(y*factor, pred*factor) \
                            + recon_coeff * mse(x_y, x_y_recon) \
                            + mean_mse_coeff * mse(mean_y, mean_pred)
                else:
                    x_y = torch.cat([x, y], dim=0)
                    x_y_recon = model(x_y, None, None)

                    mean_y = y.mean(0, keepdim=True)
                    mean_pred = pred.mean(0, keepdim=True)

                    factor = torch.ones((y.shape[-1]), device=device)
                    factor[degs] = factor[degs] * math.sqrt(de_genes_coeff)
                    loss_val = mse(y*factor, pred*factor) + recon_coeff * mse(x_y, x_y_recon)

                total_val_loss += loss_val.item()
                num_val_batches += 1

        avg_val_loss = total_val_loss / num_val_batches
        scheduler.step()

        # Record history
        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(avg_val_loss)

        # Print progress
        pbar.set_postfix({"Train Loss": "{:.3f}, Val Loss: {:.3f}".format(avg_train_loss, avg_val_loss)})


        # ----------------- EARLY STOPPING -----------------
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_model_state = copy.deepcopy(model.state_dict())
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1

        if no_improve_epochs >= early_stop_patience:
            print(f"\nEarly stopping at epoch {epoch+1}")
            break

    # Restore best model state
    model.load_state_dict(best_model_state)
    return model, history


def eval_flexible_embs(model, test_loader, gene_embs, device):
    model.eval()
    model.to(device)
    gene_embs = [i.to(device) for i in gene_embs]

    truths = []
    preds = []
    conds = []
    gene_pert_idx_len = []

    with torch.no_grad():
        for x, gene_pert_idx_, y, _, cond in test_loader:
            x = x.to(device)
            y = y.to(device)
            pred = model(x, gene_embs, gene_pert_idx_)
            preds.append(pred.cpu().numpy())
            truths.append(y.cpu().numpy())
            conds.append(cond)
            gene_pert_idx_len.append(len(gene_pert_idx_))
    return truths, preds, conds, gene_pert_idx_len

def predict_flexible_embs(model, test_perts, gene_embs, n_cells_per_pert, ctrl, gene_to_idx, device, only_return_mean=False):
    res = []
    model.to(device)
    gene_embs = [i.to(device) for i in gene_embs]
    model.eval()
    with torch.no_grad():
        for i, p in enumerate(test_perts):
            n_cells = n_cells_per_pert[i]
            ctrl_idx = np.random.choice(range(len(ctrl)), n_cells, replace=len(ctrl) < n_cells)
            x = ctrl[ctrl_idx].to(device)
            gene_pert_idx = [gene_to_idx[g] for g in p.split("+") if g != "ctrl"]
            pred = model(x, gene_embs, gene_pert_idx).cpu().numpy()
            res.append(pred.mean(0) if only_return_mean else pred)
    return res

