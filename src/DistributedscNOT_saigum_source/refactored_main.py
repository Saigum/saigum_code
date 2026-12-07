"""Weak OT training script (refactored)

- Moves all top-level logic into `main()`.
- Exposes ALL-CAPS hyperparameters as function arguments.
- Keeps your original training/validation/test flow, but fixes a few
  small bugs (noted inline) such as undefined `curr_batch_size` in the
  potential update and inconsistent USE_GRAPH call-sites.

Usage:
    python train.py

Or import and call:
    from train import main
    main(H5AD_PATH=..., USE_GRAPH=True, USE_LATENT=True, ...)
"""

####### imports ###########################
import gc
import json
from collections import defaultdict
from typing import Optional

import numpy as np
import pandas as pd
import scanpy as sc
import torch
from ignite.engine import Engine
from ignite.metrics import MaximumMeanDiscrepancy
from torch import nn
from torch.nn import functional as F
from torch.optim import Adam
from tqdm import tqdm

from geomloss import SamplesLoss
from sklearn.model_selection import train_test_split

from torch_geometric.data import Data, Batch

from datasets import (
    PerturbationDataset,
    PerturbationDatasetExperiment
)

from models import (
    TransportMapAttn,
    TransportMapGRN,
    PotentialNetwork,
    GeneExpressionAE,
)
from utils import (
    perform_qc_log_data,
    print_model_params,
    CollectPValues,
    freeze,
    unfreeze,
    PseudoBulkDeltaPearson,
    PseudoBulkMSELoss,
    PseudoBulkPearson,
    PseudoBulkSignFlipPercentage,
    MeanAggregatedPseduoBulkMSE,
    load_nw_from_tsv,
    return_edge_index_from_nx,
)



############################
# Defaults (ALL-CAPS style)
############################
BATCH_SIZE = 4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
HIDDEN_DIM = 256
NHEAD = 4
T_ITER = 5
Z_SIZE = 4
GAMMA = 0.1
NUM_STEPS = 200
NUM_EPOCHS = 6
USE_EMBEDDINGS: bool = False
EMBEDDING_DIM = 768
USE_LATENT: bool = False
LATENT_DIM = 50
USE_GRAPH: bool = False
USE_SINKHORN: bool = False

H5AD_PATH = "/kaggle/input/adamsonautoencoderrepresentations/perturb_processed_latents.h5ad"
AE_WEIGHTS_PATH = "/kaggle/input/adamsonautoencoderrepresentations/autoencoder.pt"
GRN_TSV_PATH = "/kaggle/input/adamsongrns/arbreto_networks/adamson_ctrl_network.tsv"
EMBEDDINGS_JSON_PATH = "/kaggle/input/adamsonbertembedding/gene2embed_dnabert.json"

TRAIN_SPLIT = 0.8
TEST_SPLIT = 0.2
VAL_SPLIT = 0.1

LAMBDA_DIRECTIONALITY = 0.2
LR_TRANSPORT = 1e-4
LR_POTENTIAL = 1e-4


def _eval_step(engine: Engine, batch):
    return batch


def pseudo_bulk_direction_loss(pred_batch: torch.Tensor, true_batch: torch.Tensor, ctrl_batch: torch.Tensor) -> torch.Tensor:
    """Directionality loss on pseudo-bulk deltas.

    pred_batch: (B, G)
    true_batch: (B, G)
    ctrl_batch: (B, G)
    """
    mu_pred = pred_batch.mean(dim=0)
    mu_true = true_batch.mean(dim=0)
    mu_ctrl = ctrl_batch.mean(dim=0)

    delta_pred = mu_pred - mu_ctrl
    delta_true = mu_true - mu_ctrl

    cos_sim = F.cosine_similarity(delta_pred.unsqueeze(0), delta_true.unsqueeze(0), dim=1)
    return 1 - cos_sim.squeeze()


def main(
    # === hyperparams ===
    BATCH_SIZE: int = BATCH_SIZE,
    DEVICE: torch.device = DEVICE,
    HIDDEN_DIM: int = HIDDEN_DIM,
    NHEAD: int = NHEAD,
    T_ITER: int = T_ITER,
    Z_SIZE: int = Z_SIZE,
    GAMMA: float = GAMMA,
    NUM_STEPS: int = NUM_STEPS,
    NUM_EPOCHS: int = NUM_EPOCHS,
    USE_EMBEDDINGS: bool = USE_EMBEDDINGS,
    EMBEDDING_DIM: int = EMBEDDING_DIM,
    USE_LATENT: bool = USE_LATENT,
    LATENT_DIM: int = LATENT_DIM,
    USE_GRAPH: bool = USE_GRAPH,
    USE_SINKHORN: bool = USE_SINKHORN,
    # === data paths ===
    H5AD_PATH: str = H5AD_PATH,
    AE_WEIGHTS_PATH: str = AE_WEIGHTS_PATH,
    GRN_TSV_PATH: str = GRN_TSV_PATH,
    EMBEDDINGS_JSON_PATH: str = EMBEDDINGS_JSON_PATH,
    # === splits ===
    TRAIN_SPLIT: float = TRAIN_SPLIT,
    TEST_SPLIT: float = TEST_SPLIT,
    VAL_SPLIT: float = VAL_SPLIT,
    # === optim ===
    LR_TRANSPORT: float = LR_TRANSPORT,
    LR_POTENTIAL: float = LR_POTENTIAL,
    LAMBDA_DIRECTIONALITY: float = LAMBDA_DIRECTIONALITY,
    # === misc ===
    SEED: int = 0,
):
    """Train + validate + test your Weak OT transport model."""

    # --------------------
    # Repro
    # --------------------
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    # --------------------
    # Load data
    # --------------------
    adata = sc.read_h5ad(H5AD_PATH)
    adata = perform_qc_log_data(adata)

    conds = list(adata.obs["condition"].unique())

    # NOTE: TEST_SPLIT and VAL_SPLIT are fractions like your original code.
    train_conds, test_conds = train_test_split(conds, test_size=TEST_SPLIT, random_state=SEED)
    train_conds, val_conds = train_test_split(train_conds, test_size=VAL_SPLIT, random_state=SEED)

    # Always include ctrl in every split (your original logic)
    train_conds = set(train_conds); train_conds.add("ctrl"); train_conds = list(train_conds)
    test_conds = set(test_conds); test_conds.add("ctrl"); test_conds = list(test_conds)
    val_conds = set(val_conds); val_conds.add("ctrl"); val_conds = list(val_conds)

    train_adata = adata[adata.obs["condition"].isin(train_conds)]
    test_adata = adata[adata.obs["condition"].isin(test_conds)]
    val_adata = adata[adata.obs["condition"].isin(val_conds)]

    # --------------------
    # Datasets
    # --------------------
    # NOTE: you referenced PerturbationDatasetExperiment but didn't import it.
    # If you really want it, add the import and swap here.
    if USE_EMBEDDINGS:
        train_dataset = PerturbationDatasetExperiment(adata_object=train_adata, subset_percent=None, use_latents=USE_LATENT)
        test_dataset = PerturbationDatasetExperiment(adata_object=test_adata, subset_percent=None, use_latents=USE_LATENT)
        val_dataset = PerturbationDatasetExperiment(adata_object=val_adata, subset_percent=None, use_latents=USE_LATENT)
    else:
        train_dataset = PerturbationDataset(adata_object=train_adata, subset_percent=None, use_latents=USE_LATENT)
        test_dataset = PerturbationDataset(adata_object=test_adata, subset_percent=None, use_latents=USE_LATENT)
        val_dataset = PerturbationDataset(adata_object=val_adata, subset_percent=None, use_latents=USE_LATENT)

    # --------------------
    # Embeddings mapping
    # --------------------
    if USE_EMBEDDINGS:
        with open(EMBEDDINGS_JSON_PATH, "r") as f:
            eid2embedding = json.load(f)

        eid2name = adata.var  # expects index = ensembl id and first column = gene_name
        gene2embedding = {}
        for eid, embedding in eid2embedding.items():
            if eid in eid2name.index:
                gene_name = eid2name.loc[eid].values[0]
                gene2embedding[gene_name] = np.array(embedding)

        # dataset must implement update_gene2embedding
        train_dataset.update_gene2embedding(gene2embedding)
        val_dataset.update_gene2embedding(gene2embedding)
        test_dataset.update_gene2embedding(gene2embedding)

    # --------------------
    # Basic dims
    # --------------------
    NGENES = train_dataset.adata.shape[1]
    ZDIM = max(16, NGENES // 64)

    if USE_EMBEDDINGS:
        INPUT_DIM = (LATENT_DIM if USE_LATENT else NGENES) + EMBEDDING_DIM + ZDIM
    else:
        INPUT_DIM = (LATENT_DIM if USE_LATENT else NGENES) + ZDIM

    # --------------------
    # Optional GRN graph
    # --------------------
    edge_index = None
    if USE_GRAPH:
        G = load_nw_from_tsv(GRN_TSV_PATH)
        edge_index = return_edge_index_from_nx(G, train_dataset.gene2num).to(DEVICE)

    # --------------------
    # Models
    # --------------------
    if USE_GRAPH:
        T = TransportMapGRN(
            input_dim=INPUT_DIM,
            hidden_dim=HIDDEN_DIM,
            nhead=NHEAD,
            output_dim=(LATENT_DIM if USE_LATENT else NGENES),
            return_attn=False,
            max_num_perts=NGENES,
        ).to(DEVICE)
    else:
        T = TransportMapAttn(
            input_dim=INPUT_DIM,
            hidden_dim=HIDDEN_DIM,
            nhead=NHEAD,
            output_dim=(LATENT_DIM if USE_LATENT else NGENES),
            return_attn=False,
            max_num_perts=NGENES,
        ).to(DEVICE)

    f = PotentialNetwork(
        input_dim=(LATENT_DIM if USE_LATENT else NGENES),
        hidden_dim=HIDDEN_DIM,
        nhead=NHEAD,
        return_attn=False,
    ).to(DEVICE)

    print_model_params(T)
    print_model_params(f)

    transport_optimizer = Adam(T.parameters(), lr=LR_TRANSPORT)
    potential_optimizer = Adam(f.parameters(), lr=LR_POTENTIAL)

    # --------------------
    # Metrics / evaluator
    # --------------------
    default_evaluator = Engine(_eval_step)
    metric_mmd = MaximumMeanDiscrepancy()
    metric_mmd.attach(default_evaluator, "mmd")

    epochValMSEs = []
    epochValDeMSEs = []
    all_epoch_pvalues = []

    best_val_mse = float("inf")
    best_model = None

    # --------------------
    # Optional AE decoder (latent->expression)
    # --------------------
    decoder = None
    if USE_LATENT:
        gene_expression_ae = GeneExpressionAE(input_dim=NGENES, latent_dim=LATENT_DIM).to(DEVICE)
        gene_expression_ae.load_state_dict(torch.load(AE_WEIGHTS_PATH, map_location=DEVICE))
        decoder = gene_expression_ae.decoder
        for _, p in decoder.named_parameters():
            p.requires_grad = False

    # --------------------
    # Training helpers
    # --------------------
    sinkhorn_loss = SamplesLoss(loss="sinkhorn", p=2, blur=0.05)
    idx2gene = {idx: gene for gene, idx in train_dataset.gene2num.items()}

    print("Starting Training...")
    if USE_LATENT:
        print(
            "NOTE: IF USE_LATENTS IS TRUE, THEN TRAINING LOSS IS IN LATENT SPACE "
            "WHILE VALIDATION METRICS ARE IN EXPRESSION SPACE (after decoding)."
        )

    # --------------------
    # TRAIN LOOP
    # --------------------
    for epoch in range(NUM_EPOCHS):
        T.train(); f.train()

        with tqdm(total=NUM_STEPS, desc=f"Epoch {epoch+1}") as pbar:
            for _ in range(NUM_STEPS):
                # === 1) Train Transport (T) ===
                freeze(f); unfreeze(T)

                for _ in range(T_ITER):
                    torch.cuda.empty_cache()
                    gc.collect()

                    batch = train_dataset.sample(BATCH_SIZE)

                    if USE_LATENT:
                        Xs = batch.x_enc.to(DEVICE)
                        Ys = batch.y_enc.to(DEVICE)
                    else:
                        Xs = batch.x.to(DEVICE)
                        Ys = batch.y.to(DEVICE)

                    pertnums = batch.pertnum.to(DEVICE)
                    curr_batch_size = Xs.shape[0]

                    transport_optimizer.zero_grad()

                    # Expand for Z samples
                    X_expanded = Xs.unsqueeze(1).repeat(1, Z_SIZE, 1)                    # (B, Z, D)
                    pertnums_expanded = pertnums.repeat(Z_SIZE)                           # (B*Z,)
                    Z = torch.randn(curr_batch_size, Z_SIZE, ZDIM, device=DEVICE)        # (B, Z, ZDIM)

                    XZ = torch.cat([X_expanded, Z], dim=2)                                # (B, Z, D+ZDIM)
                    XZ_flat = XZ.view(-1, INPUT_DIM)                                      # (B*Z, INPUT_DIM)

                    # Forward T
                    if USE_GRAPH:
                        T_out_flat = T(XZ_flat, pertnums_expanded, edge_index)
                    else:
                        T_out_flat = T(XZ_flat, pertnums_expanded)

                    # Reshape
                    out_dim = LATENT_DIM if USE_LATENT else NGENES
                    T_out = T_out_flat.view(curr_batch_size, Z_SIZE, out_dim)             # (B, Z, out_dim)

                    # Compare predicted barycenter to Ys
                    t_dist = T_out.mean(1)  # (B, out_dim)
                    y_dist = Ys

                    if USE_SINKHORN:
                        loss_transport = sinkhorn_loss(t_dist, y_dist)
                    else:
                        loss_transport = F.mse_loss(t_dist, y_dist)

                    loss_potential = -f(T_out_flat).mean()
                    loss_variance = T_out.var(dim=1).mean()
                    loss_directionality = pseudo_bulk_direction_loss(t_dist, y_dist, Xs)

                    loss_T = (
                        loss_transport
                        + loss_potential
                        + (loss_variance * (1 - GAMMA))
                        + (LAMBDA_DIRECTIONALITY * loss_directionality)
                    )

                    loss_T.backward()
                    transport_optimizer.step()

                # === 2) Train Potential (f) ===
                freeze(T); unfreeze(f)
                potential_optimizer.zero_grad()

                batch = train_dataset.sample(BATCH_SIZE)
                if USE_LATENT:
                    Xs = batch.x_enc.to(DEVICE)
                    Ys = batch.y_enc.to(DEVICE)
                else:
                    Xs = batch.x.to(DEVICE)
                    Ys = batch.y.to(DEVICE)

                pertnums = batch.pertnum.to(DEVICE)
                curr_batch_size = Xs.shape[0]

                # Single Z for f-update
                Z_single = torch.randn(curr_batch_size, 1, ZDIM, device=DEVICE)
                XZ_single = torch.cat([Xs.unsqueeze(1), Z_single], dim=2).view(-1, INPUT_DIM)

                with torch.no_grad():
                    if USE_GRAPH:
                        fake_Ys = T(XZ_single, pertnums, edge_index)
                    else:
                        fake_Ys = T(XZ_single, pertnums)

                real_score = f(Ys).mean()
                fake_score = f(fake_Ys).mean()
                loss_f = fake_score - real_score

                loss_f.backward()
                potential_optimizer.step()

                pbar.set_postfix({"L_T": float(loss_T.item()), "L_f": float(loss_f.item())})
                pbar.update(1)

        # --------------------
        # VALIDATION
        # --------------------
        print("Testing Validation ...")
        T.eval()

        val_mse_list = []
        val_demse_list = []

        PertPredictions = defaultdict(list)
        DePertPredictions = defaultdict(list)

        for _ in range(NUM_STEPS):
            batch = val_dataset.sample(BATCH_SIZE)

            Xs_val, Ys_val = batch.x, batch.y
            pertnums = batch.pertnum
            de_idxs = batch.de_idx

            if USE_LATENT:
                Xs_val_enc = batch.x_enc.to(DEVICE)
                Ys_val_enc = batch.y_enc.to(DEVICE)
                Ys_val = Ys_val.to(DEVICE)  # keep raw for expression-metrics
            else:
                Xs_val_enc = Xs_val.to(DEVICE)
                Ys_val = Ys_val.to(DEVICE)

            pertnums = pertnums.to(DEVICE)
            de_idxs = de_idxs.to(DEVICE)

            # Predict with 1 random Z
            z = torch.randn(Xs_val_enc.shape[0], ZDIM, device=DEVICE)
            xz = torch.cat([Xs_val_enc, z], dim=1)

            with torch.no_grad():
                if USE_GRAPH:
                    pred_emb = T(xz, pertnums, edge_index)
                else:
                    pred_emb = T(xz, pertnums)

                if USE_LATENT:
                    pred = decoder(pred_emb)
                else:
                    pred = pred_emb

            mse = F.mse_loss(pred, Ys_val)
            val_mse_list.append(float(mse.item()))

            preds_de = pred[torch.arange(BATCH_SIZE, device=DEVICE)[:, None], de_idxs]
            Ys_de = Ys_val[torch.arange(BATCH_SIZE, device=DEVICE)[:, None], de_idxs]
            de_mse = F.mse_loss(preds_de, Ys_de)
            val_demse_list.append(float(de_mse.item()))

            # Store predictions
            for pertnum_i, pred_sample in zip(pertnums.cpu().numpy(), pred.detach().cpu().numpy()):
                PertPredictions[pertnum_i].append(torch.from_numpy(pred_sample))

            for pertnum_i, depred_sample in zip(pertnums.cpu().numpy(), preds_de.detach().cpu().numpy()):
                DePertPredictions[pertnum_i].append(torch.from_numpy(depred_sample))

        # Pert-wise MMD
        metrics_dict = {}
        for pert, sampleset in PertPredictions.items():
            true_pert_samples = val_dataset.adata.X[val_dataset.pertnums == pert]
            if hasattr(true_pert_samples, "toarray"):
                true_pert_samples = true_pert_samples.toarray()
            else:
                true_pert_samples = true_pert_samples.copy()

            pred_array = np.array([sample.numpy() for sample in sampleset])

            mmd_batch_size = min(pred_array.shape[0], true_pert_samples.shape[0])
            if mmd_batch_size == 0:
                continue

            num_times = int(max(pred_array.shape[0], true_pert_samples.shape[0]) / mmd_batch_size)
            num_times = max(1, num_times)

            mmd_value = 0.0
            if pred_array.shape[0] > true_pert_samples.shape[0]:
                for _ in range(num_times):
                    predbatch = pred_array[torch.randint(0, high=pred_array.shape[0], size=(mmd_batch_size,))]
                    default_evaluator.state.metrics["mmd"] = 0.0
                    default_evaluator.run([(torch.from_numpy(true_pert_samples).float(), torch.from_numpy(predbatch).float())])
                    mmd_value += float(default_evaluator.state.metrics["mmd"])
            else:
                for _ in range(num_times):
                    truebatch = true_pert_samples[torch.randint(0, high=true_pert_samples.shape[0], size=(mmd_batch_size,))]
                    default_evaluator.state.metrics["mmd"] = 0.0
                    default_evaluator.run([(torch.from_numpy(truebatch).float(), torch.from_numpy(pred_array).float())])
                    mmd_value += float(default_evaluator.state.metrics["mmd"])

            mmd_value /= num_times
            metrics_dict[pert] = mmd_value
            print(f"Epoch {epoch+1} Perturbation {pert} MMD: {mmd_value:.4f}")

        # P-values
        pdict = CollectPValues(PertPredictions, val_dataset)
        average_pvalue = float(np.mean([np.mean(v) for v in pdict.values()]))
        print(f"Epoch {epoch+1} Average P-Value: {average_pvalue:.4f}")
        all_epoch_pvalues.append(pdict)

        # Pseudo-bulk metrics
        ma_pseudo_bulked_mse = MeanAggregatedPseduoBulkMSE(
            PertPredictions=PertPredictions,
            adata=adata,
            Pert2De=val_dataset.pert2de,
            idx2pert=idx2gene,
        )

        curr_mse = float(ma_pseudo_bulked_mse["pertwide_mse"])
        curr_demse = float(ma_pseudo_bulked_mse["pertwide_demse"])

        if curr_mse < best_val_mse:
            best_val_mse = curr_mse
            best_model = [T.state_dict(), f.state_dict()]

        epochValMSEs.append(float(np.mean(val_mse_list)))
        epochValDeMSEs.append(float(np.mean(val_demse_list)))

        print(f"Epoch {epoch+1} Val MSE: {curr_mse:.4f}")
        print(f"Epoch {epoch+1} Val DE MSE: {curr_demse:.4f}")

        # Save per-epoch models
        torch.save(T.state_dict(), f"transport_map_model_{epoch}_.pth")
        torch.save(f.state_dict(), f"potential_network_model_{epoch}_.pth")

    # --------------------
    # SAVE FINAL
    # --------------------
    torch.save(T.state_dict(), "final_transport_map_model.pth")
    torch.save(f.state_dict(), "final_potential_network_model.pth")

    # Save best model
    if best_model is not None:
        torch.save(best_model[0], "best_model_transport_map.pth")
        torch.save(best_model[1], "best_model_potential_network.pth")

    # --------------------
    # TEST PHASE
    # --------------------
    print("Testing Phase begins ....")
    T.eval(); f.eval()

    TEST_STEPS = NUM_STEPS * 10

    PertPredictions = defaultdict(list)
    DePertPredictions = defaultdict(list)

    idx2gene_test = {idx: gene for gene, idx in test_dataset.gene2num.items()}

    for _ in range(TEST_STEPS):
        batch = test_dataset.sample(BATCH_SIZE)

        Xs_raw, Ys_raw = batch.x, batch.y
        pertnums = batch.pertnum
        de_idxs = batch.de_idx

        if USE_LATENT:
            Xs_enc = batch.x_enc.to(DEVICE)
            Ys = Ys_raw.to(DEVICE)
        else:
            Xs_enc = Xs_raw.to(DEVICE)
            Ys = Ys_raw.to(DEVICE)

        pertnums = pertnums.to(DEVICE)
        de_idxs = de_idxs.to(DEVICE)

        z = torch.randn(Xs_enc.shape[0], ZDIM, device=DEVICE)
        xz = torch.cat([Xs_enc, z], dim=1)

        with torch.no_grad():
            if USE_GRAPH:
                pred_emb = T(xz, pertnums, edge_index)
            else:
                pred_emb = T(xz, pertnums)

            if USE_LATENT:
                pred = decoder(pred_emb)
            else:
                pred = pred_emb

        preds_de = pred[torch.arange(BATCH_SIZE, device=DEVICE)[:, None], de_idxs]

        for pertnum_i, pred_sample in zip(pertnums.cpu().numpy(), pred.detach().cpu().numpy()):
            PertPredictions[pertnum_i].append(torch.from_numpy(pred_sample))

        for pertnum_i, depred_sample in zip(pertnums.cpu().numpy(), preds_de.detach().cpu().numpy()):
            DePertPredictions[pertnum_i].append(torch.from_numpy(depred_sample))

    # Test MMD
    for pert, sampleset in PertPredictions.items():
        true_pert_samples = test_dataset.adata.X[test_dataset.pertnums == pert]
        if hasattr(true_pert_samples, "toarray"):
            true_pert_samples = true_pert_samples.toarray()
        else:
            true_pert_samples = true_pert_samples.copy()

        pred_array = np.array([sample.numpy() for sample in sampleset])

        mmd_batch_size = min(pred_array.shape[0], true_pert_samples.shape[0])
        if mmd_batch_size == 0:
            continue

        num_times = int(max(pred_array.shape[0], true_pert_samples.shape[0]) / mmd_batch_size)
        num_times = max(1, num_times)

        mmd_value = 0.0
        if pred_array.shape[0] > true_pert_samples.shape[0]:
            for _ in range(num_times):
                predbatch = pred_array[torch.randint(0, high=pred_array.shape[0], size=(mmd_batch_size,))]
                default_evaluator.state.metrics["mmd"] = 0.0
                default_evaluator.run([(torch.from_numpy(true_pert_samples).float(), torch.from_numpy(predbatch).float())])
                mmd_value += float(default_evaluator.state.metrics["mmd"])
        else:
            for _ in range(num_times):
                truebatch = true_pert_samples[torch.randint(0, high=true_pert_samples.shape[0], size=(mmd_batch_size,))]
                default_evaluator.state.metrics["mmd"] = 0.0
                default_evaluator.run([(torch.from_numpy(truebatch).float(), torch.from_numpy(pred_array).float())])
                mmd_value += float(default_evaluator.state.metrics["mmd"])

        mmd_value /= num_times
        print(f"Test Perturbation {pert} MMD: {mmd_value:.4f}")

    # Save epoch-wise p-values (optional)
    with open("val_perturbation_pvalues_epochwise.json", "w") as fjson:
        json.dump([{str(k): [float(vv) for vv in v] for k, v in epoch.items()} for epoch in all_epoch_pvalues], fjson)

    print("Done.")


if __name__ == "__main__":
    main()
