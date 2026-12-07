import argparse
import scanpy as sc
import pandas as pd
import numpy as np
import torch
from utils import set_seed, wass2
from data import get_data
from model import MLP, ModelFlexibleEmbs
from train import train_flexible_embs, eval_flexible_embs
from sklearn.metrics import mean_squared_error
from scipy.stats import pearsonr

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset") # norman, adamson, replogle_rpe1_essential_short
    parser.add_argument("--ablation", default=None) # None, llm, no_string, no_sinkhorn (no_string = llm+go)
    parser.add_argument("--data_split_seed", default=0) 
    parser.add_argument("--save_mode", default=None) # None, "mean", "cells"
    parser.add_argument("--split_mode", default="gene") # "pert_comb_only", "gene"

    args = parser.parse_args()

    DATASET = args.dataset
    DATA_SPLIT_SEED = args.data_split_seed
    ablation_model = args.ablation
    save_mode = args.save_mode
    split_mode = args.split_mode

    print(f"================================= ds {DATASET} ablation {ablation_model} seed {DATA_SPLIT_SEED} =================================", flush=True)

    multi_gene = True if DATASET.startswith("norman") else False

    use_emd = True
    batch_train = True

    # read data

    if DATASET == "norman":
        adata = sc.read_h5ad("dataset/norman.h5ad")
    if DATASET == "adamson":
        adata = sc.read_h5ad("dataset/adamson.h5ad")
    if DATASET == "replogle_rpe1_essential_short":
        adata = sc.read_h5ad("dataset/gears/replogle_rpe1_essential.h5ad")
        adata = adata[adata.obs["condition"].apply(lambda x: True if x == "ctrl" else [g for g in x.split("+") if g != "ctrl"][0] in adata.var["gene_name"].to_numpy())]
    if DATASET == "norman_umi_go":
        adata = sc.read_h5ad("dataset/norman_umi_go.h5ad")

    adata.obs["n_genes_pert"] = adata.obs["condition"].apply(lambda x: len([i for i in x.split("+") if i != "ctrl"]))

    # llm embeddings
    gene_embs_map = pd.read_pickle('dataset/gene_embs.pickle')

    # filter perts missing llm embs

    genes = adata.var["gene_name"].to_numpy()
    print(len(np.unique(adata.obs['condition'].values)))
    non_missing_perts = []
    for i in np.unique(adata.obs['condition'].values):
        if i != "ctrl":
            gs = [g in gene_embs_map.keys() for g in i.split('+') if g != "ctrl"]
            if np.all(gs):
                non_missing_perts.append(i)
    non_missing_perts = list(set(non_missing_perts)) + ["ctrl"]
    adata = adata[adata.obs["condition"].isin(non_missing_perts)]
    print(len(non_missing_perts))

    # split
    if split_mode == "gene":
        from gears.data_utils import DataSplitter
        splitter = DataSplitter(adata, "simulation")
        adata, subgroups = splitter.split_data(train_gene_set_size = 0.75,
                                                combo_seen2_train_frac = 0.75,
                                                seed=DATA_SPLIT_SEED,
                                                test_perts = None,
                                                only_test_set_perts = False
                                                )

    if split_mode == "pert_comb_only":
        np.random.seed(DATA_SPLIT_SEED)
        pert_combs = adata[adata.obs["n_genes_pert"]>1].obs["condition"].unique()
        test_perts = np.random.choice(pert_combs, int(len(pert_combs)*0.5), replace=False)
        train_val_perts = [p for p in adata.obs["condition"].unique() if p not in test_perts and p != "ctrl"]
        val_perts = list(np.random.choice(train_val_perts, int(len(train_val_perts) * 0.1), replace=False))
        train_perts = [p for p in train_val_perts if p not in val_perts] + ["ctrl"]
        adata.obs["split"] = adata.obs["condition"].apply(lambda x: "train" if x in train_perts else "val" if x in val_perts else "test" if x in test_perts else None)
        assert(np.all(adata.obs["split"].notnull()))

    # pert genes

    pert_genes = []
    for p in adata.obs["condition"].unique():
        pert_genes.extend([g for g in p.split("+") if g != "ctrl"])
    pert_genes = list(set(pert_genes))

    # go

    if DATASET == "replogle_rpe1_essential_short":
        interactions_go = pd.read_csv(f"dataset/go_replogle_rpe1_essential.csv")
    elif DATASET == "norman_umi_go":
        interactions_go = pd.read_csv(f"dataset/go_norman.csv")
    else:
        interactions_go = pd.read_csv(f"dataset/go_{DATASET}.csv")

    # string

    interactions_string = pd.read_parquet("dataset/string_db.parquet")  
    interactions_string["weight"] = interactions_string["weight"] / interactions_string["weight"].abs().max()

    # to idx

    gene_to_idx = {gene: idx for idx, gene in enumerate(genes)}
    pert_gene_to_idx = {gene: idx for idx, gene in enumerate(pert_genes)}

    n_genes = len(genes)
    n_pert_genes = len(pert_genes)

    # get go mtx

    gene_go = np.zeros((n_pert_genes, n_genes), dtype=np.float32)

    for _, row in interactions_go.iterrows():
        if row['source'] in pert_genes and row["target"] in genes:
            src = pert_gene_to_idx[row['source']]
            tgt = gene_to_idx[row['target']]
            gene_go[src, tgt] = row['importance']

    gene_go = torch.FloatTensor(gene_go)

    # get string mtx

    gene_string = np.zeros((n_pert_genes, n_genes), dtype=np.float32)

    for _, row in interactions_string.iterrows():
        if row['regulator'] in pert_genes and row["target"] in genes:
            src = pert_gene_to_idx[row['regulator']]
            tgt = gene_to_idx[row['target']]
            gene_string[src, tgt] = row['weight']

    gene_string = torch.FloatTensor(gene_string)


    # get llm mtx

    emb_dim = len(gene_embs_map[list(gene_embs_map.keys())[0]])
    gene_llm = np.zeros((n_pert_genes, emb_dim))
    no_embs = []
    for i, g in enumerate(pert_genes):
        gene_llm[i] = gene_embs_map[g]

    gene_llm = torch.FloatTensor(gene_llm)

    # get degs

    if "top_non_zero_de_20" in adata.uns:
        de_genes = dict()
        condition_name_map = {row["condition"]: row["condition_name"] for _, row in adata.obs[["condition", "condition_name"]].drop_duplicates().iterrows()}
        all_perts = [p for p in adata.obs["condition"].unique() if p != "ctrl"]
        for p in all_perts:
            gene_bools = adata.var.index.to_series().apply(lambda x: x in adata.uns["top_non_zero_de_20"][condition_name_map[p]]).to_numpy()
            de_genes[p] = gene_bools
    else:
        de_genes = None

    # get gene pert idx

    gene_pert_idx = dict()
    all_perts = [p for p in adata.obs["condition"].unique() if p != "ctrl"]
    for p in all_perts:
        idxs = []
        for g in p.split("+"):
            if g != "ctrl":
                idxs.append(pert_gene_to_idx[g])
        gene_pert_idx[p] = idxs

    # train

    adata_ctrl = adata[adata.obs["condition"] == "ctrl"]
    adata_pert = adata[adata.obs["condition"] != "ctrl"]

    train_perts = adata_pert[adata_pert.obs["split"]=="train"].obs["condition"].unique()
    val_perts = adata_pert[adata_pert.obs["split"]=="val"].obs["condition"].unique()
    test_perts = adata_pert[adata_pert.obs["split"]=="test"].obs["condition"].unique()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    set_seed()

    x_latent_dim=64
    pert_latent_dim=64
    noise_dim=10
    lr=1e-3
    use_llm = True 
    use_go = True 
    use_string = True 
    use_sinkhorn_loss = True
    n_layers_weight_net = 1 
    weight_decay = 1e-5 
    mean_mse_coeff = 0.3
    de_genes_coeff = 2
    only_sinkhorn_val = False 
    weight_embs = True
    weight_genes = True 
    separate_deg_loss = False

    if ablation_model == "llm":
        use_go = False
        use_string = False
    if ablation_model == "no_string":
        use_string = False
    if ablation_model == "no_sinkhorn":
        use_sinkhorn_loss = False


    train_loader = get_data(adata_ctrl, adata_pert, gene_pert_idx, de_genes, train_perts, batch_size=64, max_batch_size=None if batch_train else 64)
    val_loader = get_data(adata_ctrl, adata_pert, gene_pert_idx, de_genes, val_perts, batch_size=64, max_batch_size=None if batch_train else 64)
    test_loader = get_data(adata_ctrl, adata_pert, gene_pert_idx, de_genes, test_perts, batch_size=None, max_batch_size=None if batch_train else 64)


    encoder = MLP(n_genes + pert_latent_dim, [128, 128], x_latent_dim)
    decoder = MLP(x_latent_dim + pert_latent_dim + noise_dim, [128, 128], n_genes)
    pert_adapter_llm = MLP(emb_dim, [128], pert_latent_dim)
    pert_adapter_go = MLP(n_genes, [128], pert_latent_dim)
    pert_adapter_string = MLP(n_genes, [128], pert_latent_dim)
    embs_weight_net = MLP(pert_latent_dim, None if n_layers_weight_net==1 else [pert_latent_dim]*(n_layers_weight_net - 1), 1) if weight_embs else None
    gene_weight_net = MLP(pert_latent_dim, None if n_layers_weight_net==1 else [pert_latent_dim]*(n_layers_weight_net - 1), 1) if weight_genes else None

    gene_embs = []
    pert_adapters = []
    if use_llm:
        gene_embs.append(gene_llm)
        pert_adapters.append(pert_adapter_llm)
    if use_go:
        gene_embs.append(gene_go)
        pert_adapters.append(pert_adapter_go)
    if use_string:
        gene_embs.append(gene_string)
        pert_adapters.append(pert_adapter_string)


    model = ModelFlexibleEmbs(encoder, decoder, pert_adapters, 
                            gene_weight_net, embs_weight_net, 
                            noise_dim, x_latent_dim, pert_latent_dim)

    model, history = train_flexible_embs(
        model,
        train_loader,
        val_loader,
        gene_embs,
        max_epochs=100,
        early_stop_patience=200,
        lr=lr,
        weight_decay=weight_decay,
        device=device,
        use_sinkhorn_loss=use_sinkhorn_loss,
        de_genes_coeff=de_genes_coeff,
        mean_mse_coeff=mean_mse_coeff,
        pretrain_epochs=100,
        only_sinkhorn_val=only_sinkhorn_val,
        separate_deg_loss=separate_deg_loss
    )

    # eval

    truths, preds, conds, _ = eval_flexible_embs(
        model,
        test_loader,
        gene_embs,
        device
    ) # conds same as test_perts for test_loader
    
    if save_mode == "cells":
        preds_dict = {conds[i]: preds[i] for i in range(len(conds))}
        if ablation_model is None:
            np.savez(f"results/{DATASET}_final_model_preds_{DATA_SPLIT_SEED}.npz", **preds_dict)
        else:
            np.savez(f"results/{DATASET}_final_model_ablation_{ablation_model}_preds_{DATA_SPLIT_SEED}.npz", **preds_dict)
    elif save_mode == "mean":
        preds_dict = {conds[i]: preds[i].mean(0) for i in range(len(conds))}
        if ablation_model is None:
            np.savez(f"results/{DATASET}_final_model_preds_{DATA_SPLIT_SEED}.npz", **preds_dict)
        else:
            np.savez(f"results/{DATASET}_final_model_ablation_{ablation_model}_preds_{DATA_SPLIT_SEED}.npz", **preds_dict)


    ctrl_x = adata_ctrl.X.toarray()

    pert_r2 = []
    pert_mse = []
    pert_emd = [] if use_emd else None
    for i in range(len(truths)):
        pred_p = preds[i]
        truth_p = truths[i]
        if use_emd:
            pert_emd.append(wass2(pred_p, truth_p))
        pert_mse.append(mean_squared_error(pred_p.mean(0), truth_p.mean(0)))
        pert_r2.append(pearsonr(pred_p.mean(0) - ctrl_x.mean(0), truth_p.mean(0) - ctrl_x.mean(0))[0])

    pert_r2_de = None
    pert_mse_de = None
    pert_emd_de = None

    if de_genes is not None:
        pert_r2_de = []
        pert_mse_de = []
        pert_emd_de = [] if use_emd else None
        for i in range(len(truths)):
            gene_bools = adata.var.index.to_series().apply(lambda x: x in adata.uns["top_non_zero_de_20"][condition_name_map[conds[i]]]).to_list()
            pred_p_de = preds[i][:, gene_bools]
            truth_p_de = truths[i][:, gene_bools]
            ctrl_de = ctrl_x[:, gene_bools]
            if use_emd:
                pert_emd_de.append(wass2(pred_p_de, truth_p_de))
            pert_mse_de.append(mean_squared_error(pred_p_de.mean(0), truth_p_de.mean(0)))
            pert_r2_de.append(pearsonr(pred_p_de.mean(0) - ctrl_de.mean(0), truth_p_de.mean(0) - ctrl_de.mean(0))[0])

    res = pd.DataFrame({
        "pert_r2": pert_r2,
        "pert_mse": pert_mse,
        "pert_emd": pert_emd,
        "pert_r2_de": pert_r2_de,
        "pert_mse_de": pert_mse_de,
        "pert_emd_de": pert_emd_de,
    }, index=test_perts)
    if ablation_model is None:
        res.to_csv(f"results/{DATASET}_final_model_{DATA_SPLIT_SEED}.csv")
    else:
        res.to_csv(f"results/{DATASET}_final_model_ablation_{ablation_model}_{DATA_SPLIT_SEED}.csv")
