import argparse
import copy
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("WANDB_MODE", "disabled")

import yaml

try:
    import optuna
except ImportError as exc:
    raise SystemExit(
        "optuna is not installed in this environment. Install it first with `pip install optuna`."
    ) from exc

from main import FullConfig, main as train_main


DEFAULT_BASE_CONFIG = (
    "/scratch/saigum/DistributedscNOT/configs/datasets/adamson/Adamson_MoE_NoPotential_Main3.yaml"
)


def build_main_kwargs(config: FullConfig, config_dict: dict[str, Any]) -> dict[str, Any]:
    return {
        "BATCH_SIZE": config.training.batch_size,
        "HIDDEN_DIM": config.model.hidden_dim,
        "NHEAD": config.model.nhead,
        "T_ITER": config.training.t_iter,
        "F_ITER": config.training.f_iter,
        "Z_SIZE": config.model.z_size,
        "GAMMA": config.training.gamma,
        "NUM_STEPS": config.training.num_steps,
        "NUM_EPOCHS": config.training.num_epochs,
        "USE_EMBEDDINGS": False,
        "EMBEDDING_DIM": 0,
        "USE_LATENT": config.model.use_latent,
        "LATENT_DIM": config.model.latent_dim,
        "USE_GRAPH": config.model.use_graph,
        "USE_SINKHORN": config.training.use_sinkhorn,
        "USE_PSEUDOBULK_MSE": config.training.use_pseudobulk_mse,
        "USE_GENE_ONTOLOGY": config.training.use_gene_ontology,
        "H5AD_PATH": config.data.h5ad_path,
        "GO_ROOT_PATH": config.data.go_root_path,
        "AE_WEIGHTS_PATH": config.data.ae_weights_path or "",
        "SUBSET_PERCENT": config.data.subset_percent,
        "GRN_TSV_PATH": config.data.grn_tsv_path if config.model.use_graph else "",
        "EMBEDDINGS_JSON_PATH": "",
        "TRAIN_SPLIT": config.data.splits.get("train", 0.8),
        "TEST_SPLIT": config.data.splits.get("test", 0.1),
        "VAL_SPLIT": config.data.splits.get("val", 0.1),
        "LR_TRANSPORT": config.training.lr_transport,
        "LR_POTENTIAL": config.training.lr_potential,
        "LAMBDA_DIRECTIONALITY": config.training.lambda_directionality,
        "CRITIC_DRIFT": config.training.critic_drift,
        "LAMBDA_VAR_MATCHING": config.training.lambda_var_matching,
        "LAMBDA_COV_MATCHING": config.training.lambda_cov_matching,
        "SEED": config.seed,
        "WEIGHT_DECAY": config.training.weight_decay,
        "pert_embeddings_file": config.model.pert_embeddings_file,
        "WANDB_RUN_NAME": config.training.wandb_run_name,
        "ABLATE_POTENTIAL_NETWORK": config.training.ablate_potential_network,
        "USE_CHEAPER_POTENTIAL": config.model.use_cheaper_potential,
        "CONTRASTIVE_PRETRAINING": config.training.contrastive_pretraining,
        "ENFORCE_CYCLE_CONSISTENCY": config.training.enforce_cycle_consistency,
        "WARMUP_EPOCHS": config.training.warmup_epochs,
        "VALIDATION_STEPS": config.training.validation_steps,
        "TEST_STEPS": config.training.test_steps,
        "RUN_TEST": config.training.run_test,
        "OUTPUT_DIR": config.training.output_dir,
        "FOUNDATION_EMB_KEY": config.training.foundation_emb_key,
        "FOUNDATION_PRETRAIN_EPOCHS": config.training.foundation_pretrain_epochs,
        "FOUNDATION_PRETRAIN_BATCH_SIZE": config.training.foundation_pretrain_batch_size,
        "FOUNDATION_PRETRAIN_LR": config.training.foundation_pretrain_lr,
        "USE_AIDO_POTENTIAL": config.training.use_aido_potential,
        "PATHWAY_SUPERVISION_FILE": config.training.pathway_supervision_file,
        "PATHWAY_LOCAL_LOSS_WEIGHT": config.training.pathway_local_loss_weight,
        "PATHWAY_DELTA_LOSS_WEIGHT": config.training.pathway_delta_loss_weight,
        "USE_HYBRID_DISTRIBUTION_LOSS": config.training.use_hybrid_distribution_loss,
        "HYBRID_SINKHORN_WEIGHT": config.training.hybrid_sinkhorn_weight,
        "HYBRID_POINTWISE_WEIGHT": config.training.hybrid_pointwise_weight,
        "CONDITIONAL_POTENTIAL": config.model.conditional_potential,
        "USE_FILM_POTENTIAL": config.model.use_film_potential,
        "USE_HYPERNETWORK": config.model.use_hypernetwork,
        "USE_PCNET": config.model.use_pcnet,
        "USE_MOE_DECODER": config.model.use_moe_decoder,
        "MOE_NUM_EXPERTS": config.model.moe_num_experts,
        "MOE_TOP_K": config.model.moe_top_k,
        "MOE_PRIOR_WEIGHT": config.model.moe_prior_weight,
        "MOE_ROUTER_HIDDEN_DIM": config.model.moe_router_hidden_dim,
        "MOE_USE_PATHWAY_CLUSTERS": config.model.moe_use_pathway_clusters,
        "MOE_PATHWAY_FILE": config.model.moe_pathway_file,
        "MOE_PATHWAY_NUM_BUCKETS": config.model.moe_pathway_num_buckets,
        "MOE_PATHWAY_CLUSTER_SEED": config.model.moe_pathway_cluster_seed,
        "USE_OT_GENE_PERT_MODEL": config.model.use_ot_gene_pert_model,
        "OT_GENE_PERT_ROOT": config.model.ot_gene_pert_root,
        "OT_GENE_PERT_DATASET_NAME": config.model.ot_gene_pert_dataset_name,
        "OT_GENE_PERT_ABLATION": config.model.ot_gene_pert_ablation,
        "OT_GENE_PERT_USE_GO": config.model.ot_gene_pert_use_go,
        "OT_GENE_PERT_USE_STRING": config.model.ot_gene_pert_use_string,
        "OT_GENE_PERT_ICNN_HIDDEN": config.model.ot_gene_pert_icnn_hidden,
        "OT_GENE_PERT_STRONG_CONVEXITY": config.model.ot_gene_pert_strong_convexity,
        "USE_HVG": config.data.use_hvg,
        "MOE_AUX_LOSS_WEIGHT": config.training.moe_aux_loss_weight,
        "OT_GENE_PERT_N_CRITIC_STEPS": config.training.ot_gene_pert_n_critic_steps,
        "OT_GENE_PERT_PRETRAIN_EPOCHS": config.training.ot_gene_pert_pretrain_epochs,
        "OT_GENE_PERT_EARLY_STOP_PATIENCE": config.training.ot_gene_pert_early_stop_patience,
        "config_dict": config_dict,
    }


def apply_adamson_moe_w2_search_space(
    trial: optuna.Trial,
    config_dict: dict[str, Any],
    study_dir: Path,
    study_name: str,
) -> tuple[FullConfig, dict[str, Any]]:
    trial_config = copy.deepcopy(config_dict)

    trial_config["seed"] = int(trial.suggest_int("seed", 0, 4))

    model_cfg = trial_config["model"]
    data_cfg = trial_config["data"]
    train_cfg = trial_config["training"]

    model_cfg["use_latent"] = False
    model_cfg["use_graph"] = False
    model_cfg["use_gene_ontology"] = False
    model_cfg["use_moe_decoder"] = True
    model_cfg["conditional_potential"] = False
    model_cfg["use_hypernetwork"] = False
    model_cfg["use_pcnet"] = False
    model_cfg["use_cheaper_potential"] = False
    model_cfg["use_moe_decoder"] = True
    model_cfg["moe_use_pathway_clusters"] = True
    model_cfg["moe_pathway_file"] = model_cfg.get("moe_pathway_file") or str(
        Path("/scratch/saigum/DistributedscNOT/CPDB_pathways_genes.tab")
    )

    data_cfg["h5ad_path"] = data_cfg.get("h5ad_path") or str(
        Path("/scratch/saigum/DistributedscNOT/datasets/adamson/adamson/perturb_processed_embeddings.h5ad")
    )
    data_cfg["use_hvg"] = bool(data_cfg.get("use_hvg", True))

    train_cfg["ablate_potential_network"] = True
    train_cfg["use_pseudobulk_mse"] = True
    train_cfg["use_sinkhorn"] = False
    train_cfg["contrastive_pretraining"] = False
    train_cfg["enforce_cycle_consistency"] = False
    train_cfg["run_test"] = False
    train_cfg["test_steps"] = 0
    train_cfg["use_aido_potential"] = False
    train_cfg["use_hybrid_distribution_loss"] = True
    train_cfg["wandb_run_name"] = f"{study_name}-trial-{trial.number}"

    train_cfg["batch_size"] = trial.suggest_categorical("batch_size", [4, 6, 8])
    model_cfg["hidden_dim"] = trial.suggest_categorical("hidden_dim", [128, 256, 384])
    model_cfg["nhead"] = trial.suggest_categorical("nhead", [4, 8])
    model_cfg["z_size"] = trial.suggest_categorical("z_size", [4, 8, 16])

    train_cfg["t_iter"] = trial.suggest_categorical("t_iter", [3, 5, 7])
    train_cfg["lr_transport"] = trial.suggest_float("lr_transport", 3e-5, 5e-4, log=True)
    train_cfg["weight_decay"] = trial.suggest_categorical("weight_decay", [0.0, 1e-6, 1e-5, 1e-4])

    train_cfg["lambda_directionality"] = trial.suggest_float("lambda_directionality", 0.05, 0.40)
    train_cfg["lambda_var_matching"] = trial.suggest_float("lambda_var_matching", 0.0, 0.60)
    train_cfg["lambda_cov_matching"] = trial.suggest_float("lambda_cov_matching", 0.0, 0.30)

    model_cfg["moe_pathway_num_buckets"] = trial.suggest_categorical(
        "moe_pathway_num_buckets", [16, 24, 32, 48, 64]
    )
    model_cfg["moe_top_k"] = trial.suggest_categorical("moe_top_k", [1, 2, 4, 6])
    model_cfg["moe_prior_weight"] = trial.suggest_float("moe_prior_weight", 0.40, 0.95)
    model_cfg["moe_router_hidden_dim"] = trial.suggest_categorical(
        "moe_router_hidden_dim", [128, 256, 384]
    )

    train_cfg["moe_aux_loss_weight"] = trial.suggest_float(
        "moe_aux_loss_weight", 1e-4, 5e-2, log=True
    )
    train_cfg["pathway_local_loss_weight"] = trial.suggest_float(
        "pathway_local_loss_weight", 0.0, 0.20
    )
    train_cfg["pathway_delta_loss_weight"] = trial.suggest_float(
        "pathway_delta_loss_weight", 0.02, 0.40
    )
    train_cfg["hybrid_sinkhorn_weight"] = trial.suggest_float(
        "hybrid_sinkhorn_weight", 0.05, 0.80
    )
    train_cfg["hybrid_pointwise_weight"] = trial.suggest_float(
        "hybrid_pointwise_weight", 0.01, 0.25
    )

    trial_output_dir = study_dir / f"trial_{trial.number:04d}"
    train_cfg["output_dir"] = str(trial_output_dir)

    config = FullConfig(**trial_config)
    return config, trial_config


def build_config_from_params(
    params: dict[str, Any],
    base_config_dict: dict[str, Any],
    study_dir: Path,
    study_name: str,
    trial_number: int,
) -> dict[str, Any]:
    config_dict = copy.deepcopy(base_config_dict)

    model_cfg = config_dict["model"]
    data_cfg = config_dict["data"]
    train_cfg = config_dict["training"]

    config_dict["seed"] = int(params.get("seed", config_dict.get("seed", 0)))

    model_cfg["use_latent"] = False
    model_cfg["use_graph"] = False
    model_cfg["use_moe_decoder"] = True
    model_cfg["conditional_potential"] = False
    model_cfg["use_hypernetwork"] = False
    model_cfg["use_pcnet"] = False
    model_cfg["use_cheaper_potential"] = False
    model_cfg["moe_use_pathway_clusters"] = True
    model_cfg["moe_pathway_file"] = model_cfg.get("moe_pathway_file") or str(
        Path("/scratch/saigum/DistributedscNOT/CPDB_pathways_genes.tab")
    )

    data_cfg["h5ad_path"] = data_cfg.get("h5ad_path") or str(
        Path("/scratch/saigum/DistributedscNOT/datasets/adamson/adamson/perturb_processed_embeddings.h5ad")
    )
    data_cfg["use_hvg"] = bool(data_cfg.get("use_hvg", True))

    train_cfg["ablate_potential_network"] = True
    train_cfg["use_pseudobulk_mse"] = True
    train_cfg["use_sinkhorn"] = False
    train_cfg["use_gene_ontology"] = False
    train_cfg["contrastive_pretraining"] = False
    train_cfg["enforce_cycle_consistency"] = False
    train_cfg["run_test"] = False
    train_cfg["test_steps"] = 0
    train_cfg["use_aido_potential"] = False
    train_cfg["use_hybrid_distribution_loss"] = True
    train_cfg["wandb_run_name"] = f"{study_name}-trial-{trial_number}"

    train_cfg["batch_size"] = int(params["batch_size"])
    model_cfg["hidden_dim"] = int(params["hidden_dim"])
    model_cfg["nhead"] = int(params["nhead"])
    model_cfg["z_size"] = int(params["z_size"])

    train_cfg["t_iter"] = int(params["t_iter"])
    train_cfg["lr_transport"] = float(params["lr_transport"])
    train_cfg["weight_decay"] = float(params["weight_decay"])

    train_cfg["lambda_directionality"] = float(params["lambda_directionality"])
    train_cfg["lambda_var_matching"] = float(params["lambda_var_matching"])
    train_cfg["lambda_cov_matching"] = float(params["lambda_cov_matching"])

    model_cfg["moe_pathway_num_buckets"] = int(params["moe_pathway_num_buckets"])
    model_cfg["moe_top_k"] = int(params["moe_top_k"])
    model_cfg["moe_prior_weight"] = float(params["moe_prior_weight"])
    model_cfg["moe_router_hidden_dim"] = int(params["moe_router_hidden_dim"])

    train_cfg["moe_aux_loss_weight"] = float(params["moe_aux_loss_weight"])
    train_cfg["pathway_local_loss_weight"] = float(params["pathway_local_loss_weight"])
    train_cfg["pathway_delta_loss_weight"] = float(params["pathway_delta_loss_weight"])
    train_cfg["hybrid_sinkhorn_weight"] = float(params["hybrid_sinkhorn_weight"])
    train_cfg["hybrid_pointwise_weight"] = float(params["hybrid_pointwise_weight"])

    trial_output_dir = study_dir / f"trial_{trial_number:04d}"
    train_cfg["output_dir"] = str(trial_output_dir)

    return config_dict


def objective_factory(
    base_config_dict: dict[str, Any],
    study_dir: Path,
    metric_name: str,
    study_name: str,
):
    def objective(trial: optuna.Trial) -> float:
        config, trial_config = apply_adamson_moe_w2_search_space(
            trial=trial,
            config_dict=base_config_dict,
            study_dir=study_dir,
            study_name=study_name,
        )
        metrics = train_main(**build_main_kwargs(config, trial_config))
        if metrics is None:
            raise RuntimeError("main.py returned no metrics for this trial.")

        metric_value = float(metrics[metric_name])
        trial.set_user_attr("output_dir", config.training.output_dir)
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                trial.set_user_attr(key, float(value))
        return metric_value

    return objective


def write_study_outputs(
    study: optuna.Study,
    base_config_dict: dict[str, Any],
    study_dir: Path,
    study_name: str,
) -> None:
    best_trial = study.best_trial
    best_config_dict = build_config_from_params(
        params=best_trial.params,
        base_config_dict=base_config_dict,
        study_dir=study_dir,
        study_name=study_name,
        trial_number=best_trial.number,
    )
    best_config = FullConfig(**best_config_dict)

    summary = {
        "study_name": study.study_name,
        "best_trial_number": best_trial.number,
        "best_value": float(study.best_value),
        "best_params": best_trial.params,
        "best_user_attrs": best_trial.user_attrs,
        "n_trials": len(study.trials),
    }

    with open(study_dir / "best_config.yaml", "w") as fp:
        yaml.safe_dump(best_config_dict, fp, sort_keys=False)

    with open(study_dir / "study_summary.json", "w") as fp:
        json.dump(summary, fp, indent=2)

    serializable_trials = []
    for trial in study.trials:
        serializable_trials.append(
            {
                "number": trial.number,
                "state": str(trial.state),
                "value": None if trial.value is None else float(trial.value),
                "params": trial.params,
                "user_attrs": trial.user_attrs,
            }
        )

    with open(study_dir / "trials.json", "w") as fp:
        json.dump(serializable_trials, fp, indent=2)

    with open(study_dir / "best_metrics.json", "w") as fp:
        json.dump(best_trial.user_attrs, fp, indent=2)

    _ = best_config


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Optuna hyperparameter search for Adamson MoE with W2-focused objective."
    )
    parser.add_argument("--base-config", type=str, default=DEFAULT_BASE_CONFIG)
    parser.add_argument("--study-name", type=str, default="adamson_moe_w2_optuna")
    parser.add_argument("--study-dir", type=str, default="/scratch/saigum/DistributedscNOT/optuna_runs")
    parser.add_argument("--storage", type=str, default=None)
    parser.add_argument("--n-trials", type=int, default=20)
    parser.add_argument("--metric", type=str, default="best_val_w2")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    with open(args.base_config, "r") as fp:
        base_config_dict = yaml.safe_load(fp)

    study_dir = Path(args.study_dir) / args.study_name
    study_dir.mkdir(parents=True, exist_ok=True)

    sampler = optuna.samplers.TPESampler(seed=args.seed)
    study = optuna.create_study(
        study_name=args.study_name,
        direction="minimize",
        sampler=sampler,
        storage=args.storage,
        load_if_exists=True,
    )
    study.set_user_attr("base_config", args.base_config)
    study.set_user_attr("metric", args.metric)

    study.optimize(
        objective_factory(
            base_config_dict=base_config_dict,
            study_dir=study_dir,
            metric_name=args.metric,
            study_name=args.study_name,
        ),
        n_trials=args.n_trials,
    )

    write_study_outputs(
        study=study,
        base_config_dict=base_config_dict,
        study_dir=study_dir,
        study_name=args.study_name,
    )

    print(f"Best {args.metric}: {study.best_value:.6f}")
    print(f"Best trial: {study.best_trial.number}")
    print(f"Best config written to: {study_dir / 'best_config.yaml'}")


if __name__ == "__main__":
    main()
