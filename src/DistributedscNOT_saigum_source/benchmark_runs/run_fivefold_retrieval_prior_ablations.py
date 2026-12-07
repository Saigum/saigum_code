from __future__ import annotations

import argparse
import csv
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmark_runs.otgenepert_benchmark_common import (
    DEFAULT_PYTHON,
    DATASET_SPECS,
    dump_yaml,
    prepare_config,
    read_json,
    write_json,
)


SOURCE_SPLIT_ROOT = REPO_ROOT / "benchmark_runs" / "retrieval_otgenepert_task_benchmark" / "splits"
BASE_RERUN_ROOT = REPO_ROOT / "benchmark_runs" / "fivefold_retrieval_prior_ablations"
COLLECTOR = REPO_ROOT / "benchmark_runs" / "collect_and_plot_retrieval_prior_ablations.py"
DEFAULT_DATASETS = [
    "adamson",
    "norman",
    "dixit",
    "replogle_k562_essential",
    "replogle_rpe1_essential",
]
MODEL_CONFIGS = {
    "baseline": {
        "adamson": REPO_ROOT / "configs/datasets/adamson/full_set/Adamson_OTGenePert.yaml",
        "norman": REPO_ROOT / "configs/datasets/norman/full_set/Norman_OTGenePert.yaml",
        "dixit": REPO_ROOT / "configs/datasets/dixit/full_set/Dixit_OTGenePert.yaml",
        "replogle_k562_essential": REPO_ROOT / "configs/datasets/replogle_k562_essential/full_set/Replogle_K562_Essential_OTGenePert.yaml",
        "replogle_rpe1_essential": REPO_ROOT / "configs/datasets/replogle_rpe1_essential/full_set/Replogle_RPE1_Essential_OTGenePert.yaml",
    },
    "retrieval_full": {
        "adamson": REPO_ROOT / "configs/datasets/adamson/full_set/Adamson_OTGenePert_RetrievalPriorSourcewise.yaml",
        "norman": REPO_ROOT / "configs/datasets/norman/full_set/Norman_OTGenePert_RetrievalPrior.yaml",
        "dixit": REPO_ROOT / "configs/datasets/dixit/full_set/Dixit_OTGenePert_RetrievalPrior.yaml",
        "replogle_k562_essential": REPO_ROOT / "configs/datasets/replogle_k562_essential/full_set/Replogle_K562_Essential_OTGenePert_RetrievalPrior.yaml",
        "replogle_rpe1_essential": REPO_ROOT / "configs/datasets/replogle_rpe1_essential/full_set/Replogle_RPE1_Essential_OTGenePert_RetrievalPrior.yaml",
    },
    "retrieval_no_prior": {
        "adamson": REPO_ROOT / "configs/datasets/adamson/full_set/Adamson_OTGenePert_RetrievalNoPrior.yaml",
        "norman": REPO_ROOT / "configs/datasets/norman/full_set/Norman_OTGenePert_RetrievalNoPrior.yaml",
        "dixit": REPO_ROOT / "configs/datasets/dixit/full_set/Dixit_OTGenePert_RetrievalNoPrior.yaml",
        "replogle_k562_essential": REPO_ROOT / "configs/datasets/replogle_k562_essential/full_set/Replogle_K562_Essential_OTGenePert_RetrievalNoPrior.yaml",
        "replogle_rpe1_essential": REPO_ROOT / "configs/datasets/replogle_rpe1_essential/full_set/Replogle_RPE1_Essential_OTGenePert_RetrievalNoPrior.yaml",
    },
    "retrieval_only": {
        "adamson": REPO_ROOT / "configs/datasets/adamson/full_set/Adamson_OTGenePert_RetrievalOnly.yaml",
        "norman": REPO_ROOT / "configs/datasets/norman/full_set/Norman_OTGenePert_RetrievalOnly.yaml",
        "dixit": REPO_ROOT / "configs/datasets/dixit/full_set/Dixit_OTGenePert_RetrievalOnly.yaml",
        "replogle_k562_essential": REPO_ROOT / "configs/datasets/replogle_k562_essential/full_set/Replogle_K562_Essential_OTGenePert_RetrievalOnly.yaml",
        "replogle_rpe1_essential": REPO_ROOT / "configs/datasets/replogle_rpe1_essential/full_set/Replogle_RPE1_Essential_OTGenePert_RetrievalOnly.yaml",
    },
    "retrieval_composed_delta": {
        "adamson": REPO_ROOT / "configs/datasets/adamson/full_set/Adamson_OTGenePert_RetrievalComposedDelta.yaml",
        "norman": REPO_ROOT / "configs/datasets/norman/full_set/Norman_OTGenePert_RetrievalComposedDelta.yaml",
        "dixit": REPO_ROOT / "configs/datasets/dixit/full_set/Dixit_OTGenePert_RetrievalComposedDelta.yaml",
        "replogle_k562_essential": REPO_ROOT / "configs/datasets/replogle_k562_essential/full_set/Replogle_K562_Essential_OTGenePert_RetrievalComposedDelta.yaml",
        "replogle_rpe1_essential": REPO_ROOT / "configs/datasets/replogle_rpe1_essential/full_set/Replogle_RPE1_Essential_OTGenePert_RetrievalComposedDelta.yaml",
    },
    "retrieval_only_metric_pretrain_finetune": {
        "adamson": REPO_ROOT / "configs/datasets/adamson/full_set/Adamson_OTGenePert_RetrievalOnly_MetricPretrainFinetune.yaml",
        "norman": REPO_ROOT / "configs/datasets/norman/full_set/Norman_OTGenePert_RetrievalOnly_MetricPretrainFinetune.yaml",
        "dixit": REPO_ROOT / "configs/datasets/dixit/full_set/Dixit_OTGenePert_RetrievalOnly_MetricPretrainFinetune.yaml",
        "replogle_k562_essential": REPO_ROOT / "configs/datasets/replogle_k562_essential/full_set/Replogle_K562_Essential_OTGenePert_RetrievalOnly_MetricPretrainFinetune.yaml",
        "replogle_rpe1_essential": REPO_ROOT / "configs/datasets/replogle_rpe1_essential/full_set/Replogle_RPE1_Essential_OTGenePert_RetrievalOnly_MetricPretrainFinetune.yaml",
    },
    "retrieval_only_metric_pretrain_freeze": {
        "adamson": REPO_ROOT / "configs/datasets/adamson/full_set/Adamson_OTGenePert_RetrievalOnly_MetricPretrainFreeze.yaml",
        "norman": REPO_ROOT / "configs/datasets/norman/full_set/Norman_OTGenePert_RetrievalOnly_MetricPretrainFreeze.yaml",
        "dixit": REPO_ROOT / "configs/datasets/dixit/full_set/Dixit_OTGenePert_RetrievalOnly_MetricPretrainFreeze.yaml",
        "replogle_k562_essential": REPO_ROOT / "configs/datasets/replogle_k562_essential/full_set/Replogle_K562_Essential_OTGenePert_RetrievalOnly_MetricPretrainFreeze.yaml",
        "replogle_rpe1_essential": REPO_ROOT / "configs/datasets/replogle_rpe1_essential/full_set/Replogle_RPE1_Essential_OTGenePert_RetrievalOnly_MetricPretrainFreeze.yaml",
    },
    "retrieval_only_metric_pretrain_finetune_long": {
        "adamson": REPO_ROOT / "configs/datasets/adamson/full_set/Adamson_OTGenePert_RetrievalOnly_MetricPretrainFinetuneLong.yaml",
        "norman": REPO_ROOT / "configs/datasets/norman/full_set/Norman_OTGenePert_RetrievalOnly_MetricPretrainFinetuneLong.yaml",
        "dixit": REPO_ROOT / "configs/datasets/dixit/full_set/Dixit_OTGenePert_RetrievalOnly_MetricPretrainFinetuneLong.yaml",
        "replogle_k562_essential": REPO_ROOT / "configs/datasets/replogle_k562_essential/full_set/Replogle_K562_Essential_OTGenePert_RetrievalOnly_MetricPretrainFinetuneLong.yaml",
        "replogle_rpe1_essential": REPO_ROOT / "configs/datasets/replogle_rpe1_essential/full_set/Replogle_RPE1_Essential_OTGenePert_RetrievalOnly_MetricPretrainFinetuneLong.yaml",
    },
    "retrieval_only_metric_pretrain_freeze_long": {
        "adamson": REPO_ROOT / "configs/datasets/adamson/full_set/Adamson_OTGenePert_RetrievalOnly_MetricPretrainFreezeLong.yaml",
        "norman": REPO_ROOT / "configs/datasets/norman/full_set/Norman_OTGenePert_RetrievalOnly_MetricPretrainFreezeLong.yaml",
        "dixit": REPO_ROOT / "configs/datasets/dixit/full_set/Dixit_OTGenePert_RetrievalOnly_MetricPretrainFreezeLong.yaml",
        "replogle_k562_essential": REPO_ROOT / "configs/datasets/replogle_k562_essential/full_set/Replogle_K562_Essential_OTGenePert_RetrievalOnly_MetricPretrainFreezeLong.yaml",
        "replogle_rpe1_essential": REPO_ROOT / "configs/datasets/replogle_rpe1_essential/full_set/Replogle_RPE1_Essential_OTGenePert_RetrievalOnly_MetricPretrainFreezeLong.yaml",
    },
    "retrieval_uniform_fusion": {
        "adamson": REPO_ROOT / "configs/datasets/adamson/full_set/Adamson_OTGenePert_RetrievalUniformFusion.yaml",
        "norman": REPO_ROOT / "configs/datasets/norman/full_set/Norman_OTGenePert_RetrievalUniformFusion.yaml",
        "dixit": REPO_ROOT / "configs/datasets/dixit/full_set/Dixit_OTGenePert_RetrievalUniformFusion.yaml",
        "replogle_k562_essential": REPO_ROOT / "configs/datasets/replogle_k562_essential/full_set/Replogle_K562_Essential_OTGenePert_RetrievalUniformFusion.yaml",
        "replogle_rpe1_essential": REPO_ROOT / "configs/datasets/replogle_rpe1_essential/full_set/Replogle_RPE1_Essential_OTGenePert_RetrievalUniformFusion.yaml",
    },
    "retrieval_graph_mixed_prior": {
        "adamson": REPO_ROOT / "configs/datasets/adamson/Adamson_OTGenePert_RetrievalGraphMixedPrior.yaml",
        "norman": REPO_ROOT / "configs/datasets/norman/full_set/Norman_OTGenePert_RetrievalGraphMixedPrior.yaml",
        "dixit": REPO_ROOT / "configs/datasets/dixit/full_set/Dixit_OTGenePert_RetrievalGraphMixedPrior.yaml",
        "replogle_k562_essential": REPO_ROOT / "configs/datasets/replogle_k562_essential/full_set/Replogle_K562_Essential_OTGenePert_RetrievalGraphMixedPrior.yaml",
        "replogle_rpe1_essential": REPO_ROOT / "configs/datasets/replogle_rpe1_essential/full_set/Replogle_RPE1_Essential_OTGenePert_RetrievalGraphMixedPrior.yaml",
    },
}
MODEL_CONFIGS["retrieval_composed_delta_entmax"] = dict(
    MODEL_CONFIGS["retrieval_composed_delta"]
)
MODEL_CONFIGS["retrieval_composed_delta_entmax_retrieval_pretrain"] = dict(
    MODEL_CONFIGS["retrieval_composed_delta"]
)
MODEL_CONFIGS["retrieval_only_entmax_retrieval_pretrain_deweighted"] = dict(
    MODEL_CONFIGS["retrieval_only"]
)
MODEL_CONFIGS["retrieval_composed_delta_entmax_retrieval_pretrain_deweighted"] = dict(
    MODEL_CONFIGS["retrieval_composed_delta_entmax_retrieval_pretrain"]
)
MODEL_CONFIGS["retrieval_composed_od_rsr"] = dict(
    MODEL_CONFIGS["retrieval_composed_delta_entmax_retrieval_pretrain"]
)

DEWEIGHTED_TRAINING_OVERRIDES = {
    # Keep the direct leave-one-bank-item-out objective and final training
    # settings identical between E1 and E2. Coefficients are fixed for this
    # minimal pair; they are not a sweep.
    "ot_gene_pert_retrieval_pretrain_epochs": 100,
    "ot_gene_pert_retrieval_pretrain_lr": 0.001,
    "ot_gene_pert_retrieval_pretrain_mse_coeff": 1.0,
    "ot_gene_pert_retrieval_pretrain_cosine_coeff": 1.0,
    "ot_gene_pert_retrieval_pretrain_magnitude_coeff": 0.1,
    "ot_gene_pert_retrieval_pretrain_de_reconstruction_coeff": 1.0,
    "ot_gene_pert_retrieval_pretrain_de_delta_pearson_coeff": 0.18,
    "ot_gene_pert_final_de_reconstruction_coeff": 1.0,
    "ot_gene_pert_final_de_delta_pearson_coeff": 0.18,
    "ot_gene_pert_metric_pretrain_epochs": 0,
    "ot_gene_pert_freeze_metric_after_pretrain": True,
    "ot_gene_pert_pretrain_epochs": 20,
    "num_epochs": 100,
    "ot_gene_pert_early_stop_patience": 30,
}

MODEL_OVERRIDES: dict[str, dict[str, dict[str, Any]]] = {
    "retrieval_composed_delta_entmax": {
        "model": {
            "ot_gene_pert_model_type": "retrieval_composed_delta_entmax",
            "ot_gene_pert_hig2vec_path": str(
                REPO_ROOT / "gembeddings" / "hig2vec_human_1000dim.pth"
            ),
            "ot_gene_pert_retrieval_mode": "entmax",
            "ot_gene_pert_retrieval_topk": 0,
            "ot_gene_pert_retrieval_temperature": 0.2,
            "ot_gene_pert_retrieval_alpha": 1.5,
            "ot_gene_pert_learn_retrieval_alpha": False,
            "ot_gene_pert_retrieval_alpha_min": 1.1,
            "ot_gene_pert_retrieval_alpha_max": 2.0,
            "ot_gene_pert_entmax_bisection_iterations": 50,
        },
        "training": {
            "ot_gene_pert_metric_pretrain_epochs": 20,
            "ot_gene_pert_metric_pretrain_lr": 0.001,
            "ot_gene_pert_metric_pretrain_ranking_coeff": 0.25,
            "ot_gene_pert_metric_pretrain_ranking_margin": 0.05,
            "ot_gene_pert_metric_pretrain_ranking_topk": 5,
            "ot_gene_pert_freeze_metric_after_pretrain": False,
        },
    },
    "retrieval_composed_delta_entmax_retrieval_pretrain": {
        "model": {
            "ot_gene_pert_model_type": "retrieval_composed_delta_entmax",
            "ot_gene_pert_hig2vec_path": str(
                REPO_ROOT / "gembeddings" / "hig2vec_human_1000dim.pth"
            ),
            "ot_gene_pert_retrieval_mode": "entmax",
            "ot_gene_pert_retrieval_topk": 0,
            "ot_gene_pert_retrieval_temperature": 0.2,
            "ot_gene_pert_retrieval_alpha": 1.5,
            "ot_gene_pert_learn_retrieval_alpha": False,
            "ot_gene_pert_retrieval_alpha_min": 1.1,
            "ot_gene_pert_retrieval_alpha_max": 2.0,
            "ot_gene_pert_entmax_bisection_iterations": 50,
        },
        "training": {
            # Direct leave-one-bank-item-out retrieval pretraining. The older
            # Gram-matrix metric pretraining is disabled for this comparison.
            "ot_gene_pert_retrieval_pretrain_epochs": 100,
            "ot_gene_pert_retrieval_pretrain_lr": 0.001,
            "ot_gene_pert_retrieval_pretrain_mse_coeff": 1.0,
            "ot_gene_pert_retrieval_pretrain_cosine_coeff": 1.0,
            "ot_gene_pert_retrieval_pretrain_magnitude_coeff": 0.1,
            "ot_gene_pert_metric_pretrain_epochs": 0,
            "ot_gene_pert_freeze_metric_after_pretrain": True,
            "ot_gene_pert_pretrain_epochs": 20,
            "num_epochs": 100,
            "ot_gene_pert_early_stop_patience": 30,
        },
    },
    "retrieval_only_entmax_retrieval_pretrain_deweighted": {
        "model": {
            "ot_gene_pert_model_type": "retrieval_only_delta",
            "ot_gene_pert_hig2vec_path": str(
                REPO_ROOT / "gembeddings" / "hig2vec_human_1000dim.pth"
            ),
            "ot_gene_pert_retrieval_mode": "entmax",
            "ot_gene_pert_retrieval_topk": 0,
            "ot_gene_pert_retrieval_temperature": 0.2,
            "ot_gene_pert_retrieval_alpha": 1.5,
            "ot_gene_pert_learn_retrieval_alpha": False,
            "ot_gene_pert_retrieval_alpha_min": 1.1,
            "ot_gene_pert_retrieval_alpha_max": 2.0,
            "ot_gene_pert_entmax_bisection_iterations": 50,
        },
        "training": dict(DEWEIGHTED_TRAINING_OVERRIDES),
    },
    "retrieval_composed_delta_entmax_retrieval_pretrain_deweighted": {
        "model": {
            "ot_gene_pert_model_type": "retrieval_composed_delta_entmax",
            "ot_gene_pert_hig2vec_path": str(
                REPO_ROOT / "gembeddings" / "hig2vec_human_1000dim.pth"
            ),
            "ot_gene_pert_retrieval_mode": "entmax",
            "ot_gene_pert_retrieval_topk": 0,
            "ot_gene_pert_retrieval_temperature": 0.2,
            "ot_gene_pert_retrieval_alpha": 1.5,
            "ot_gene_pert_learn_retrieval_alpha": False,
            "ot_gene_pert_retrieval_alpha_min": 1.1,
            "ot_gene_pert_retrieval_alpha_max": 2.0,
            "ot_gene_pert_entmax_bisection_iterations": 50,
        },
        "training": dict(DEWEIGHTED_TRAINING_OVERRIDES),
    },
    "retrieval_composed_od_rsr": {
        "model": {
            "ot_gene_pert_model_type": "retrieval_composed_od_rsr",
            "ot_gene_pert_hig2vec_path": str(
                REPO_ROOT / "gembeddings" / "hig2vec_human_1000dim.pth"
            ),
            "ot_gene_pert_retrieval_mode": "entmax",
            "ot_gene_pert_retrieval_topk": 0,
            "ot_gene_pert_retrieval_temperature": 0.2,
            "ot_gene_pert_retrieval_alpha": 1.5,
            "ot_gene_pert_learn_retrieval_alpha": False,
            "ot_gene_pert_retrieval_alpha_min": 1.1,
            "ot_gene_pert_retrieval_alpha_max": 2.0,
            "ot_gene_pert_entmax_bisection_iterations": 50,
            "ot_gene_pert_od_rsr_candidate_topk_per_source": 16,
            "ot_gene_pert_od_rsr_candidate_pool_size": 64,
            "ot_gene_pert_od_rsr_max_selected": 8,
            "ot_gene_pert_od_rsr_key_dim": 128,
            "ot_gene_pert_od_rsr_response_dim": 64,
        },
        "training": {
            "ot_gene_pert_retrieval_pretrain_epochs": 0,
            "ot_gene_pert_metric_pretrain_epochs": 0,
            "ot_gene_pert_od_rsr_pretrain_epochs": 50,
            "ot_gene_pert_od_rsr_pretrain_lr": 0.001,
            "ot_gene_pert_od_rsr_pretrain_temperature": 1.0,
            "ot_gene_pert_od_rsr_final_loss_coeff": 1.0,
            "ot_gene_pert_od_rsr_oracle_lambda_k": 0.01,
            "ot_gene_pert_od_rsr_oracle_huber_weight": 1.0,
            "ot_gene_pert_od_rsr_oracle_correlation_weight": 1.0,
            "ot_gene_pert_od_rsr_oracle_magnitude_weight": 0.1,
            "ot_gene_pert_od_rsr_oracle_fit_iterations": 20,
            "ot_gene_pert_freeze_metric_after_pretrain": False,
        },
    },
}


def apply_model_overrides(config: dict[str, Any], model_name: str) -> dict[str, Any]:
    for section, values in MODEL_OVERRIDES.get(model_name, {}).items():
        config.setdefault(section, {}).update(values)
    return config


MODEL_CHOICES = list(MODEL_CONFIGS.keys())
DEFAULT_MODEL_CHOICES = [
    model_name for model_name in MODEL_CHOICES if model_name != "retrieval_composed_od_rsr"
]


@dataclass
class Task:
    dataset: str
    model: str
    fold: int
    config_path: Path
    run_output_dir: Path

    @property
    def key(self) -> str:
        return f"{self.dataset}:{self.model}:fold{self.fold}"

    @property
    def metrics_path(self) -> Path:
        return self.run_output_dir / "ot_gene_pert_metrics.json"


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def append_log(path: Path, message: str) -> None:
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(path, "a") as handle:
        handle.write(f"[{timestamp}] {message}\n")


def write_json_file(path: Path, payload: Any) -> None:
    with open(path, "w") as handle:
        json.dump(payload, handle, indent=2)


def write_status_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if fieldnames:
            writer.writeheader()
            writer.writerows(rows)


def task_status_row(task: Task, status: str, **extra: Any) -> dict[str, Any]:
    row = {
        "dataset": task.dataset,
        "model": task.model,
        "fold": task.fold,
        "status": status,
        "config_path": str(task.config_path),
        "run_output_dir": str(task.run_output_dir),
        "metrics_path": str(task.metrics_path),
    }
    row.update(extra)
    return row


def task_env(gpu_id: int) -> dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["WANDB_MODE"] = "disabled"
    env["WANDB_DISABLED"] = "true"
    env["PYTHONUNBUFFERED"] = "1"
    return env


def terminate_process_group(process: subprocess.Popen[str]) -> None:
    try:
        os.killpg(os.getpgid(process.pid), signal.SIGTERM)
    except ProcessLookupError:
        return
    time.sleep(3)
    if process.poll() is None:
        try:
            os.killpg(os.getpgid(process.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass


def prepare_tasks(*, run_name: str, datasets: list[str], models: list[str], n_folds: int) -> tuple[Path, list[Task]]:
    rerun_root = BASE_RERUN_ROOT / run_name
    tasks: list[Task] = []
    for dataset_name in datasets:
        spec = DATASET_SPECS[dataset_name]
        for fold_idx in range(n_folds):
            source_split = SOURCE_SPLIT_ROOT / dataset_name / f"fold_{fold_idx}.json"
            if not source_split.exists():
                raise FileNotFoundError(f"Missing split file: {source_split}")
            split_payload = read_json(source_split)
            split_path = rerun_root / "splits" / dataset_name / f"fold_{fold_idx}.json"
            write_json(split_path, split_payload)
            for model_name in models:
                template_path = MODEL_CONFIGS[model_name][dataset_name]
                config_path = rerun_root / "generated_configs" / dataset_name / model_name / f"fold_{fold_idx}.yaml"
                run_output_dir = rerun_root / "runs" / dataset_name / model_name / f"fold_{fold_idx}"
                config = prepare_config(
                    template_path=template_path,
                    output_path=config_path,
                    split_json_path=split_path,
                    output_dir=run_output_dir,
                    run_name=f"{dataset_name}_{model_name}_fold_{fold_idx}",
                    filter_single_gene_only=spec.filter_single_gene_only,
                )
                apply_model_overrides(config, model_name)
                dump_yaml(config_path, config)
                tasks.append(
                    Task(
                        dataset=dataset_name,
                        model=model_name,
                        fold=fold_idx,
                        config_path=config_path,
                        run_output_dir=run_output_dir,
                    )
                )
    return rerun_root, tasks


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run fivefold retrieval-prior ablations on the fixed benchmark splits."
    )
    parser.add_argument("--run-name", required=True, help="Output folder name under benchmark_runs/fivefold_retrieval_prior_ablations/")
    parser.add_argument("--python-exe", default=str(DEFAULT_PYTHON))
    parser.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS, choices=sorted(DEFAULT_DATASETS))
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODEL_CHOICES, choices=MODEL_CHOICES)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--gpu-ids", nargs="+", type=int, default=[0, 1, 2, 3])
    parser.add_argument("--max-concurrent", type=int, default=4)
    parser.add_argument("--per-task-timeout-hours", type=float, default=5.0)
    parser.add_argument("--poll-seconds", type=int, default=30)
    parser.add_argument("--collect", action="store_true", help="Run the ablation collector/plotter after the tasks finish.")
    args = parser.parse_args()

    datasets = list(dict.fromkeys(args.datasets))
    models = list(dict.fromkeys(args.models))
    python_exe = Path(args.python_exe)
    rerun_root, tasks = prepare_tasks(run_name=args.run_name, datasets=datasets, models=models, n_folds=args.n_folds)

    state_dir = rerun_root / "node_local_orchestrator"
    log_dir = state_dir / "task_logs"
    ensure_dir(log_dir)
    orchestrator_log = state_dir / "orchestrator.log"
    state_json = state_dir / "state.json"
    status_csv = state_dir / "task_status.csv"

    pending = [task for task in tasks if not task.metrics_path.exists()]
    completed_rows = [task_status_row(task, "already_completed") for task in tasks if task.metrics_path.exists()]
    failed_rows: list[dict[str, Any]] = []
    active: list[dict[str, Any]] = []
    active_processes: dict[str, subprocess.Popen[str]] = {}

    append_log(
        orchestrator_log,
        f"Starting retrieval-prior ablations with {len(pending)} pending tasks; datasets={datasets}; models={models}; gpu_ids={args.gpu_ids}; max_concurrent={args.max_concurrent}",
    )

    def persist_state() -> None:
        payload = {
            "pending": [task.key for task in pending],
            "active": active,
            "completed": completed_rows,
            "failed": failed_rows,
        }
        write_json_file(state_json, payload)
        write_status_csv(
            status_csv,
            completed_rows
            + failed_rows
            + [
                task_status_row(
                    Task(
                        dataset=str(item["dataset"]),
                        model=str(item["model"]),
                        fold=int(item["fold"]),
                        config_path=Path(item["config_path"]),
                        run_output_dir=Path(item["run_output_dir"]),
                    ),
                    "running",
                    gpu_id=item["gpu_id"],
                    pid=item["pid"],
                    elapsed_minutes=round((time.time() - item["start_time"]) / 60.0, 2),
                    log_path=item["log_path"],
                )
                for item in active
            ]
            + [task_status_row(task, "pending") for task in pending],
        )

    while pending or active:
        for item in list(active):
            proc = active_processes[item["task_key"]]
            runtime_hours = (time.time() - item["start_time"]) / 3600.0
            if runtime_hours > args.per_task_timeout_hours and proc.poll() is None:
                append_log(orchestrator_log, f"Timeout for {item['task_key']} after {runtime_hours:.2f}h on GPU {item['gpu_id']}")
                terminate_process_group(proc)
            returncode = proc.poll()
            if returncode is None:
                continue
            active.remove(item)
            task = Task(
                dataset=str(item["dataset"]),
                model=str(item["model"]),
                fold=int(item["fold"]),
                config_path=Path(item["config_path"]),
                run_output_dir=Path(item["run_output_dir"]),
            )
            if returncode == 0 and task.metrics_path.exists():
                completed_rows.append(
                    task_status_row(
                        task,
                        "completed",
                        gpu_id=item["gpu_id"],
                        returncode=returncode,
                        log_path=item["log_path"],
                    )
                )
                append_log(orchestrator_log, f"Completed {task.key} on GPU {item['gpu_id']}")
            else:
                failed_rows.append(
                    task_status_row(
                        task,
                        "failed",
                        gpu_id=item["gpu_id"],
                        returncode=returncode,
                        log_path=item["log_path"],
                    )
                )
                append_log(orchestrator_log, f"Failed {task.key} on GPU {item['gpu_id']} with returncode={returncode}")
            del active_processes[item["task_key"]]

        free_gpus = [gpu for gpu in args.gpu_ids if gpu not in {item["gpu_id"] for item in active}]
        while pending and free_gpus and len(active) < min(args.max_concurrent, len(args.gpu_ids)):
            task = pending.pop(0)
            gpu_id = free_gpus.pop(0)
            log_path = log_dir / f"{task.dataset}_{task.model}_fold_{task.fold}.log"
            handle = open(log_path, "w")
            cmd = [str(python_exe), "-u", "main.py", "--config_path", str(task.config_path)]
            proc = subprocess.Popen(
                cmd,
                cwd=REPO_ROOT,
                stdout=handle,
                stderr=subprocess.STDOUT,
                text=True,
                env=task_env(gpu_id),
                preexec_fn=os.setsid,
            )
            active_item = {
                "task_key": task.key,
                "dataset": task.dataset,
                "model": task.model,
                "fold": task.fold,
                "config_path": str(task.config_path),
                "run_output_dir": str(task.run_output_dir),
                "gpu_id": gpu_id,
                "pid": proc.pid,
                "log_path": str(log_path),
                "start_time": time.time(),
            }
            active.append(active_item)
            active_processes[task.key] = proc
            append_log(orchestrator_log, f"Started {task.key} on GPU {gpu_id}")

        persist_state()
        if pending or active:
            time.sleep(args.poll_seconds)

    append_log(
        orchestrator_log,
        f"Finished retrieval-prior ablations; completed={len(completed_rows)} failed={len(failed_rows)}",
    )
    persist_state()

    if args.collect:
        report_root = rerun_root / "reports"
        collect_cmd = [
            str(python_exe),
            str(COLLECTOR),
            "--output-root",
            str(rerun_root),
            "--report-root",
            str(report_root),
            "--datasets",
            *datasets,
            "--models",
            *models,
            "--n-folds",
            str(args.n_folds),
        ]
        append_log(orchestrator_log, f"Running collector: {' '.join(collect_cmd)}")
        collect_rc = subprocess.run(collect_cmd, cwd=REPO_ROOT).returncode
        if collect_rc != 0:
            append_log(orchestrator_log, f"Collector failed with returncode={collect_rc}")
            sys.exit(collect_rc)

    if failed_rows:
        sys.exit(1)


if __name__ == "__main__":
    main()
