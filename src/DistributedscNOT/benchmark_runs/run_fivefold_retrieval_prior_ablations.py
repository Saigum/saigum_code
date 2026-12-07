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
    load_yaml,
    prepare_config,
    read_json,
    write_json,
)


SOURCE_SPLIT_ROOT = REPO_ROOT / "benchmark_runs" / "retrieval_otgenepert_task_benchmark" / "splits"
BASE_RERUN_ROOT = REPO_ROOT / "benchmark_runs" / "fivefold_retrieval_prior_ablations"
SIGNED_V2_ROOT = REPO_ROOT / "benchmark_runs" / "signed_retrieval_v2"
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
MODEL_CONFIGS["retrieval_composed_delta_entmax_retrieval_pretrain_deweighted_v2"] = dict(
    MODEL_CONFIGS["retrieval_composed_delta_entmax_retrieval_pretrain_deweighted"]
)
MODEL_CONFIGS["retrieval_composed_delta_entmax_confidence_gain_v2"] = dict(
    MODEL_CONFIGS["retrieval_composed_delta_entmax_retrieval_pretrain_deweighted_v2"]
)
MODEL_CONFIGS["retrieval_composed_delta_entmax_stage_a_v2"] = dict(
    MODEL_CONFIGS["retrieval_composed_delta_entmax_retrieval_pretrain_deweighted_v2"]
)
MODEL_CONFIGS["retrieval_composed_delta_entmax_stage_b_v2"] = dict(
    MODEL_CONFIGS["retrieval_composed_delta_entmax_retrieval_pretrain_deweighted_v2"]
)
MODEL_CONFIGS["retrieval_composed_delta_entmax_signed_residual_v2"] = dict(
    MODEL_CONFIGS["retrieval_composed_delta_entmax_retrieval_pretrain_deweighted_v2"]
)
MODEL_CONFIGS["retrieval_composed_delta_entmax_signed_residual_oracle_v2"] = dict(
    MODEL_CONFIGS["retrieval_composed_delta_entmax_retrieval_pretrain_deweighted_v2"]
)
# S3: negative-branch rank-consistency pretraining (root-cause fix for S1/S2's
# rank-1 support collapse, agent a98c7a7c128e7e440, 2026-09-25). See the S3
# MODEL_OVERRIDES block below for the full design rationale.
for _s3_name in (
    "retrieval_composed_delta_entmax_signed_residual_rank_v3",
    "retrieval_composed_delta_entmax_signed_residual_rank_v3_alpha12",
    "retrieval_composed_delta_entmax_signed_residual_rank_v3_noguard",
):
    MODEL_CONFIGS[_s3_name] = dict(
        MODEL_CONFIGS["retrieval_composed_delta_entmax_retrieval_pretrain_deweighted_v2"]
    )
# Signed variants reuse the controlled composed Entmax dataset templates.
for _signed_model_name in (
    "retrieval_composed_delta_entmax_signed_split_deweighted",
    "retrieval_composed_delta_entmax_dual_positive_deweighted",
    "retrieval_composed_delta_entmax_dual_signed_deweighted",
    "retrieval_composed_delta_entmax_dual_signed_overlap_deweighted",
):
    MODEL_CONFIGS[_signed_model_name] = dict(
        MODEL_CONFIGS["retrieval_composed_delta_entmax_retrieval_pretrain_deweighted"]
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

# Corrected v2 family.  C0 is the same composed Entmax architecture/objective
# as E2, rebuilt with the training-only DE masks and multi-gene bank keys.
_V2_COMMON_MODEL = {
    "ot_gene_pert_model_type": "retrieval_composed_delta_entmax",
    "ot_gene_pert_hig2vec_path": str(REPO_ROOT / "gembeddings" / "hig2vec_human_1000dim.pth"),
    "ot_gene_pert_retrieval_mode": "entmax",
    "ot_gene_pert_retrieval_topk": 0,
    "ot_gene_pert_retrieval_temperature": 0.2,
    "ot_gene_pert_retrieval_alpha": 1.5,
    "ot_gene_pert_learn_retrieval_alpha": False,
    "ot_gene_pert_retrieval_alpha_min": 1.1,
    "ot_gene_pert_retrieval_alpha_max": 2.0,
    "ot_gene_pert_entmax_bisection_iterations": 50,
}
_V2_COMMON_TRAINING = dict(DEWEIGHTED_TRAINING_OVERRIDES)
_V2_COMMON_TRAINING.update(
    {
        "ot_gene_pert_retrieval_pretrain_epochs": 50,
        "ot_gene_pert_early_stop_patience": 10,
        "num_epochs": 50,
        "ot_gene_pert_early_stop_patience": 10,
        # Final-training base/refiner and retrieval-scale group.
        "lr_transport": 1e-4,
    }
)
MODEL_OVERRIDES["retrieval_composed_delta_entmax_retrieval_pretrain_deweighted_v2"] = {
    "model": {**_V2_COMMON_MODEL, "ot_gene_pert_signed_retrieval_mode": "none"},
    "training": dict(_V2_COMMON_TRAINING),
}
# C0 plus the opt-in retrieval-confidence amplitude gain: identical to C0 in
# every other setting, isolating the gain's effect.
MODEL_OVERRIDES["retrieval_composed_delta_entmax_confidence_gain_v2"] = {
    "model": {
        **_V2_COMMON_MODEL,
        "ot_gene_pert_signed_retrieval_mode": "none",
        "ot_gene_pert_retrieval_confidence_gain_enabled": True,
        "ot_gene_pert_retrieval_confidence_gain_min": 0.5,
        "ot_gene_pert_retrieval_confidence_gain_max": 1.5,
    },
    "training": dict(_V2_COMMON_TRAINING),
}
# Stage A alone: identical to C0, plus the train-only response-program
# decomposition (diagnostic only -- it does not change retrieval behavior by
# itself, only what gets logged/available to Stage B).
MODEL_OVERRIDES["retrieval_composed_delta_entmax_stage_a_v2"] = {
    "model": {
        **_V2_COMMON_MODEL,
        "ot_gene_pert_signed_retrieval_mode": "none",
        "ot_gene_pert_use_response_program_decomposition": True,
    },
    "training": dict(_V2_COMMON_TRAINING),
}
# Stage B: Stage A's decomposition plus the rank-consistency retrieval
# pretraining loss, isolating the effect of training the scorer against
# program-coefficient similarity instead of only reconstruction error.
_stage_b_training = dict(_V2_COMMON_TRAINING)
_stage_b_training["ot_gene_pert_retrieval_pretrain_rank_consistency_coeff"] = 0.1
MODEL_OVERRIDES["retrieval_composed_delta_entmax_stage_b_v2"] = {
    "model": {
        **_V2_COMMON_MODEL,
        "ot_gene_pert_signed_retrieval_mode": "none",
        "ot_gene_pert_use_response_program_decomposition": True,
    },
    "training": _stage_b_training,
}

# Stage B rank-consistency-coefficient sweep (num_pairs held at the Stage B
# default of 64). coeff=0.1 is the existing Stage B screening default, never
# tuned for Adamson/K562/RPE1; these bracket it on a roughly geometric scale
# (half, 2x, 5x) to see whether the ranking loss is under- or over-weighted
# relative to the reconstruction losses (mse/cosine/de_reconstruction each at
# coeff=1.0) it shares the retrieval-pretrain loss sum with. Norman is
# intentionally excluded -- out of scope per TXPERTAGENTSCOMPARISON.md's
# canonical-overlap contamination finding.
for _rc_suffix, _rc_value in (("_rc005", 0.05), ("_rc02", 0.2), ("_rc05", 0.5)):
    _rc_name = f"retrieval_composed_delta_entmax_stage_b_v2{_rc_suffix}"
    MODEL_CONFIGS[_rc_name] = dict(
        MODEL_CONFIGS["retrieval_composed_delta_entmax_retrieval_pretrain_deweighted_v2"]
    )
    _rc_training = dict(_V2_COMMON_TRAINING)
    _rc_training["ot_gene_pert_retrieval_pretrain_rank_consistency_coeff"] = _rc_value
    MODEL_OVERRIDES[_rc_name] = {
        "model": {
            **_V2_COMMON_MODEL,
            "ot_gene_pert_signed_retrieval_mode": "none",
            "ot_gene_pert_use_response_program_decomposition": True,
        },
        "training": _rc_training,
    }

# Stage B pair-count sweep (rank_consistency_coeff held at the Stage B
# default of 0.1 -- TODO: once the coefficient sweep above picks a winner,
# re-point this at that value instead of the untuned 0.1 default; 0.1 is used
# here only because it is the existing baseline, not a guess at the eventual
# optimum). num_pairs=64 samples a tiny fraction of the ~600k-1.2M possible
# donor pairs in the K562/RPE1 train-only banks per pretraining episode;
# raising it only adds cheap indexing/arithmetic on the already-computed
# full-bank similarity scores (no extra forward passes), so it mainly trades
# a little wall-clock for a lower-variance ranking gradient.
for _np_suffix, _np_value in (("_np128", 128), ("_np256", 256)):
    _np_name = f"retrieval_composed_delta_entmax_stage_b_v2{_np_suffix}"
    MODEL_CONFIGS[_np_name] = dict(
        MODEL_CONFIGS["retrieval_composed_delta_entmax_retrieval_pretrain_deweighted_v2"]
    )
    _np_training = dict(_V2_COMMON_TRAINING)
    _np_training["ot_gene_pert_retrieval_pretrain_rank_consistency_coeff"] = 0.1
    _np_training["ot_gene_pert_retrieval_pretrain_rank_consistency_num_pairs"] = _np_value
    MODEL_OVERRIDES[_np_name] = {
        "model": {
            **_V2_COMMON_MODEL,
            "ot_gene_pert_signed_retrieval_mode": "none",
            "ot_gene_pert_use_response_program_decomposition": True,
        },
        "training": _np_training,
    }

# Cheap-screen variants of the five sweep points above: same retrieval-
# pretraining hyperparameters, but num_epochs=0 skips final training (the
# post-pretrain state is returned untouched -- see train_ot_gene_pert_model's
# best_model_state/history handling for max_epochs=0), run_test=False skips
# test-set evaluation entirely (main.py's `if not RUN_TEST` early-return
# path), and ot_gene_pert_retrieval_pretrain_only_eval=True scores the raw
# retrieval prior against the VALIDATION split right after retrieval
# pretraining (never test), logged under retrieval_pretrain_only_val_* in
# ot_gene_pert_metrics.json. metric_pretrain is already a no-op for this v2
# family (epochs=0 in DEWEIGHTED_TRAINING_OVERRIDES), so this screens each
# grid point for roughly the cost of retrieval pretraining alone.
for _screen_suffix in ("_rc005", "_rc02", "_rc05", "_np128", "_np256"):
    _base_name = f"retrieval_composed_delta_entmax_stage_b_v2{_screen_suffix}"
    _screen_name = f"{_base_name}_screen"
    MODEL_CONFIGS[_screen_name] = dict(MODEL_CONFIGS[_base_name])
    _screen_training = dict(MODEL_OVERRIDES[_base_name]["training"])
    _screen_training.update(
        {
            "num_epochs": 0,
            "run_test": False,
            "ot_gene_pert_retrieval_pretrain_only_eval": True,
        }
    )
    MODEL_OVERRIDES[_screen_name] = {
        "model": dict(MODEL_OVERRIDES[_base_name]["model"]),
        "training": _screen_training,
    }

# Baseline screen point (coeff=0.1, num_pairs=64 -- the existing untuned
# Stage B defaults), scored the same cheap pretrain-only-eval way as the five
# sweep points above, so the sweep has a directly comparable reference row.
MODEL_CONFIGS["retrieval_composed_delta_entmax_stage_b_v2_screen"] = dict(
    MODEL_CONFIGS["retrieval_composed_delta_entmax_stage_b_v2"]
)
_baseline_screen_training = dict(MODEL_OVERRIDES["retrieval_composed_delta_entmax_stage_b_v2"]["training"])
_baseline_screen_training.update(
    {
        "num_epochs": 0,
        "run_test": False,
        "ot_gene_pert_retrieval_pretrain_only_eval": True,
    }
)
MODEL_OVERRIDES["retrieval_composed_delta_entmax_stage_b_v2_screen"] = {
    "model": dict(MODEL_OVERRIDES["retrieval_composed_delta_entmax_stage_b_v2"]["model"]),
    "training": _baseline_screen_training,
}

for _v2_name, _v2_mode, _oracle_dist, _oracle_ratio in (
    ("retrieval_composed_delta_entmax_signed_residual_v2", "residual_dual_signed", 0.0, 0.0),
    ("retrieval_composed_delta_entmax_signed_residual_oracle_v2", "residual_dual_signed", 1.0, 0.1),
):
    _v2_training = dict(_V2_COMMON_TRAINING)
    _v2_training.update(
        {
            "ot_gene_pert_signed_oracle_distribution_coeff": _oracle_dist,
            "ot_gene_pert_signed_oracle_ratio_coeff": _oracle_ratio,
        }
    )
    MODEL_OVERRIDES[_v2_name] = {
        "model": {
            **_V2_COMMON_MODEL,
            "ot_gene_pert_signed_retrieval_mode": _v2_mode,
            "ot_gene_pert_signed_negative_ratio_max": 1.0,
            "ot_gene_pert_signed_negative_ratio_init": 1e-3,
            "ot_gene_pert_signed_response_dim": 64,
            "ot_gene_pert_freeze_positive_retrieval": True,
        },
        "training": _v2_training,
    }

# S3: negative-branch rank-consistency pretraining, per the root-cause
# investigation (agent a98c7a7c128e7e440) of why S1/S2 failed to realize the
# signed/cancellation headroom that delta_bank_representability and
# delta_coefficient_direction_analysis show is real on K562/RPE1. That
# investigation found the negative Entmax branch collapsed to a single
# hard-selected donor (support size 1) for ~100% of ~2800 evaluated queries
# across every S1/S2 fold/dataset, while the signed-ridge oracle needs
# 26-39 donors -- an architectural sparsity/support-breadth mismatch, not a
# tuning issue. S3 addresses this with:
#   (1) a new leave-one-bank-item-out pretraining phase for the negative
#       branch (_pretrain_signed_negative_prior) reusing Stage B's exact
#       pairwise rank-consistency loss, but referenced against leave-one-out
#       signed-ridge coefficients (not PCA-coefficient cosine similarity,
#       which is provably the wrong quantity here -- see that function's
#       docstring in finnish_model.py);
#   (2) a negative-branch Entmax alpha/temperature decoupled from the
#       positive branch's 1.5/0.2, set dense (alpha~1.0, temperature~1.0)
#       rather than merely softened, since the oracle needs broad (26-39 of
#       62-87 donor) support, not mild desparsification;
#   (3) a small anti-collapse entropy regularizer during final training as a
#       safety net;
#   (4) S2's oracle CE/Huber losses kept as guardrails at ~0.1x S2's
#       coefficients (distribution 1.0->0.1, ratio 0.1->0.01) rather than
#       removed outright.
# The negative_ratio magnitude gate is deliberately left unchanged (untouched
# ratio_target regression) -- per design discussion, response-featurizing or
# re-supervising that gate risks the same "regress to an unstable
# multivariate ridge quantity" failure S2 already exhibits (correlation 0.109
# K562, -0.003 RPE1), and should only be revisited after measuring how much
# the ratio problem resolves once support-size collapse alone is fixed.
_s3_common_training = dict(_V2_COMMON_TRAINING)
_s3_common_training.update(
    {
        "ot_gene_pert_signed_oracle_distribution_coeff": 0.1,
        "ot_gene_pert_signed_oracle_ratio_coeff": 0.01,
        "ot_gene_pert_signed_negative_pretrain_epochs": 50,
        "ot_gene_pert_signed_negative_pretrain_lr": 1e-3,
        "ot_gene_pert_signed_negative_pretrain_rank_consistency_coeff": 1.0,
        "ot_gene_pert_signed_negative_pretrain_rank_consistency_num_pairs": 64,
        "ot_gene_pert_signed_negative_entropy_coeff": 0.01,
    }
)
_s3_common_model = {
    **_V2_COMMON_MODEL,
    "ot_gene_pert_signed_retrieval_mode": "residual_dual_signed",
    "ot_gene_pert_signed_negative_ratio_max": 1.0,
    "ot_gene_pert_signed_negative_ratio_init": 1e-3,
    "ot_gene_pert_signed_response_dim": 64,
    "ot_gene_pert_freeze_positive_retrieval": True,
    "ot_gene_pert_signed_negative_retrieval_temperature": 1.0,
}
# Main S3: negative branch made dense (alpha~1.0) rather than merely softer.
MODEL_OVERRIDES["retrieval_composed_delta_entmax_signed_residual_rank_v3"] = {
    "model": {**_s3_common_model, "ot_gene_pert_signed_negative_retrieval_alpha": 1.0001},
    "training": dict(_s3_common_training),
}
# Ablation A: how much the aggressiveness of the alpha reduction matters --
# a milder desparsification (1.2) instead of ~softmax (1.0).
MODEL_OVERRIDES["retrieval_composed_delta_entmax_signed_residual_rank_v3_alpha12"] = {
    "model": {**_s3_common_model, "ot_gene_pert_signed_negative_retrieval_alpha": 1.2},
    "training": dict(_s3_common_training),
}
# Ablation B: pure ranking-loss-driven negative branch, no oracle CE/Huber
# guardrail at all -- tests whether keeping the demoted guardrail helps,
# hurts, or does nothing once the rank-consistency pretraining phase exists.
_s3_noguard_training = dict(_s3_common_training)
_s3_noguard_training.update(
    {
        "ot_gene_pert_signed_oracle_distribution_coeff": 0.0,
        "ot_gene_pert_signed_oracle_ratio_coeff": 0.0,
    }
)
MODEL_OVERRIDES["retrieval_composed_delta_entmax_signed_residual_rank_v3_noguard"] = {
    "model": {**_s3_common_model, "ot_gene_pert_signed_negative_retrieval_alpha": 1.0001},
    "training": _s3_noguard_training,
}

# Signed retrieval is a controlled diagnostic family.  Keep alpha,
# temperature, embeddings, splits, pretraining, and final-training settings
# identical to E2; only the relation mode (and optional overlap coefficient)
# changes.  ``dual_positive`` is the capacity control for ``dual_signed``.
_SIGNED_MODEL_MODES = {
    "retrieval_composed_delta_entmax_signed_split_deweighted": "score_split",
    "retrieval_composed_delta_entmax_dual_positive_deweighted": "dual_positive",
    "retrieval_composed_delta_entmax_dual_signed_deweighted": "dual_signed",
    "retrieval_composed_delta_entmax_dual_signed_overlap_deweighted": "dual_signed",
}
for _signed_model_name, _signed_mode in _SIGNED_MODEL_MODES.items():
    _signed_training = dict(DEWEIGHTED_TRAINING_OVERRIDES)
    _signed_training["ot_gene_pert_signed_overlap_coeff"] = (
        0.05 if _signed_model_name.endswith("_overlap_deweighted") else 0.0
    )
    MODEL_OVERRIDES[_signed_model_name] = {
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
            "ot_gene_pert_signed_retrieval_mode": _signed_mode,
            "ot_gene_pert_signed_negative_ratio_max": 2.0,
            "ot_gene_pert_signed_negative_ratio_init": 0.05,
            "ot_gene_pert_signed_head_dim": 64,
        },
        "training": _signed_training,
    }


def apply_model_overrides(config: dict[str, Any], model_name: str) -> dict[str, Any]:
    for section, values in MODEL_OVERRIDES.get(model_name, {}).items():
        config.setdefault(section, {}).update(values)
    return config


MODEL_CHOICES = list(MODEL_CONFIGS.keys())
SIGNED_V2_MODELS = {
    "retrieval_composed_delta_entmax_signed_residual_v2",
    "retrieval_composed_delta_entmax_signed_residual_oracle_v2",
}
SIGNED_V2_C0_MODEL = "retrieval_composed_delta_entmax_retrieval_pretrain_deweighted_v2"
# S3 reuses the C0 checkpoints already trained for the S1/S2 sweep instead of
# retraining C0 under a fresh run root -- these are read-only inputs, never
# written to. See build_signed_retrieval_oracle_cache/S3 MODEL_OVERRIDES for
# rationale. Verified present on disk for adamson/replogle_k562_essential/
# replogle_rpe1_essential x fold_{0..4} before this run was submitted.
S3_SIGNED_MODELS = {
    "retrieval_composed_delta_entmax_signed_residual_rank_v3",
    "retrieval_composed_delta_entmax_signed_residual_rank_v3_alpha12",
    "retrieval_composed_delta_entmax_signed_residual_rank_v3_noguard",
}
EXISTING_C0_CHECKPOINT_ROOT = SIGNED_V2_ROOT / "signed_retrieval_v2_all_folds" / "runs"
DEFAULT_MODEL_CHOICES = [
    model_name
    for model_name in MODEL_CHOICES
    if model_name != "retrieval_composed_od_rsr"
    and not model_name.startswith("retrieval_composed_delta_entmax_signed")
    and not model_name.startswith("retrieval_composed_delta_entmax_dual_")
    # New opt-in research variants (confidence gain, response-program
    # decomposition, rank-consistency pretraining): controlled diagnostics,
    # not part of the default fivefold sweep, same as the signed/dual family.
    and not model_name.endswith("_confidence_gain_v2")
    and not model_name.endswith("_stage_a_v2")
    and not model_name.endswith("_stage_b_v2")
    and not model_name.endswith("_stage_b_v2_screen")
    and "_stage_b_v2_rc" not in model_name
    and "_stage_b_v2_np" not in model_name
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
    rerun_root = (SIGNED_V2_ROOT if any(model.endswith("_v2") for model in models) else BASE_RERUN_ROOT) / run_name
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
                    # v2 specifically exercises padded multi-gene bank keys;
                    # keep the historical Norman single-gene filter for all
                    # pre-v2 aliases.
                    filter_single_gene_only=(
                        spec.filter_single_gene_only
                        and not model_name.endswith("_v2")
                    ),
                )
                apply_model_overrides(config, model_name)
                if model_name in {
                    "retrieval_composed_delta_entmax_signed_residual_v2",
                    "retrieval_composed_delta_entmax_signed_residual_oracle_v2",
                }:
                    c0_dir = rerun_root / "runs" / dataset_name / "retrieval_composed_delta_entmax_retrieval_pretrain_deweighted_v2" / f"fold_{fold_idx}"
                    config.setdefault("model", {})["ot_gene_pert_init_checkpoint_path"] = str(
                        (c0_dir / "ot_gene_pert_model.pth").resolve()
                    )
                elif model_name in S3_SIGNED_MODELS:
                    # Reuse the already-trained S1/S2 C0 checkpoint directly
                    # (read-only) instead of retraining C0 under this run's
                    # fresh root.
                    c0_dir = EXISTING_C0_CHECKPOINT_ROOT / dataset_name / SIGNED_V2_C0_MODEL / f"fold_{fold_idx}"
                    c0_checkpoint = (c0_dir / "ot_gene_pert_model.pth").resolve()
                    if not c0_checkpoint.is_file():
                        raise FileNotFoundError(
                            f"S3 model {model_name!r} requires an existing C0 checkpoint at "
                            f"{c0_checkpoint}, but it was not found."
                        )
                    config.setdefault("model", {})["ot_gene_pert_init_checkpoint_path"] = str(c0_checkpoint)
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


def _signed_v2_dependency_ready(task: Task, tasks: list[Task]) -> bool:
    """Require the matching C0 checkpoint before launching S1/S2."""
    if task.model not in SIGNED_V2_MODELS:
        return True
    c0 = next(
        (
            candidate
            for candidate in tasks
            if candidate.dataset == task.dataset
            and candidate.fold == task.fold
            and candidate.model == SIGNED_V2_C0_MODEL
        ),
        None,
    )
    if c0 is not None:
        return c0.metrics_path.exists() and (c0.run_output_dir / "ot_gene_pert_model.pth").exists()
    # A signed-only invocation may use a checkpoint produced by an earlier
    # run; the generated config contains that explicit path.
    config = load_yaml(task.config_path)
    init_path = config.get("model", {}).get("ot_gene_pert_init_checkpoint_path")
    return bool(init_path) and Path(str(init_path)).expanduser().is_file()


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
            selected = next(
                (idx for idx, candidate in enumerate(pending) if _signed_v2_dependency_ready(candidate, tasks)),
                None,
            )
            if selected is None:
                # No active C0 task remains to satisfy a signed dependency;
                # fail those tasks explicitly instead of spinning forever.
                if not active:
                    blocked = pending[:]
                    pending.clear()
                    for candidate in blocked:
                        failed_rows.append(
                            task_status_row(
                                candidate,
                                "failed_dependency",
                                reason=f"matching {SIGNED_V2_C0_MODEL} checkpoint is unavailable",
                            )
                        )
                    append_log(orchestrator_log, f"Blocked {len(blocked)} signed v2 task(s): C0 checkpoint unavailable")
                break
            task = pending.pop(selected)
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
