import sys
import hydra
import os
from pathlib import Path

os.environ.setdefault("NUMBA_CACHE_DIR", "./numba_cache")
os.environ.setdefault("MPLCONFIGDIR", "./matplotlib")

import numba

_original_numba_njit = numba.njit


def _non_caching_njit(*args, **kwargs):
    kwargs["cache"] = False
    return _original_numba_njit(*args, **kwargs)


numba.njit = _non_caching_njit

from omegaconf import DictConfig, OmegaConf

import torch

from time import time

from loguru import logger

import traceback
from lightning import Trainer
from lightning.pytorch.callbacks import ModelCheckpoint

from gspp.predictor import PertPredictor
from gspp.data.graphmodule import GSPGraph
from gspp.data.datamodule import PertDataModule

from gspp.utils import set_seed
from gspp.constants import CHECKPOINT_DIR
from gspp.utils import download_files_from_zenodo


# Main function to initialize Hydra and parse the configuration
@hydra.main(config_name="config-gat", config_path="configs", version_base="1.3")
def main(cfg: DictConfig):
    OmegaConf.set_struct(cfg, False)
    if cfg.get("download_zenodo", True):
        download_files_from_zenodo("15420279")
    try:
        t0 = time()
        infer(cfg)
        logger.info(f"Time taken: {time() - t0} seconds")
    except Exception:
        traceback.print_exc(file=sys.stderr)
        raise


def infer(cfg: DictConfig):
    # Check if GPU is available
    gpu_available = torch.cuda.is_available()
    device = "cuda" if gpu_available else "cpu"
    torch.set_float32_matmul_precision("high")

    set_seed(cfg.seed)

    data_args = OmegaConf.to_container(cfg.datamodule, resolve=True)

    datamodule = PertDataModule(**data_args)
    datamodule.prepare_data()

    # Instatiate graph(s) used by the GNN
    graph = GSPGraph(
        pert2id=datamodule.pert2id,
        gene2id=datamodule.gene2id,
        **cfg.graph,
    )

    if cfg.mode == "train":
        datamodule.setup("fit")
        GSP_model = PertPredictor(
            input_dim=datamodule.input_dim,
            output_dim=datamodule.output_dim,
            model_args=OmegaConf.to_container(cfg.model, resolve=True),
            graph=graph,
            adata_output_dim=datamodule.adata_output_dim,
            lr=cfg.training.get("lr", 0.001),
            min_lr=cfg.training.get("min_lr", 0.0),
            lr_scheduler_args=OmegaConf.to_container(
                cfg.training.get("lr_scheduler_args", {}), resolve=True
            ),
            weight_decay=cfg.training.get("weight_decay", 0.0),
            device=device,
            match_cntr_for_eval=cfg.get("match_cntr_for_eval", True),
        ).to(device)

        checkpoint_callback = ModelCheckpoint(
            dirpath=cfg.training.get("checkpoint_dir", None),
            monitor=cfg.training.get("monitor", "val_pearson_delta"),
            mode=cfg.training.get("monitor_mode", "max"),
            save_top_k=cfg.training.get("save_top_k", 1),
            save_last=cfg.training.get("save_last", True),
        )

        trainer = Trainer(
            accelerator="gpu" if gpu_available else "cpu",
            max_epochs=cfg.training.get("max_epochs", 50),
            default_root_dir=cfg.training.get("default_root_dir", None),
            callbacks=[checkpoint_callback],
            log_every_n_steps=cfg.training.get("log_every_n_steps", 10),
        )
        trainer.fit(GSP_model, datamodule=datamodule)
        trainer.test(GSP_model, datamodule=datamodule, ckpt_path="best")

    elif cfg.mode == "baseline":
        trainer = Trainer(
            accelerator="gpu" if gpu_available else "cpu",
        )
        datamodule.setup("fit")
        GSP_model = PertPredictor(
            input_dim=datamodule.input_dim,
            output_dim=datamodule.output_dim,
            model_args=OmegaConf.to_container(cfg.model, resolve=True),
            adata_output_dim=datamodule.adata_output_dim,
            device=device,
            match_cntr_for_eval=cfg.get("match_cntr_for_eval", True),
        ).to(device)

        GSP_model.model.prepare_baseline(**GSP_model.model.parse_inputs(datamodule))

    elif cfg.mode == "inference":
        trainer = Trainer(
            accelerator="gpu" if gpu_available else "cpu",
            devices=1,
            precision=cfg.get("precision", "32-true"),
            limit_test_batches=cfg.get("limit_test_batches", 1.0),
        )
        GSP_model = PertPredictor.load_from_checkpoint(
            _resolve_checkpoint_path(cfg),
            input_dim=datamodule.input_dim,
            output_dim=datamodule.output_dim,
            adata_output_dim=datamodule.adata_output_dim,
            num_perts=len(datamodule.pert2id),
            graph=graph,
            pert_names=list(datamodule.pert2id.keys()),
            model_args=OmegaConf.to_container(cfg.model, resolve=True),
            device=device,
            map_location=device,
        ).to(device)
        # Testing
        trainer.test(GSP_model, datamodule)
    # Predictions
    elif cfg.mode == "predict":
        trainer = Trainer(
            accelerator="gpu" if gpu_available else "cpu",
            devices=1,
            precision=cfg.get("precision", "32-true"),
            limit_predict_batches=cfg.get("limit_predict_batches", 1.0),
        )
        GSP_model = PertPredictor.load_from_checkpoint(
            _resolve_checkpoint_path(cfg),
            input_dim=datamodule.input_dim,
            output_dim=datamodule.output_dim,
            adata_output_dim=datamodule.adata_output_dim,
            num_perts=len(datamodule.pert2id),
            graph=graph,
            pert_names=list(datamodule.pert2id.keys()),
            model_args=OmegaConf.to_container(cfg.model, resolve=True),
            device=device,
            map_location=device,
        ).to(device)
        datamodule.setup("test")
        GSP_model._predict_save_dir = cfg.save_dir
        GSP_model._predict_split_name = "test"
        trainer.predict(GSP_model, datamodule)
    else:
        raise ValueError(f"Invalid mode: {cfg.mode}")


def _resolve_checkpoint_path(cfg: DictConfig) -> Path:
    """Resolve an explicit checkpoint path or the legacy cache checkpoint name."""
    checkpoint_path = cfg.get("checkpoint_path")
    if checkpoint_path:
        path = Path(checkpoint_path).expanduser()
    elif cfg.get("checkpoint_name"):
        path = CHECKPOINT_DIR / cfg.checkpoint_name
    else:
        raise ValueError("Inference requires either checkpoint_path or checkpoint_name")

    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return path

if __name__ == "__main__":
    main()
