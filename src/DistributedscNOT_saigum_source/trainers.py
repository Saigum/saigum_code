import argparse
import gc
import json
import os
from collections import defaultdict
from typing import Any, Optional, Union


import pickle
import numpy as np
import numba


import scanpy as sc
import torch
from ignite.engine import Engine
from ignite.metrics import MaximumMeanDiscrepancy
from torch.nn import functional as F
from torch.optim import Adam, AdamW
from tqdm import tqdm

from geomloss import SamplesLoss
from sklearn.model_selection import train_test_split

from torch_geometric.data import Data

from datasets import (
    PerturbationDataset,
    PerturbationDatasetExperiment,
    build_heterodata_from_root,
    build_heterodata_from_root_dummy,
    PerturbationContrastiveDataset,
)

from models import (
    PotentialNetworkv2,
    PotentialNetworkv3,
    TransportMapAttn,
    TransportMapGRN,
    PotentialNetwork,
    GeneExpressionAE,
    TransportMapAttnv2,
    TransportMapWithGeneOntology,
    SimpleCycleNetwork,
    AIDOCellPotentialNetwork,
)
from utils import (
    perform_qc_log_data,
    print_model_params,
    CollectPValues,
    freeze,
    unfreeze,
    MeanAggregatedPseduoBulkMSE,
    load_nw_from_tsv,
    return_edge_index_from_nx,
    PseudoBulkDeltaPearson,
    PseudoBulkPearson,
    PseudoBulkSignFlipPercentage,
    PseudoBulkMSELoss,
    wass2,
    Wass2AllPredictions,
    pseudobulk_mse,
)
import wandb

from gears.pertdata import PertData
from gears import GEARS
from gears.data_utils import DataSplitter
from gears.utils import print_sys
from gears.inference import evaluate

from pydantic import BaseModel, Field
from typing import Optional, Dict
from torch.optim.lr_scheduler import StepLR
import yaml


### hypernetwork style optimal transport. 