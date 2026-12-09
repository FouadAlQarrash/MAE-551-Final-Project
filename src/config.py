from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
TABLE_DIR = RESULTS_DIR / "tables"
MODEL_DIR = PROJECT_ROOT / "models"

for _d in (DATA_DIR, RESULTS_DIR, FIG_DIR, TABLE_DIR, MODEL_DIR):
    _d.mkdir(parents=True, exist_ok=True)

RAW_XLS = DATA_DIR / "Concrete_Data.xls"
CLEAN_CSV = DATA_DIR / "concrete_clean.csv"

FEATURES = [
    "cement",
    "slag",
    "fly_ash",
    "water",
    "superplasticizer",
    "coarse_agg",
    "fine_agg",
    "age",
]
FEATURE_LABELS = [
    "Cement",
    "Blast Furnace Slag",
    "Fly Ash",
    "Water",
    "Superplasticizer",
    "Coarse Aggregate",
    "Fine Aggregate",
    "Age",
]
TARGET = "strength"
TARGET_LABEL = "Compressive Strength (MPa)"

RAW_COLUMN_MAP = {
    "Cement (component 1)(kg in a m^3 mixture)": "cement",
    "Blast Furnace Slag (component 2)(kg in a m^3 mixture)": "slag",
    "Fly Ash (component 3)(kg in a m^3 mixture)": "fly_ash",
    "Water  (component 4)(kg in a m^3 mixture)": "water",
    "Superplasticizer (component 5)(kg in a m^3 mixture)": "superplasticizer",
    "Coarse Aggregate  (component 6)(kg in a m^3 mixture)": "coarse_agg",
    "Fine Aggregate (component 7)(kg in a m^3 mixture)": "fine_agg",
    "Age (day)": "age",
    "Concrete compressive strength(MPa, megapascals) ": "strength",
}

SEED = 42
N_SPLITS = 10
INNER_VAL_FRACTION = 0.2

DNN_CONFIG = dict(
    hidden_dims=[128, 64, 32],
    dropout=0.1,
    weight_decay=1e-4,
    lr=1e-3,
    batch_size=32,
    max_epochs=400,
    patience=40,
    log_age=True,
)

ENSEMBLE_SIZE = 5
ENSEMBLE_EPOCHS = 200
ENSEMBLE_PATIENCE = 25
MC_DROPOUT_SAMPLES = 100


def set_global_seed(seed: int = SEED) -> None:
    import random
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass
