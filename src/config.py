# AI attribution: drafted with Claude (Anthropic) as a coding assistant, then reviewed, modified, and tested by Dhruva and Sam
# config, all paths + settings in one place

import os
from pathlib import Path

# paths, all relative to repo root
ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
# raw data is ~900mb so on colab we put it on local disk (FI2010_DATA_DIR), not drive
_DATA_ROOT = Path(os.environ.get("FI2010_DATA_DIR", DATA_DIR))
RAW_DIR = _DATA_ROOT / "raw"               # unzipped txt files
PROCESSED_DIR = _DATA_ROOT / "processed"   # npz cache, way faster to load
MODELS_DIR = ROOT / "models"               # best weights
CKPT_DIR = MODELS_DIR / "checkpoints"      # per epoch checkpoints, for resuming
FIG_DIR = ROOT / "docs" / "figures"
RESULTS_DIR = ROOT / "docs" / "results"

# authors copy of fi-2010, same files their code uses
DATA_URL = (
    "https://raw.githubusercontent.com/zcakhaa/"
    "DeepLOB-Deep-Convolutional-Neural-Networks-for-Limit-Order-Books/master/data/data.zip"
)

# setup 2 split, train = days 1-7, test = days 8, 9, 10
TRAIN_FILE = "Train_Dst_NoAuction_DecPre_CF_7.txt"
TEST_FILES = [
    "Test_Dst_NoAuction_DecPre_CF_7.txt",   # day 8
    "Test_Dst_NoAuction_DecPre_CF_8.txt",   # day 9
    "Test_Dst_NoAuction_DecPre_CF_9.txt",   # day 10
]

# data settings
N_LOB_FEATURES = 40   # 10 levels x (ask p, ask v, bid p, bid v)
WINDOW = 100          # T, past snapshots per window
VAL_FRACTION = 0.2    # last 20% of train days = val

HORIZONS = [10, 20, 30, 50, 100]       # order of the 5 label rows
CLASS_NAMES = ["up", "flat", "down"]   # labels 1/2/3 -> 0/1/2

# mid price jump bigger than this = new stock
# stocks trade at v diff levels so a switch is 25%+, ticks are <1%, overnight gaps a few %
SEGMENT_JUMP = 0.10

# paper table 2, setup 2 (%), None = not reported
PAPER_RESULTS = {
    10: {
        "DeepLOB": {"accuracy": 84.47, "precision": 84.00, "recall": 84.47, "f1": 83.40},
        "C(TABL)": {"accuracy": 84.70, "precision": 76.95, "recall": 78.44, "f1": 77.63},
        "LSTM":    {"accuracy": None,  "precision": 60.77, "recall": 75.92, "f1": 66.33},
        "MLP":     {"accuracy": None,  "precision": 47.81, "recall": 60.78, "f1": 48.27},
    },
    20: {
        "DeepLOB": {"accuracy": 74.85, "precision": 74.06, "recall": 74.85, "f1": 72.82},
        "LSTM":    {"accuracy": None,  "precision": 59.60, "recall": 70.52, "f1": 62.37},
        "MLP":     {"accuracy": None,  "precision": 51.33, "recall": 65.20, "f1": 51.12},
    },
    50: {
        "DeepLOB": {"accuracy": 80.51, "precision": 80.38, "recall": 80.51, "f1": 80.35},
        "LSTM":    {"accuracy": None,  "precision": 60.03, "recall": 68.58, "f1": 61.43},
        "MLP":     {"accuracy": None,  "precision": 55.21, "recall": 67.14, "f1": 55.95},
    },
}

# optimizer configs for tuning
OPTIM_CONFIGS = {
    "paper_lr1e-2_eps1": {"lr": 1e-2, "eps": 1.0},    # paper, huge eps so its basically sgd + momentum
    "official_lr1e-4": {"lr": 1e-4, "eps": 1e-8},     # authors pytorch notebook
    "adam_lr1e-3": {"lr": 1e-3, "eps": 1e-8},         # default adam
}


def make_dirs():
    # make all output folders if missing
    folders = [RAW_DIR, PROCESSED_DIR, MODELS_DIR, CKPT_DIR, FIG_DIR, RESULTS_DIR, RESULTS_DIR / "histories"]
    for d in folders:
        d.mkdir(parents=True, exist_ok=True)
