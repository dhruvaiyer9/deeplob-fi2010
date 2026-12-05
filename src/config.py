# AI attribution: drafted with Claude (Anthropic) as a coding assistant, then reviewed, modified, and tested by Dhruva and Sam
"""
config.py, one place for every path, constant and setting the project uses,
so the notebooks and the src files all agree on the same numbers
"""

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# paths, everything is relative to the repo root so it works locally and in Colab
# ---------------------------------------------------------------------------

# the repo root is one folder up from this file (src/config.py -> repo/)
ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"                 # data folder required by the course
# the raw files are ~900 MB unzipped, so on Colab we point FI2010_DATA_DIR at the fast local disk
# instead of Google Drive, locally it just defaults to data/ inside the repo
_DATA_ROOT = Path(os.environ.get("FI2010_DATA_DIR", DATA_DIR))
RAW_DIR = _DATA_ROOT / "raw"               # where the FI-2010 txt files get unzipped (git-ignored, too big)
PROCESSED_DIR = _DATA_ROOT / "processed"   # fast .npz cache of just the columns we use (also git-ignored)
MODELS_DIR = ROOT / "models"             # best weights of every trained model end up here
CKPT_DIR = MODELS_DIR / "checkpoints"    # per-epoch checkpoints so Colab disconnects dont lose progress
FIG_DIR = ROOT / "docs" / "figures"      # every plot for the README and videos
RESULTS_DIR = ROOT / "docs" / "results"  # every table (csv + markdown) and training history

# the authors host the exact FI-2010 files they used in their own repo, so we pull from there
DATA_URL = (
    "https://raw.githubusercontent.com/zcakhaa/"
    "DeepLOB-Deep-Convolutional-Neural-Networks-for-Limit-Order-Books/master/data/data.zip"
)

# file names inside data.zip, NoAuction = auction periods removed, DecPre = decimal precision normalization
# Train_..._CF_7 holds days 1-7, the three Test files hold days 8, 9 and 10 (this is the papers Setup 2)
TRAIN_FILE = "Train_Dst_NoAuction_DecPre_CF_7.txt"
TEST_FILES = [
    "Test_Dst_NoAuction_DecPre_CF_7.txt",   # day 8
    "Test_Dst_NoAuction_DecPre_CF_8.txt",   # day 9
    "Test_Dst_NoAuction_DecPre_CF_9.txt",   # day 10
]

# ---------------------------------------------------------------------------
# data settings
# ---------------------------------------------------------------------------

N_LOB_FEATURES = 40   # 10 levels x (ask price, ask volume, bid price, bid volume)
WINDOW = 100          # T, how many past snapshots the model sees per prediction
VAL_FRACTION = 0.2    # last 20% of the training days (chronologically) becomes validation, same as the authors

# the last 5 rows of each FI-2010 file are labels for these horizons, in this order
HORIZONS = [10, 20, 30, 50, 100]
CLASS_NAMES = ["up", "flat", "down"]   # file labels are 1/2/3, we subtract 1 so they become 0/1/2

# if the mid-price jumps by more than this fraction between two rows, its a different stock,
# the 5 stocks trade at very different price levels so a switch is a 25%+ jump, tick moves are
# under 1% and overnight gaps are a few %, so 10% only catches stock switches
# (overnight gaps inside one stock are kept, same as the paper, we cant reliably detect them all)
SEGMENT_JUMP = 0.10

# ---------------------------------------------------------------------------
# what the paper reports (Table II, Setup 2, numbers in %), used for the reproduction table
# accuracy is None where the paper leaves it blank
# ---------------------------------------------------------------------------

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

# ---------------------------------------------------------------------------
# optimizer configs compared in the hyperparameter tuning step
# ---------------------------------------------------------------------------

OPTIM_CONFIGS = {
    # exactly what the paper says, Adam with a huge epsilon (acts close to SGD with momentum)
    "paper_lr1e-2_eps1": {"lr": 1e-2, "eps": 1.0},
    # what the authors own PyTorch notebook uses
    "official_lr1e-4": {"lr": 1e-4, "eps": 1e-8},
    # plain default Adam, the middle ground
    "adam_lr1e-3": {"lr": 1e-3, "eps": 1e-8},
}


def make_dirs():
    """create every output folder if it isnt there yet, safe to call many times"""
    for d in [RAW_DIR, PROCESSED_DIR, MODELS_DIR, CKPT_DIR, FIG_DIR, RESULTS_DIR, RESULTS_DIR / "histories"]:
        d.mkdir(parents=True, exist_ok=True)
