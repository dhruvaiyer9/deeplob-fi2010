# AI attribution: drafted with Claude (Anthropic) as a coding assistant, then reviewed, modified, and tested by Dhruva and Sam
"""
data.py, everything about getting FI-2010 from raw txt files to PyTorch-ready windows

the pipeline in order:
    1. download_fi2010()    -> pull data.zip from the authors repo and unzip it
    2. load_file()          -> read one txt file, flip it so rows = time, keep 40 LOB columns + 5 label rows
    3. find_segments()      -> find where one stock ends and the next begins inside a file
    4. LOBWindowDataset     -> serve (100 x 40 window, label) pairs on the fly
    5. build_datasets()     -> make the train / val / test datasets for a chosen horizon k
"""

import json
import urllib.request
import zipfile

import numpy as np
import torch
from torch.utils.data import Dataset

from src import config


# ---------------------------------------------------------------------------
# 1. download
# ---------------------------------------------------------------------------

def download_fi2010(force=False):
    """download and unzip the FI-2010 files into data/raw, skips everything if theyre already there"""
    config.make_dirs()
    needed = [config.TRAIN_FILE] + config.TEST_FILES
    # if all 4 txt files already exist theres nothing to do
    if not force and all((config.RAW_DIR / f).exists() for f in needed):
        print("FI-2010 already downloaded")
        return
    zip_path = config.RAW_DIR / "data.zip"
    if force or not zip_path.exists():
        print("downloading FI-2010 (about 56 MB)...")
        urllib.request.urlretrieve(config.DATA_URL, zip_path)
    print("unzipping (about 900 MB of txt)...")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(config.RAW_DIR)
    print("done")


# ---------------------------------------------------------------------------
# 2. load one file
# ---------------------------------------------------------------------------

def load_file(name):
    """
    read one FI-2010 txt file and return (lob, labels)

    the raw file is stored sideways, 149 rows (features) x N columns (moments in time),
    rows 0-39 are the order book, rows 40-143 are handcrafted features we ignore,
    and the last 5 rows are the labels for k = 10, 20, 30, 50, 100

    returns
        lob    -> float32 array (N, 40), one row per moment, columns in FI-2010 order
                  [ask p1, ask v1, bid p1, bid v1, ask p2, ...]
        labels -> int64 array (N, 5), labels already shifted from 1/2/3 to 0/1/2
    """
    # cache the parsed arrays as .npz because np.loadtxt on the 600 MB train file is slow
    cache = config.PROCESSED_DIR / (name.replace(".txt", ".npz"))
    if cache.exists():
        d = np.load(cache)
        return d["lob"], d["labels"]

    raw = np.loadtxt(config.RAW_DIR / name)                   # shape (149, N)
    lob = raw[: config.N_LOB_FEATURES, :].T.astype(np.float32)  # first 40 rows, flipped to (N, 40)
    labels = raw[-5:, :].T.astype(np.int64) - 1                # last 5 rows, flipped to (N, 5), now 0/1/2
    config.make_dirs()
    np.savez(cache, lob=lob, labels=labels)
    return lob, labels


def mid_price(lob):
    """mid-price = (best ask + best bid) / 2, best ask is column 0 and best bid is column 2"""
    return (lob[:, 0] + lob[:, 2]) / 2.0


# ---------------------------------------------------------------------------
# 3. stock boundaries
# ---------------------------------------------------------------------------

def find_segments(lob):
    """
    each file stacks the 5 stocks one after another, so a 100 row window near a switch
    would mix the end of one stock with the start of another, which is garbage input

    we spot a switch by a huge jump in mid-price (the stocks trade at very different
    price levels) and return a segment id per row, rows with the same id are the same
    continuous stock-day, windows are only allowed inside one segment
    """
    mid = mid_price(lob)
    rel_jump = np.abs(np.diff(mid)) / np.abs(mid[:-1])          # relative change row to row
    breaks = np.where(rel_jump > config.SEGMENT_JUMP)[0] + 1    # index of the first row of each new segment
    seg_id = np.zeros(len(lob), dtype=np.int64)
    seg_id[breaks] = 1
    return np.cumsum(seg_id)                                    # 0,0,0,...,1,1,1,...,2,...


def valid_window_ends(seg_id, window=config.WINDOW):
    """
    return every row index t that can be the LAST row of a full window,
    t is valid only if rows t-window+1 ... t all sit in the same segment,
    this is the warm-up drop, like dropping the first 19 rows for an MA20
    """
    ends = []
    for s in np.unique(seg_id):
        rows = np.where(seg_id == s)[0]          # segments are contiguous so this is a range
        start, stop = rows[0], rows[-1]
        if stop - start + 1 >= window:
            ends.append(np.arange(start + window - 1, stop + 1))
    return np.concatenate(ends) if ends else np.array([], dtype=np.int64)


# ---------------------------------------------------------------------------
# 4. dataset
# ---------------------------------------------------------------------------

PRICE_COLS = [4 * i + o for i in range(10) for o in (0, 2)]    # ask price, bid price at every level
VOLUME_COLS = [4 * i + o for i in range(10) for o in (1, 3)]   # ask volume, bid volume at every level


def volume_stats(lob_train_rows):
    """mean and std of every volume column, computed on TRAIN rows only so nothing leaks from val/test"""
    v = lob_train_rows[:, VOLUME_COLS]
    return v.mean(axis=0).astype(np.float32), (v.std(axis=0) + 1e-8).astype(np.float32)


def make_relative(x, vol_mean, vol_std):
    """
    our preprocessing (input_mode='relative'), works on any (..., rows, 40) tensor

    why, in the raw decimal-precision data a price looks like 0.2680 and moves by about 0.0001
    per tick, while the 5 stocks sit at very different levels (0.12 to 0.35), so the part that
    matters (how prices are moving inside the window) is a tiny wiggle on a big constant and the
    networks never pick it up, in our tests they sat on 'always flat' for every epoch

    what, every price becomes its distance from the CURRENT mid-price (last row of the window)
    in basis points / 10, so level 1 ask is about +0.5, a price that was 3 ticks lower 50 events ago
    shows up as a clear negative number, and volumes get z-scored with train-set stats

    no leakage, the reference mid-price is the last row of the window (time t), never the future
    """
    x = x.clone()
    last = x[..., -1:, :]                                    # the current snapshot
    mid = (last[..., 0:1] + last[..., 2:3]) / 2              # current mid-price
    x[..., PRICE_COLS] = (x[..., PRICE_COLS] / mid - 1.0) * 1e4 / 10.0
    x[..., VOLUME_COLS] = (x[..., VOLUME_COLS] - vol_mean) / vol_std
    return x


class LOBWindowDataset(Dataset):
    """
    serves one (window, label) pair at a time without ever building all windows in memory,
    sample i uses row t = ends[i], the input is rows t-99 ... t (100 x 40) and the target is
    the label at row t for the chosen horizon

    input_mode
        'raw'      -> the numbers exactly as in FI-2010, what the paper feeds DeepLOB
        'relative' -> our preprocessing, see make_relative()

    x comes out shaped (1, 100, 40), the 1 is the single channel the conv layers expect
    """

    def __init__(self, lob, labels, ends, k_index, window=config.WINDOW, input_mode="raw", vol_stats=None):
        self.lob = torch.from_numpy(lob)                       # (N, 40) float32, kept whole
        self.labels = torch.from_numpy(labels)                 # (N, 5) int64, all horizons kept
        self.ends = torch.from_numpy(np.asarray(ends, dtype=np.int64))
        self.k_index = k_index                                 # which label column, 0 -> k=10
        self.window = window
        self.input_mode = input_mode
        if input_mode == "relative":
            self.vol_mean, self.vol_std = (torch.from_numpy(s) for s in vol_stats)

    def __len__(self):
        return len(self.ends)

    def transform(self, x):
        """apply the input mode to raw rows shaped (..., rows, 40)"""
        if self.input_mode == "relative":
            return make_relative(x, self.vol_mean, self.vol_std)
        return x

    def __getitem__(self, i):
        t = int(self.ends[i])
        x = self.transform(self.lob[t - self.window + 1: t + 1])   # (100, 40)
        y = self.labels[t, self.k_index]
        return x.unsqueeze(0), y                               # (1, 100, 40), scalar

    # handy helpers for the evaluation side ---------------------------------

    def targets(self, k_index=None):
        """labels for every sample, optionally for a different horizon (used in the OOD test)"""
        k = self.k_index if k_index is None else k_index
        return self.labels[self.ends, k].numpy()

    def previous_targets(self):
        """label one row earlier for every sample, used to split errors into 'label changed' vs 'same as before'"""
        return self.labels[self.ends - 1, self.k_index].numpy()

    def current_snapshots(self):
        """just the last row of every window (N, 40), in this datasets input mode, the input for logistic regression"""
        rows = self.lob[self.ends].unsqueeze(1)                # (N, 1, 40), each row is its own 'window'
        return self.transform(rows).squeeze(1).numpy()


# ---------------------------------------------------------------------------
# 5. build train / val / test
# ---------------------------------------------------------------------------

def _stack_files(names):
    """load several files and glue them together in time, each file gets its own segment ids"""
    lobs, labs, segs, offset = [], [], [], 0
    for n in names:
        lob, lab = load_file(n)
        seg = find_segments(lob) + offset          # shift ids so file 2s segments dont reuse file 1s ids
        offset = seg.max() + 1
        lobs.append(lob)
        labs.append(lab)
        segs.append(seg)
    return np.concatenate(lobs), np.concatenate(labs), np.concatenate(segs)


def build_datasets(k=10, input_mode="raw", max_samples=None, seed=0, verbose=True):
    """
    make the three datasets for horizon k (one of 10, 20, 30, 50, 100),
    input_mode is 'raw' (paper) or 'relative' (our preprocessing), labels and windows are identical either way

    split (the papers Setup 2):
        train = first 80% of days 1-7, val = last 20% of days 1-7, test = days 8-10
    leakage guards:
        - windows never cross a stock or file boundary (find_segments)
        - embargo, the last k train samples are dropped, their labels average prices
          that fall inside the validation period, so keeping them would leak across the split
    max_samples is only for quick smoke tests on a laptop, it randomly subsamples each split
    """
    k_index = config.HORIZONS.index(k)

    # ---- days 1-7, split chronologically into train and val ----
    lob, lab = load_file(config.TRAIN_FILE)
    seg = find_segments(lob)
    cut = int(np.floor(len(lob) * (1 - config.VAL_FRACTION)))   # first row of the validation period
    seg_tr = seg.copy()
    seg_tr[cut:] = -1                       # mark val rows so train windows cant reach into them
    seg_va = seg.copy() + seg.max() + 1     # fresh ids for val rows
    seg_va[:cut] = -1                       # and val windows cant reach back into train rows

    ends_tr = valid_window_ends(seg_tr)
    ends_tr = ends_tr[ends_tr < cut]        # drop the windows that live in the -1 segment
    ends_tr = ends_tr[ends_tr < cut - k]    # embargo, last k rows before the split are dropped
    ends_va = valid_window_ends(seg_va)
    ends_va = ends_va[ends_va >= cut]

    # ---- days 8-10 ----
    lob_te, lab_te, seg_te = _stack_files(config.TEST_FILES)
    ends_te = valid_window_ends(seg_te)

    # ---- optional subsampling for smoke tests ----
    if max_samples is not None:
        rng = np.random.default_rng(seed)
        def sub(e):
            return np.sort(rng.choice(e, size=min(max_samples, len(e)), replace=False))
        ends_tr, ends_va, ends_te = sub(ends_tr), sub(ends_va), sub(ends_te)

    stats = volume_stats(lob[:cut])                     # train rows only
    config.make_dirs()                                  # saved so the app can apply the same transform
    with open(config.MODELS_DIR / "input_stats.json", "w") as f:
        json.dump({"vol_mean": stats[0].tolist(), "vol_std": stats[1].tolist()}, f)
    kw = dict(k_index=k_index, input_mode=input_mode, vol_stats=stats)
    train = LOBWindowDataset(lob, lab, ends_tr, **kw)
    val = LOBWindowDataset(lob, lab, ends_va, **kw)
    test = LOBWindowDataset(lob_te, lab_te, ends_te, **kw)

    if verbose:
        print(f"horizon k={k}, input mode '{input_mode}'")
        print(f"  stock segments found: train file {seg.max() + 1}, test files {seg_te.max() + 1}")
        for name, ds in [("train", train), ("val", val), ("test", test)]:
            counts = np.bincount(ds.targets(), minlength=3) / len(ds)
            share = ", ".join(f"{c} {p:.1%}" for c, p in zip(config.CLASS_NAMES, counts))
            print(f"  {name:5s} {len(ds):>7,} windows   ({share})")
    return train, val, test
