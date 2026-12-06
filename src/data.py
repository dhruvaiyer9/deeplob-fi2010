# AI attribution: drafted with Claude (Anthropic) as a coding assistant, then reviewed, modified, and tested by Dhruva and Sam
# data, raw fi-2010 txt -> 100 x 40 windows for pytorch
# order: download -> load_file -> find_segments -> LOBWindowDataset -> build_datasets

import json
import urllib.request
import zipfile

import numpy as np
import torch
from torch.utils.data import Dataset

from src import config


# 1, download

def download_fi2010(force=False):
    # download + unzip into data/raw, skip if already there
    config.make_dirs()
    needed = [config.TRAIN_FILE] + config.TEST_FILES

    # check if all 4 txt files exist
    have_all = True
    for f in needed:
        if not (config.RAW_DIR / f).exists():
            have_all = False
    if have_all and not force:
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


# 2, load one file

def load_file(name):
    # file is stored sideways, 149 rows (features) x N cols (time)
    # rows 0-39 = order book, 40-143 = handcrafted feats (ignored), last 5 = labels for k=10,20,30,50,100
    # returns lob (N, 40) and labels (N, 5)

    # npz cache, loadtxt on the 600mb train file is slow
    cache = config.PROCESSED_DIR / name.replace(".txt", ".npz")
    if cache.exists():
        d = np.load(cache)
        return d["lob"], d["labels"]

    raw = np.loadtxt(config.RAW_DIR / name)                      # (149, N)
    lob = raw[:config.N_LOB_FEATURES, :].T.astype(np.float32)    # first 40 rows, flip -> (N, 40)
    labels = raw[-5:, :].T.astype(np.int64) - 1                  # last 5 rows, flip -> (N, 5), 1/2/3 -> 0/1/2
    config.make_dirs()
    np.savez(cache, lob=lob, labels=labels)
    return lob, labels


def mid_price(lob):
    # (best ask + best bid) / 2, col 0 = best ask, col 2 = best bid
    return (lob[:, 0] + lob[:, 2]) / 2.0


# 3, stock boundaries

def find_segments(lob):
    # each file has the 5 stocks back to back
    # a window across a switch would mix 2 stocks, so give every row a segment id
    # switch = huge jump in mid price
    mid = mid_price(lob)
    jump = np.abs(np.diff(mid)) / np.abs(mid[:-1])          # % change row to row
    breaks = np.where(jump > config.SEGMENT_JUMP)[0] + 1    # first row of each new stock
    seg = np.zeros(len(lob), dtype=np.int64)
    seg[breaks] = 1
    return np.cumsum(seg)                                   # 0,0,0,..,1,1,1,..,2,..


def valid_window_ends(seg, window=config.WINDOW):
    # every row t that can be the last row of a full window inside one segment
    # = the warm up drop (like first 19 rows for ma20)
    ends = []
    for s in np.unique(seg):
        rows = np.where(seg == s)[0]
        start = rows[0]
        stop = rows[-1]
        if stop - start + 1 >= window:
            ends.append(np.arange(start + window - 1, stop + 1))
    if len(ends) == 0:
        return np.array([], dtype=np.int64)
    return np.concatenate(ends)


# 4, dataset

# column indices, per level i: 4i = ask p, 4i+1 = ask v, 4i+2 = bid p, 4i+3 = bid v
PRICE_COLS = []
VOLUME_COLS = []
for i in range(10):
    PRICE_COLS += [4 * i, 4 * i + 2]
    VOLUME_COLS += [4 * i + 1, 4 * i + 3]


def volume_stats(lob_train):
    # mean + std of each volume col, train rows only (no leak)
    v = lob_train[:, VOLUME_COLS]
    mean = v.mean(axis=0).astype(np.float32)
    std = (v.std(axis=0) + 1e-8).astype(np.float32)
    return mean, std


def make_relative(x, vol_mean, vol_std):
    # our preprocessing, x is (..., rows, 40)
    # raw prices ~0.2680, tick ~0.0001, stocks at v diff levels -> learning is slow, stuck on flat at first, ends lower
    # fix: each price = distance from current mid in bps / 10, volumes z-scored w train stats
    # current mid = last row of window, so no future info
    x = x.clone()
    last = x[..., -1:, :]                                   # current snapshot
    mid = (last[..., 0:1] + last[..., 2:3]) / 2             # current mid
    x[..., PRICE_COLS] = (x[..., PRICE_COLS] / mid - 1.0) * 1e4 / 10.0
    x[..., VOLUME_COLS] = (x[..., VOLUME_COLS] - vol_mean) / vol_std
    return x


class LOBWindowDataset(Dataset):
    # gives one (window, label) at a time, windows never all built in memory
    # sample i -> t = ends[i], x = rows t-99..t, y = label at t
    # input_mode, 'raw' = paper inputs, 'relative' = make_relative
    # x shape (1, 100, 40), 1 = channel for the convs

    def __init__(self, lob, labels, ends, k_index, window=config.WINDOW, input_mode="raw", vol_stats=None):
        self.lob = torch.from_numpy(lob)            # (N, 40)
        self.labels = torch.from_numpy(labels)      # (N, 5), all horizons
        self.ends = torch.from_numpy(np.asarray(ends, dtype=np.int64))
        self.k_index = k_index                      # label col, 0 = k10
        self.window = window
        self.input_mode = input_mode
        if input_mode == "relative":
            self.vol_mean = torch.from_numpy(vol_stats[0])
            self.vol_std = torch.from_numpy(vol_stats[1])

    def __len__(self):
        return len(self.ends)

    def transform(self, x):
        # apply input mode
        if self.input_mode == "relative":
            return make_relative(x, self.vol_mean, self.vol_std)
        return x

    def __getitem__(self, i):
        t = int(self.ends[i])
        x = self.lob[t - self.window + 1: t + 1]    # (100, 40), just a view so its cheap
        x = self.transform(x)
        y = self.labels[t, self.k_index]
        return x.unsqueeze(0), y                    # (1, 100, 40), label

    # helpers for eval

    def targets(self, k_index=None):
        # labels for all samples, other horizon for the ood test
        if k_index is None:
            k_index = self.k_index
        return self.labels[self.ends, k_index].numpy()

    def previous_targets(self):
        # label one row earlier, for the 'label changed vs same' split
        return self.labels[self.ends - 1, self.k_index].numpy()

    def current_snapshots(self):
        # last row of each window (N, 40), logistic regression input
        rows = self.lob[self.ends].unsqueeze(1)     # (N, 1, 40), each row its own window
        return self.transform(rows).squeeze(1).numpy()


# 5, build train / val / test

def _stack_files(names):
    # load files + glue in time, each file gets its own segment ids
    lobs = []
    labs = []
    segs = []
    offset = 0
    for n in names:
        lob, lab = load_file(n)
        seg = find_segments(lob) + offset       # shift so ids dont repeat across files
        offset = seg.max() + 1
        lobs.append(lob)
        labs.append(lab)
        segs.append(seg)
    return np.concatenate(lobs), np.concatenate(labs), np.concatenate(segs)


def build_datasets(k=10, input_mode="raw", max_samples=None, seed=0, verbose=True):
    # train / val / test for horizon k, input_mode = 'raw' or 'relative' (same windows + labels)
    # setup 2 split, train = first 80% of days 1-7, val = last 20%, test = days 8-10
    # leak guards, windows never cross a stock, last k train samples dropped (embargo)
    # max_samples only for quick tests
    k_index = config.HORIZONS.index(k)

    # days 1-7, split in time
    lob, lab = load_file(config.TRAIN_FILE)
    seg = find_segments(lob)
    cut = int(np.floor(len(lob) * (1 - config.VAL_FRACTION)))     # first val row

    seg_tr = seg.copy()
    seg_tr[cut:] = -1                       # train windows cant reach into val rows
    seg_va = seg.copy() + seg.max() + 1     # new ids for val
    seg_va[:cut] = -1                       # val windows cant reach back into train

    ends_tr = valid_window_ends(seg_tr)
    ends_tr = ends_tr[ends_tr < cut]        # drop the -1 segment
    ends_tr = ends_tr[ends_tr < cut - k]    # embargo, labels avg the next k prices which are in val
    ends_va = valid_window_ends(seg_va)
    ends_va = ends_va[ends_va >= cut]

    # days 8-10
    lob_te, lab_te, seg_te = _stack_files(config.TEST_FILES)
    ends_te = valid_window_ends(seg_te)

    # subsample, quick tests only
    if max_samples is not None:
        rng = np.random.default_rng(seed)
        ends_tr = np.sort(rng.choice(ends_tr, size=min(max_samples, len(ends_tr)), replace=False))
        ends_va = np.sort(rng.choice(ends_va, size=min(max_samples, len(ends_va)), replace=False))
        ends_te = np.sort(rng.choice(ends_te, size=min(max_samples, len(ends_te)), replace=False))

    # volume stats from train rows, saved for the app
    stats = volume_stats(lob[:cut])
    config.make_dirs()
    with open(config.MODELS_DIR / "input_stats.json", "w") as f:
        json.dump({"vol_mean": stats[0].tolist(), "vol_std": stats[1].tolist()}, f)

    train = LOBWindowDataset(lob, lab, ends_tr, k_index, input_mode=input_mode, vol_stats=stats)
    val = LOBWindowDataset(lob, lab, ends_va, k_index, input_mode=input_mode, vol_stats=stats)
    test = LOBWindowDataset(lob_te, lab_te, ends_te, k_index, input_mode=input_mode, vol_stats=stats)

    if verbose:
        print(f"horizon k={k}, input mode '{input_mode}'")
        print(f"  stock segments found: train file {seg.max() + 1}, test files {seg_te.max() + 1}")
        for name, ds in [("train", train), ("val", val), ("test", test)]:
            share = np.bincount(ds.targets(), minlength=3) / len(ds)
            print(f"  {name:5s} {len(ds):>7,} windows   (up {share[0]:.1%}, flat {share[1]:.1%}, down {share[2]:.1%})")
    return train, val, test
