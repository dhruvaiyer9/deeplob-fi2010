# AI attribution: drafted with Claude (Anthropic) as a coding assistant, then reviewed, modified, and tested by Dhruva and Sam
# training loop structure loosely follows batch_gd() in the authors official PyTorch notebook, extended with
# AMP, gradient clipping, LR scheduling, early stopping, weight decay and checkpoint/resume
"""
train.py, how every model gets trained and how predictions come out

    fit_majority / fit_logistic -> the two non-neural baselines (rungs 0 and 1)
    train_model                 -> the one training loop every neural model uses
    predict                     -> run a model over a dataset, return probabilities
"""

import json
import pickle
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from src import config
from src.models import build_model, count_params, input_mode_of


def get_device():
    """use the GPU when there is one (Colab T4), otherwise fall back to CPU"""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed=0):
    """same seed every run so results can be reproduced"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# rungs 0 and 1, the non-neural baselines
# ---------------------------------------------------------------------------

def fit_majority(train_ds):
    """rung 0, always predict whatever class is most common in training, saved as json"""
    majority = int(np.bincount(train_ds.targets()).argmax())
    config.make_dirs()
    with open(config.MODELS_DIR / "majority.json", "w") as f:
        json.dump({"class": majority, "name": config.CLASS_NAMES[majority]}, f)
    print(f"majority class = {config.CLASS_NAMES[majority]}")
    return majority


def fit_logistic(train_ds, name="logistic", max_iter=500):
    """
    rung 1, multinomial logistic regression on ONLY the current snapshot (40 numbers),
    p(class | x) = softmax(W x + b) with W shaped 3 x 40, no history and no nonlinearity,
    inputs are standardized with train stats first because the price columns (~0.3) and
    volume columns (~0.005) live on very different scales
    """
    X, y = train_ds.current_snapshots(), train_ds.targets()
    mean, std = X.mean(axis=0), X.std(axis=0) + 1e-8          # train-only stats, no peeking at val/test
    clf = LogisticRegression(max_iter=max_iter)
    clf.fit((X - mean) / std, y)
    config.make_dirs()
    with open(config.MODELS_DIR / f"{name}.pkl", "wb") as f:
        pickle.dump({"clf": clf, "mean": mean, "std": std}, f)
    print(f"{name} fitted and saved ({train_ds.input_mode} inputs)")
    return clf


# ---------------------------------------------------------------------------
# prediction
# ---------------------------------------------------------------------------

@torch.no_grad()
def predict(model, dataset, batch_size=512, device=None, num_workers=0):
    """run the model over a whole dataset in eval mode, returns class probabilities (N, 3)"""
    device = device or get_device()
    model.eval().to(device)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    probs = []
    for x, _ in loader:
        logits = model(x.to(device, non_blocking=True))
        probs.append(torch.softmax(logits.float(), dim=1).cpu())
    return torch.cat(probs).numpy()


# ---------------------------------------------------------------------------
# the training loop
# ---------------------------------------------------------------------------

DEFAULT_TRAIN_CFG = {
    "epochs": 50,          # hard cap, the paper ran ~100 with patience 20, the authors PyTorch notebook ran 50
    "batch_size": 128,     # paper used 32, bigger batches = fewer steps per epoch = faster
    "lr": 1e-3,
    "eps": 1e-8,           # Adam epsilon, the paper sets this to 1
    "weight_decay": 1e-5,  # L2 penalty, regularization item 1
    "patience": 8,         # early stopping, regularization item 2
    "min_epochs": 12,      # never stop before this, DeepLOB often sits on the 'always flat' plateau for a
                           # few epochs before it starts learning, stopping there would kill it too early
    "lr_patience": 3,      # ReduceLROnPlateau halves the LR after this many flat epochs
    "clip": 1.0,           # gradient clipping max norm, stops exploding LSTM gradients
    "amp": True,           # mixed precision, roughly 2x faster on a T4
    "num_workers": 2,
    "seed": 0,
}


def _ckpt_paths(name):
    return config.CKPT_DIR / f"{name}_last.pt", config.MODELS_DIR / f"{name}_best.pt"


def _evaluate_loss(model, loader, criterion, device, amp):
    """mean validation loss + weighted F1 (same averaging as the paper)"""
    model.eval()
    losses, preds, ys = [], [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits = model(x)
                loss = criterion(logits.float(), y)
            losses.append(loss.item() * len(y))
            preds.append(logits.argmax(1).cpu())
            ys.append(y.cpu())
    preds, ys = torch.cat(preds).numpy(), torch.cat(ys).numpy()
    return (sum(losses) / len(ys),
            float((preds == ys).mean()),
            float(f1_score(ys, preds, average="weighted")))


def train_model(name, train_ds, val_ds, cfg=None, device=None):
    """
    train one model and keep the epoch with the lowest validation loss

    checkpoint / resume, after every epoch the full state (weights, optimizer, scheduler,
    AMP scaler, history, early stopping counter) goes to models/checkpoints/{name}_last.pt,
    calling this again with the same name continues where it stopped, and if training already
    finished it just returns, so rerunning a notebook cell after a Colab disconnect is always safe,
    raising cfg['epochs'] on a finished run continues it (this is how the tuning winner gets its full run)

    returns the history dict (per-epoch train loss, val loss, val acc, val F1, lr, seconds)
    """
    cfg = {**DEFAULT_TRAIN_CFG, **(cfg or {})}
    device = device or get_device()
    amp = cfg["amp"] and device.type == "cuda"          # AMP only makes sense on a GPU
    config.make_dirs()
    set_seed(cfg["seed"])

    assert input_mode_of(name) == train_ds.input_mode, (
        f"{name} expects '{input_mode_of(name)}' inputs but the dataset is '{train_ds.input_mode}'")
    model = build_model(name).to(device)
    criterion = nn.CrossEntropyLoss()                   # L = -log p(true class), softmax is built in
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], eps=cfg["eps"],
                                 weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5,
                                                           patience=cfg["lr_patience"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)  # rescales the loss so fp16 gradients dont underflow

    last_path, best_path = _ckpt_paths(name)
    history = {k: [] for k in ["train_loss", "val_loss", "val_acc", "val_f1", "lr", "seconds"]}
    start_epoch, best_val, bad_epochs = 0, float("inf"), 0

    # ---- resume if a checkpoint exists ----
    if last_path.exists():
        state = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        history, best_val, bad_epochs = state["history"], state["best_val"], state["bad_epochs"]
        start_epoch = state["epoch"] + 1
        stopped_early = state.get("stopped_early", False)
        if stopped_early or start_epoch >= cfg["epochs"]:
            print(f"[{name}] already trained ({start_epoch} epochs), skipping")
            return history
        print(f"[{name}] resuming from epoch {start_epoch + 1}")

    # shuffle=True for training so each batch is a random mix of moments,
    # the windows themselves keep their time order inside, only the sample order is random
    loader_kw = dict(batch_size=cfg["batch_size"], num_workers=cfg["num_workers"],
                     pin_memory=device.type == "cuda", persistent_workers=cfg["num_workers"] > 0)
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=True, **loader_kw)
    val_loader = DataLoader(val_ds, shuffle=False, **{**loader_kw, "batch_size": 512})

    print(f"[{name}] {count_params(model):,} params, {len(train_ds):,} train windows, device={device}, amp={amp}")

    for epoch in range(start_epoch, cfg["epochs"]):
        t0 = time.time()
        model.train()
        running, seen = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                loss = criterion(model(x).float(), y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)                                   # back to real scale before clipping
            nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"])    # cap the gradient norm
            scaler.step(optimizer)
            scaler.update()
            running += loss.item() * len(y)
            seen += len(y)

        val_loss, val_acc, val_f1 = _evaluate_loss(model, val_loader, criterion, device, amp)
        scheduler.step(val_loss)
        secs = time.time() - t0

        for k, v in zip(history, [running / seen, val_loss, val_acc, val_f1,
                                  optimizer.param_groups[0]["lr"], secs]):
            history[k].append(v)

        improved = val_loss < best_val
        if improved:
            best_val, bad_epochs = val_loss, 0
            torch.save(model.state_dict(), best_path)         # keep the best epoch
        else:
            bad_epochs += 1
        stop = bad_epochs >= cfg["patience"] and epoch + 1 >= cfg["min_epochs"]

        print(f"[{name}] epoch {epoch + 1}/{cfg['epochs']}  train {running / seen:.4f}  "
              f"val {val_loss:.4f}  acc {val_acc:.3f}  F1 {val_f1:.3f}  "
              f"{secs:.0f}s{'  *best*' if improved else ''}")
        if epoch == start_epoch:
            est = secs * (cfg["epochs"] - epoch - 1) / 60
            print(f"[{name}] about {est:.0f} more minutes at most (early stopping may cut this)")

        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                    "history": history, "best_val": best_val, "bad_epochs": bad_epochs,
                    "epoch": epoch, "stopped_early": stop}, last_path)
        with open(config.RESULTS_DIR / "histories" / f"{name}.json", "w") as f:
            json.dump({"cfg": cfg, **history}, f)

        if stop:
            print(f"[{name}] early stopping, no val improvement for {cfg['patience']} epochs")
            break

    return history


def load_trained(name, device=None):
    """rebuild a model and load its best saved weights, this is all the evaluation side needs"""
    device = device or get_device()
    model = build_model(name)
    model.load_state_dict(torch.load(config.MODELS_DIR / f"{name}_best.pt", map_location=device))
    return model.to(device).eval()


def promote(src_name, dst_name="deeplob"):
    """
    copy a finished run under a new name, used after tuning so the winning optimizer config
    becomes 'deeplob', the name every evaluation step and the app look for
    """
    import shutil
    shutil.copy(config.MODELS_DIR / f"{src_name}_best.pt", config.MODELS_DIR / f"{dst_name}_best.pt")
    hist = config.RESULTS_DIR / "histories"
    shutil.copy(hist / f"{src_name}.json", hist / f"{dst_name}.json")
    print(f"{src_name} promoted to {dst_name}")
