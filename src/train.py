# AI attribution: drafted with Claude (Anthropic) as a coding assistant, then reviewed, modified, and tested by Dhruva and Sam
# training loop loosely follows batch_gd() in the authors pytorch notebook
# + amp, grad clipping, lr scheduling, early stopping, weight decay, checkpoint/resume
# train, baselines + training loop + predict

import json
import pickle
import shutil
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
    # gpu if there is one (colab t4), else cpu
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def set_seed(seed=0):
    # same seed every run
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# baselines

def fit_majority(train_ds):
    # rung 0, always predict most common train class
    majority = int(np.bincount(train_ds.targets()).argmax())
    config.make_dirs()
    with open(config.MODELS_DIR / "majority.json", "w") as f:
        json.dump({"class": majority, "name": config.CLASS_NAMES[majority]}, f)
    print(f"majority class = {config.CLASS_NAMES[majority]}")
    return majority


def fit_logistic(train_ds, name="logistic", max_iter=500):
    # rung 1, logistic regression on only the current snapshot (40 numbers)
    # softmax(Wx + b), W is 3 x 40, no history, no nonlinearity
    X = train_ds.current_snapshots()
    y = train_ds.targets()
    # standardize w train stats, cols are on v diff scales
    mean = X.mean(axis=0)
    std = X.std(axis=0) + 1e-8
    clf = LogisticRegression(max_iter=max_iter)
    clf.fit((X - mean) / std, y)
    config.make_dirs()
    with open(config.MODELS_DIR / f"{name}.pkl", "wb") as f:
        pickle.dump({"clf": clf, "mean": mean, "std": std}, f)
    print(f"{name} fitted and saved ({train_ds.input_mode} inputs)")
    return clf


# predict

@torch.no_grad()
def predict(model, dataset, batch_size=512, device=None, num_workers=0):
    # run model over whole dataset, returns probs (N, 3)
    if device is None:
        device = get_device()
    model.eval().to(device)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    probs = []
    for x, _ in loader:
        logits = model(x.to(device, non_blocking=True))
        probs.append(torch.softmax(logits.float(), dim=1).cpu())
    return torch.cat(probs).numpy()


# training loop

DEFAULT_TRAIN_CFG = {
    "epochs": 50,          # max epochs, paper ~100, authors notebook 50
    "batch_size": 128,     # paper 32, bigger = faster epochs
    "lr": 1e-3,
    "eps": 1e-8,           # adam eps, paper uses 1
    "weight_decay": 1e-5,  # l2, regularization 1
    "patience": 8,         # early stopping, regularization 2
    "min_epochs": 12,      # no early stop before this, deeplob can sit on 'always flat' for a few epochs first
    "lr_patience": 3,      # halve lr after this many flat epochs
    "clip": 1.0,           # grad clipping, stops lstm grads exploding
    "amp": True,           # mixed precision, ~2x faster on t4
    "num_workers": 2,
    "seed": 0,
}


def _ckpt_paths(name):
    last = config.CKPT_DIR / f"{name}_last.pt"
    best = config.MODELS_DIR / f"{name}_best.pt"
    return last, best


def _evaluate_loss(model, loader, criterion, device, amp):
    # val loss + acc + weighted f1 (same avg as paper)
    model.eval()
    total_loss = 0.0
    preds = []
    ys = []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits = model(x)
                loss = criterion(logits.float(), y)
            total_loss += loss.item() * len(y)
            preds.append(logits.argmax(1).cpu())
            ys.append(y.cpu())
    preds = torch.cat(preds).numpy()
    ys = torch.cat(ys).numpy()
    val_loss = total_loss / len(ys)
    acc = float((preds == ys).mean())
    f1 = float(f1_score(ys, preds, average="weighted"))
    return val_loss, acc, f1


def train_model(name, train_ds, val_ds, cfg=None, device=None):
    # train one model, keep the epoch w lowest val loss
    # saves full state every epoch to models/checkpoints/{name}_last.pt
    # call again w same name -> resumes, already done -> skips (safe after a colab disconnect)
    # raise cfg['epochs'] on a finished run -> keeps going (how the tuning winner gets its full run)
    # returns history (train loss, val loss, val acc, val f1, lr, secs per epoch)

    # defaults + whatever was passed in
    full_cfg = dict(DEFAULT_TRAIN_CFG)
    if cfg is not None:
        full_cfg.update(cfg)
    cfg = full_cfg

    if device is None:
        device = get_device()
    amp = cfg["amp"] and device.type == "cuda"      # amp only on gpu
    config.make_dirs()
    set_seed(cfg["seed"])

    # make sure model name matches the dataset inputs
    if input_mode_of(name) != train_ds.input_mode:
        raise ValueError(f"{name} expects '{input_mode_of(name)}' inputs but the dataset is '{train_ds.input_mode}'")

    model = build_model(name).to(device)
    criterion = nn.CrossEntropyLoss()               # -log p(true class), softmax built in
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], eps=cfg["eps"],
                                 weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5,
                                                           patience=cfg["lr_patience"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)     # scales loss so fp16 grads dont underflow

    last_path, best_path = _ckpt_paths(name)
    history = {"train_loss": [], "val_loss": [], "val_acc": [], "val_f1": [], "lr": [], "seconds": []}
    start_epoch = 0
    best_val = float("inf")
    bad_epochs = 0

    # resume if theres a checkpoint
    if last_path.exists():
        state = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        history = state["history"]
        best_val = state["best_val"]
        bad_epochs = state["bad_epochs"]
        start_epoch = state["epoch"] + 1
        stopped_early = state.get("stopped_early", False)
        if stopped_early or start_epoch >= cfg["epochs"]:
            print(f"[{name}] already trained ({start_epoch} epochs), skipping")
            return history
        print(f"[{name}] resuming from epoch {start_epoch + 1}")

    # shuffle train so batches are random mixes of moments (each window still in time order inside)
    pin = device.type == "cuda"
    keep_workers = cfg["num_workers"] > 0
    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, drop_last=True,
                              num_workers=cfg["num_workers"], pin_memory=pin, persistent_workers=keep_workers)
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False,
                            num_workers=cfg["num_workers"], pin_memory=pin, persistent_workers=keep_workers)

    print(f"[{name}] {count_params(model):,} params, {len(train_ds):,} train windows, device={device}, amp={amp}")

    for epoch in range(start_epoch, cfg["epochs"]):
        t0 = time.time()
        model.train()
        running = 0.0
        seen = 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                loss = criterion(model(x).float(), y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)                                  # back to real scale before clipping
            nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"])   # cap grad norm
            scaler.step(optimizer)
            scaler.update()
            running += loss.item() * len(y)
            seen += len(y)

        val_loss, val_acc, val_f1 = _evaluate_loss(model, val_loader, criterion, device, amp)
        scheduler.step(val_loss)
        secs = time.time() - t0

        # log epoch
        history["train_loss"].append(running / seen)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_f1"].append(val_f1)
        history["lr"].append(optimizer.param_groups[0]["lr"])
        history["seconds"].append(secs)

        # keep best epoch
        improved = val_loss < best_val
        if improved:
            best_val = val_loss
            bad_epochs = 0
            torch.save(model.state_dict(), best_path)
        else:
            bad_epochs += 1
        stop = bad_epochs >= cfg["patience"] and epoch + 1 >= cfg["min_epochs"]

        tag = "  *best*" if improved else ""
        print(f"[{name}] epoch {epoch + 1}/{cfg['epochs']}  train {running / seen:.4f}  "
              f"val {val_loss:.4f}  acc {val_acc:.3f}  F1 {val_f1:.3f}  {secs:.0f}s{tag}")
        if epoch == start_epoch:
            est = secs * (cfg["epochs"] - epoch - 1) / 60
            print(f"[{name}] about {est:.0f} more minutes at most (early stopping may cut this)")

        # checkpoint
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                    "history": history, "best_val": best_val, "bad_epochs": bad_epochs,
                    "epoch": epoch, "stopped_early": stop}, last_path)
        hist_out = {"cfg": cfg}
        hist_out.update(history)
        with open(config.RESULTS_DIR / "histories" / f"{name}.json", "w") as f:
            json.dump(hist_out, f)

        if stop:
            print(f"[{name}] early stopping, no val improvement for {cfg['patience']} epochs")
            break

    return history


def load_trained(name, device=None):
    # rebuild model + load best weights
    if device is None:
        device = get_device()
    model = build_model(name)
    model.load_state_dict(torch.load(config.MODELS_DIR / f"{name}_best.pt", map_location=device))
    return model.to(device).eval()


def promote(src_name, dst_name="deeplob"):
    # copy finished run under a new name (tuning winner -> deeplob_rel)
    shutil.copy(config.MODELS_DIR / f"{src_name}_best.pt", config.MODELS_DIR / f"{dst_name}_best.pt")
    hist = config.RESULTS_DIR / "histories"
    shutil.copy(hist / f"{src_name}.json", hist / f"{dst_name}.json")
    print(f"{src_name} promoted to {dst_name}")
