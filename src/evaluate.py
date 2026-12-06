# AI attribution: drafted with Claude (Anthropic) as a coding assistant, then reviewed, modified, and tested by Dhruva and Sam
# evaluate, saved models -> tables (docs/results, csv + md) and figures (docs/figures, png)

import json
import pickle
import time

import matplotlib
matplotlib.use("Agg")       # draw to files, works on colab
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from src import config
from src.models import input_mode_of
from src.train import get_device, load_trained, predict

# colors, blue = main, orange = 2nd series
BLUE = "#257de0"
ORANGE = "#f47230"
GRAY = "#9c9c9c"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": 0.25, "font.size": 10, "figure.dpi": 130})

# names for tables + plots, '_rel' = relative inputs
NICE = {
    "majority": "Majority class",
    "logistic": "Logistic regression, raw inputs",
    "logistic_rel": "Logistic regression (current snapshot)",
    "mlp_rel": "MLP (flattened window)",
    "lstm_rel": "Plain LSTM",
    "deeplob": "DeepLOB, raw inputs (paper setup)",
    "deeplob_rel": "DeepLOB",
    "deeplob_no_inception_rel": "DeepLOB without inception",
    "deeplob_no_lstm_rel": "DeepLOB without LSTM",
    "deeplob_cnn_only_rel": "CNN only (no inception, no LSTM)",
    "mlp": "MLP, raw inputs",
    "lstm": "Plain LSTM, raw inputs",
}
LADDER = ["majority", "logistic_rel", "mlp_rel", "lstm_rel", "deeplob_rel"]
ABLATION = ["deeplob_rel", "deeplob_no_inception_rel", "deeplob_no_lstm_rel", "deeplob_cnn_only_rel"]
INPUT_PAIRS = [("logistic", "logistic_rel"), ("mlp", "mlp_rel"), ("lstm", "lstm_rel"), ("deeplob", "deeplob_rel")]
ALL_MODELS = ["majority", "logistic", "mlp", "lstm", "deeplob"] + LADDER[1:] + ABLATION[1:]
BEST = "deeplob_rel"    # used for error analysis, interpretability, app


def nice(n):
    # display name, falls back to the raw name
    if n in NICE:
        return NICE[n]
    return n


# saving

def save_table(df, name, floatfmt="{:.2f}"):
    # csv for code + markdown table for the readme
    config.make_dirs()
    df.to_csv(config.RESULTS_DIR / f"{name}.csv")
    index_name = df.index.name if df.index.name else ""
    cols = [index_name] + list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "---|" * len(cols)]
    for idx, row in df.iterrows():
        cells = [str(idx)]
        for v in row:
            if pd.isna(v):
                cells.append("-")
            elif isinstance(v, (float, np.floating)):
                cells.append(floatfmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    (config.RESULTS_DIR / f"{name}.md").write_text("\n".join(lines) + "\n")
    return df


def save_fig(fig, name):
    config.make_dirs()
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


# predictions

def baseline_probs(name, test_ds):
    # probs for majority (one hot) + logistic
    if name == "majority":
        with open(config.MODELS_DIR / "majority.json") as f:
            cls = json.load(f)["class"]
        p = np.zeros((len(test_ds), 3), dtype=np.float32)
        p[:, cls] = 1.0
        return p
    if name.startswith("logistic"):
        with open(config.MODELS_DIR / f"{name}.pkl", "rb") as f:
            d = pickle.load(f)
        X = (test_ds.current_snapshots() - d["mean"]) / d["std"]
        return d["clf"].predict_proba(X).astype(np.float32)
    raise ValueError(name)


def get_predictions(names, test_sets, device=None, cache_name="test_predictions"):
    # test probs for every model, test_sets = {'raw': ds, 'relative': ds}
    # each model gets the inputs it trained on, cached so reruns are instant, untrained models skipped
    cache = config.RESULTS_DIR / f"{cache_name}.npz"
    preds = {}
    if cache.exists():
        preds = dict(np.load(cache))
    for n in names:
        ds = test_sets[input_mode_of(n)]
        if n in preds and len(preds[n]) == len(ds):
            continue
        try:
            if n == "majority" or n.startswith("logistic"):
                preds[n] = baseline_probs(n, ds)
            else:
                preds[n] = predict(load_trained(n, device), ds, device=device)
            print(f"predicted {n}")
        except FileNotFoundError:
            print(f"skipping {n}, no saved model found")
    np.savez(cache, **preds)
    return preds


# metrics

def compute_metrics(y, pred):
    # acc + precision / recall / f1, 2 ways, all in %
    # weighted = classes weighted by count, what the paper uses (their recall = acc gives it away)
    # macro = every class equal, honest view of rare up / down
    out = {"accuracy": 100 * accuracy_score(y, pred)}
    for avg in ["weighted", "macro"]:
        p, r, f, _ = precision_recall_fscore_support(y, pred, average=avg, zero_division=0)
        out[f"precision_{avg}"] = 100 * p
        out[f"recall_{avg}"] = 100 * r
        out[f"f1_{avg}"] = 100 * f
    return out


def metrics_table(preds, y, names):
    rows = {}
    for n in names:
        if n in preds:
            rows[nice(n)] = compute_metrics(y, preds[n].argmax(1))
    df = pd.DataFrame(rows).T
    df.index.name = "model"
    return df


def comparison_table(preds, y):
    # ladder, each rung adds 1 thing
    return save_table(metrics_table(preds, y, LADDER), "comparison_ladder")


def ablation_table(preds, y):
    # 2x2 grid, which part of deeplob matters
    df = metrics_table(preds, y, ABLATION)
    flags = {
        NICE["deeplob_rel"]: ("yes", "yes"),
        NICE["deeplob_no_inception_rel"]: ("no", "yes"),
        NICE["deeplob_no_lstm_rel"]: ("yes", "no"),
        NICE["deeplob_cnn_only_rel"]: ("no", "no"),
    }
    inc_col = []
    lstm_col = []
    for i in df.index:
        inc_col.append(flags[i][0])
        lstm_col.append(flags[i][1])
    df.insert(0, "inception", inc_col)
    df.insert(1, "LSTM", lstm_col)
    return save_table(df[["inception", "LSTM", "accuracy", "f1_weighted", "f1_macro"]], "ablation")


def reproduction_table(preds, y, k=10, rows=None):
    # ours next to paper table 2, weighted avg like they did
    # rows = list of (paper row, our model, label for our row)
    if rows is None:
        rows = [("DeepLOB", "deeplob", "DeepLOB (ours, raw inputs as in the paper)"),
                ("DeepLOB", "deeplob_rel", "DeepLOB (ours, relative inputs)"),
                ("LSTM", "lstm", "LSTM (ours, raw inputs)"),
                ("LSTM", "lstm_rel", "LSTM (ours, relative inputs)"),
                ("MLP", "mlp", "MLP (ours, raw inputs)"),
                ("MLP", "mlp_rel", "MLP (ours, relative inputs)")]
    out = {}
    for paper_name, ours, label in rows:
        paper = config.PAPER_RESULTS[k].get(paper_name)
        paper_row = f"{paper_name} (paper)"
        if paper is not None and paper_row not in out:
            out[paper_row] = {"accuracy": paper["accuracy"], "precision": paper["precision"],
                              "recall": paper["recall"], "f1": paper["f1"]}
        if ours in preds:
            m = compute_metrics(y, preds[ours].argmax(1))
            out[label] = {"accuracy": m["accuracy"], "precision": m["precision_weighted"],
                          "recall": m["recall_weighted"], "f1": m["f1_weighted"]}
    df = pd.DataFrame(out).T
    df.index.name = f"k={k}, Setup 2"
    return save_table(df, f"reproduction_k{k}")


def input_mode_table(preds, y):
    # same model, raw vs relative inputs = evidence for our preprocessing
    out = {}
    for raw, rel in INPUT_PAIRS:
        model = {"logistic": "Logistic regression", "mlp": "MLP", "lstm": "Plain LSTM", "deeplob": "DeepLOB"}[raw]
        for n, mode in [(raw, "raw"), (rel, "relative")]:
            if n in preds:
                m = compute_metrics(y, preds[n].argmax(1))
                out[f"{model}, {mode}"] = {"accuracy": m["accuracy"], "f1_weighted": m["f1_weighted"],
                                           "f1_macro": m["f1_macro"]}
    df = pd.DataFrame(out).T
    df.index.name = "model, inputs"
    return save_table(df, "input_mode_comparison")


# error analysis

def persistence_analysis(probs, test_ds):
    # labels are smoothed so neighbours are usually the same
    # split test into 'label same as previous' vs 'label just changed'
    # big gap = model mostly rides persistence, turning points are hard
    y = test_ds.targets()
    y_prev = test_ds.previous_targets()
    pred = probs.argmax(1)
    changed = y != y_prev
    subsets = [("label same as previous", ~changed),
               ("label just changed", changed),
               ("all", np.ones_like(changed))]
    rows = {}
    for name, mask in subsets:
        m = compute_metrics(y[mask], pred[mask])
        rows[name] = {"share of test set (%)": 100 * mask.mean(), "accuracy": m["accuracy"], "f1_macro": m["f1_macro"]}
    df = pd.DataFrame(rows).T
    df.index.name = "subset"
    return save_table(df, "error_persistence")


def confidence_analysis(probs, y, n_bins=5):
    # bucket by max prob, acc should go up w confidence
    conf = probs.max(1)
    pred = probs.argmax(1)
    edges = np.quantile(conf, np.linspace(0, 1, n_bins + 1))     # equal count buckets
    edges[-1] += 1e-9
    rows = {}
    for b in range(n_bins):
        lo = edges[b]
        hi = edges[b + 1]
        m = (conf >= lo) & (conf < hi)
        rows[f"{lo:.2f}-{hi:.2f}"] = {"mean confidence": 100 * conf[m].mean(),
                                      "accuracy": 100 * (pred[m] == y[m]).mean(),
                                      "n": int(m.sum())}
    df = pd.DataFrame(rows).T
    df.index.name = "confidence bucket"
    return save_table(df, "error_confidence")


def horizon_transfer(probs, test_ds):
    # ood test, k=10 model scored on longer horizon labels
    pred = probs.argmax(1)
    rows = {}
    for k in [10, 20, 50, 100]:
        y_k = test_ds.targets(config.HORIZONS.index(k))
        m = compute_metrics(y_k, pred)
        rows[f"k={k}"] = {"accuracy": m["accuracy"], "f1_weighted": m["f1_weighted"], "f1_macro": m["f1_macro"]}
    df = pd.DataFrame(rows).T
    df.index.name = "labels scored against"
    return save_table(df, "ood_horizon_transfer")


# permutation importance

def cols_for(levels, offsets):
    # column indices, per level i: 4i = ask p, 4i+1 = ask v, 4i+2 = bid p, 4i+3 = bid v
    cols = []
    for i in levels:
        for o in offsets:
            cols.append(4 * i + o)
    return cols


def feature_groups():
    # column groups to shuffle
    return {
        "all ask prices": cols_for(range(10), [0]),
        "all ask volumes": cols_for(range(10), [1]),
        "all bid prices": cols_for(range(10), [2]),
        "all bid volumes": cols_for(range(10), [3]),
        "level 1 (top of book)": cols_for([0], [0, 1, 2, 3]),
        "levels 2-5": cols_for(range(1, 5), [0, 1, 2, 3]),
        "levels 6-10 (deep book)": cols_for(range(5, 10), [0, 1, 2, 3]),
        "all prices": cols_for(range(10), [0, 2]),
        "all volumes": cols_for(range(10), [1, 3]),
    }


@torch.no_grad()
def permutation_importance(model, test_ds, n_samples=20000, batch_size=512, seed=0, device=None):
    # for each col group, swap those cols between random windows, see how much f1 drops
    # big drop = model needs them, swap keeps the overall distribution, just breaks the link to the label
    if device is None:
        device = get_device()
    model.eval().to(device)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(test_ds), size=min(n_samples, len(test_ds)), replace=False)
    windows = []
    for i in idx:
        windows.append(test_ds[i][0])
    X = torch.stack(windows)                   # (n, 1, 100, 40), stays on cpu
    y = test_ds.targets()[idx]

    def score(Xb):
        preds = []
        for s in range(0, len(Xb), batch_size):
            preds.append(model(Xb[s:s + batch_size].to(device)).argmax(1).cpu())
        p = torch.cat(preds).numpy()
        m = compute_metrics(y, p)
        return m["f1_weighted"], m["f1_macro"]

    base_w, base_m = score(X)
    perm = torch.from_numpy(rng.permutation(len(X)))
    rows = {}
    for name, cols in feature_groups().items():
        Xp = X.clone()
        Xp[:, :, :, cols] = X[perm][:, :, :, cols]      # other windows values in these cols
        w, m = score(Xp)
        rows[name] = {"drop in weighted F1": base_w - w, "drop in macro F1": base_m - m}
    df = pd.DataFrame(rows).T.sort_values("drop in macro F1", ascending=False)
    df.index.name = f"shuffled group (baseline macro F1 {base_m:.1f})"
    return save_table(df, "permutation_importance")


# speed

@torch.no_grad()
def inference_timing(names, test_ds, device=None, batch_size=512, n_batches=20):
    # ms per window batched + latency for 1 window (what a live system sees)
    if device is None:
        device = get_device()
    windows = []
    for i in range(batch_size):
        windows.append(test_ds[i][0])
    xb = torch.stack(windows).to(device)
    x1 = xb[:1]
    rows = {}
    for n in names:
        try:
            model = load_trained(n, device)
        except FileNotFoundError:
            continue
        # warm up, first calls are slow
        for _ in range(3):
            model(xb)
        if device.type == "cuda":
            torch.cuda.synchronize()
        # batched
        t = time.perf_counter()
        for _ in range(n_batches):
            model(xb)
        if device.type == "cuda":
            torch.cuda.synchronize()
        per_window = (time.perf_counter() - t) / (n_batches * batch_size) * 1000
        # single window
        t = time.perf_counter()
        for _ in range(50):
            model(x1)
        if device.type == "cuda":
            torch.cuda.synchronize()
        single = (time.perf_counter() - t) / 50 * 1000
        rows[nice(n)] = {"ms per window (batched)": per_window, "ms single window": single,
                         "windows per second": 1000 / per_window}
    df = pd.DataFrame(rows).T
    df.index.name = f"model ({device.type})"
    return save_table(df, "inference_timing", floatfmt="{:.3f}")


# figures

def plot_training_curves(names):
    # train vs val loss per epoch, 1 panel per model
    hist = {}
    for n in names:
        p = config.RESULTS_DIR / "histories" / f"{n}.json"
        if p.exists():
            with open(p) as f:
                hist[n] = json.load(f)
    if len(hist) == 0:
        return
    fig, axes = plt.subplots(1, len(hist), figsize=(3.6 * len(hist), 3), squeeze=False)
    names_found = list(hist.keys())
    for j in range(len(names_found)):
        n = names_found[j]
        h = hist[n]
        ax = axes[0][j]
        ep = np.arange(1, len(h["train_loss"]) + 1)
        ax.plot(ep, h["train_loss"], color=BLUE, lw=2, label="train")
        ax.plot(ep, h["val_loss"], color=ORANGE, lw=2, label="validation")
        best = int(np.argmin(h["val_loss"]))       # mark best epoch
        ax.scatter([best + 1], [h["val_loss"][best]], s=50, color=ORANGE, edgecolor="white", zorder=3)
        ax.set_title(nice(n), fontsize=9)
        ax.set_xlabel("epoch")
    axes[0][0].set_ylabel("cross-entropy loss")
    axes[0][0].legend(frameon=False)
    save_fig(fig, "training_curves")


def plot_ladder(df, metric="f1_macro", name="comparison_ladder"):
    # horizontal bars, value at the end of each
    fig, ax = plt.subplots(figsize=(6.5, 0.45 * len(df) + 1))
    vals = df[metric].values
    ax.barh(range(len(df)), vals, color=BLUE, height=0.6)
    for i in range(len(vals)):
        ax.text(vals[i] + 0.8, i, f"{vals[i]:.1f}", va="center", fontsize=9)
    ax.set_yticks(range(len(df)), df.index)
    ax.invert_yaxis()
    ax.set_xlim(0, max(100, vals.max() + 8))
    ax.set_xlabel(metric.replace("_", " ") + " (%) on test days 8-10")
    ax.grid(axis="y", visible=False)
    save_fig(fig, name)


def plot_confusion(probs, y, name="confusion_deeplob"):
    # row normalized, each row = where that true class ended up
    cm = confusion_matrix(y, probs.argmax(1), labels=[0, 1, 2], normalize="true") * 100
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=100)
    for i in range(3):
        for j in range(3):
            if cm[i, j] > 55:
                color = "white"
            else:
                color = "black"
            ax.text(j, i, f"{cm[i, j]:.1f}%", ha="center", va="center", color=color, fontsize=10)
    ax.set_xticks(range(3), config.CLASS_NAMES)
    ax.set_yticks(range(3), config.CLASS_NAMES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046, label="% of true class")
    save_fig(fig, name)


def plot_permutation(df, name="permutation_importance"):
    col = "drop in macro F1"
    vals = df[col].values
    fig, ax = plt.subplots(figsize=(6.5, 0.4 * len(df) + 1))
    ax.barh(range(len(df)), vals, color=BLUE, height=0.6)
    for i in range(len(vals)):
        ax.text(vals[i] + 0.2, i, f"{vals[i]:.1f}", va="center", fontsize=9)
    ax.set_yticks(range(len(df)), df.index)
    ax.invert_yaxis()
    ax.set_xlabel("drop in macro F1 when shuffled (points)")
    ax.grid(axis="y", visible=False)
    save_fig(fig, name)


def plot_persistence(df, name="error_persistence"):
    sub = df.drop(index="all")
    acc = sub["accuracy"].values
    share = sub["share of test set (%)"].values
    fig, ax = plt.subplots(figsize=(5, 2.6))
    ax.barh(range(len(sub)), acc, color=BLUE, height=0.55)
    for i in range(len(acc)):
        ax.text(acc[i] + 1, i, f"{acc[i]:.1f}%  ({share[i]:.0f}% of windows)", va="center", fontsize=9)
    ax.set_yticks(range(len(sub)), sub.index)
    ax.invert_yaxis()
    ax.set_xlim(0, 115)
    ax.set_xlabel("DeepLOB accuracy (%)")
    ax.grid(axis="y", visible=False)
    save_fig(fig, name)


def plot_confidence(df, name="error_confidence"):
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.plot(df["mean confidence"], df["accuracy"], color=BLUE, lw=2, marker="o", ms=8)
    lo = min(df["mean confidence"].min(), df["accuracy"].min()) - 5
    ax.plot([lo, 100], [lo, 100], color=GRAY, lw=1, ls="--", label="perfect calibration")    # diagonal
    ax.set_xlabel("mean predicted confidence (%)")
    ax.set_ylabel("actual accuracy (%)")
    ax.legend(frameon=False)
    save_fig(fig, name)
