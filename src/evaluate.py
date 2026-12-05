# AI attribution: drafted with Claude (Anthropic) as a coding assistant, then reviewed, modified, and tested by Dhruva and Sam
"""
evaluate.py, everything that turns saved models into tables and figures

    get_predictions          -> test-set probabilities for every model (cached to disk)
    compute_metrics          -> accuracy + weighted and macro precision / recall / F1
    comparison_table         -> the ladder, majority -> logistic -> MLP -> LSTM -> DeepLOB
    reproduction_table       -> our DeepLOB (raw and relative inputs) next to the papers Table II
    input_mode_table         -> the same model on raw vs relative inputs, the evidence for our preprocessing
    ablation_table           -> the 2x2 inception x LSTM grid
    persistence_analysis     -> accuracy when the label just changed vs stayed the same
    confidence_analysis      -> is the model right more often when its more confident
    horizon_transfer         -> the k=10 model scored against k=20 / 50 / 100 labels (OOD test)
    permutation_importance   -> which parts of the order book the model actually relies on
    inference_timing         -> ms per window on the current device
    plot_*                   -> the figures for the README and the videos

every table is written as csv + markdown into docs/results, every figure as png into docs/figures
"""

import json
import pickle
import time

import matplotlib
matplotlib.use("Agg")                      # draw to files, works on Colab and on headless machines
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from src import config
from src.models import input_mode_of
from src.train import get_device, load_trained, predict

# colors, one blue for single-series charts, orange as the second series, a blue ramp for heatmaps
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9c9c9c"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": 0.25, "font.size": 10, "figure.dpi": 130})

# display names used in every table and figure, '_rel' = trained on our relative inputs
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
}
LADDER = ["majority", "logistic_rel", "mlp_rel", "lstm_rel", "deeplob_rel"]
ABLATION = ["deeplob_rel", "deeplob_no_inception_rel", "deeplob_no_lstm_rel", "deeplob_cnn_only_rel"]
INPUT_PAIRS = [("logistic", "logistic_rel"), ("deeplob", "deeplob_rel")]
ALL_MODELS = ["majority", "logistic", "deeplob"] + LADDER[1:] + ABLATION[1:]
BEST = "deeplob_rel"      # the model used for error analysis, interpretability and the app


# ---------------------------------------------------------------------------
# saving helpers
# ---------------------------------------------------------------------------

def save_table(df, name, floatfmt="{:.2f}"):
    """write a dataframe as csv (for code) and as a markdown table (to paste in the README)"""
    config.make_dirs()
    df.to_csv(config.RESULTS_DIR / f"{name}.csv")
    cols = [df.index.name or ""] + list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for idx, row in df.iterrows():
        cells = [floatfmt.format(v) if isinstance(v, (float, np.floating)) and not pd.isna(v)
                 else ("-" if pd.isna(v) else str(v)) for v in row]
        lines.append("| " + " | ".join([str(idx)] + cells) + " |")
    (config.RESULTS_DIR / f"{name}.md").write_text("\n".join(lines) + "\n")
    return df


def save_fig(fig, name):
    config.make_dirs()
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# predictions
# ---------------------------------------------------------------------------

def baseline_probs(name, test_ds):
    """probabilities for the non-neural baselines, majority is a one-hot on its class"""
    if name == "majority":
        cls = json.load(open(config.MODELS_DIR / "majority.json"))["class"]
        p = np.zeros((len(test_ds), 3), dtype=np.float32)
        p[:, cls] = 1.0
        return p
    if name.startswith("logistic"):
        d = pickle.load(open(config.MODELS_DIR / f"{name}.pkl", "rb"))
        X = (test_ds.current_snapshots() - d["mean"]) / d["std"]
        return d["clf"].predict_proba(X).astype(np.float32)
    raise ValueError(name)


def get_predictions(names, test_sets, device=None, cache_name="test_predictions"):
    """
    test probabilities for every model in names, test_sets maps input mode -> test dataset
    ({'raw': ..., 'relative': ...}), each model gets the inputs it was trained on,
    results are cached so rerunning the notebook doesnt redo the forward passes,
    models that arent trained yet are skipped
    """
    cache = config.RESULTS_DIR / f"{cache_name}.npz"
    preds = dict(np.load(cache)) if cache.exists() else {}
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


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------

def compute_metrics(y, pred):
    """
    accuracy plus precision / recall / F1 averaged two ways, all in %
        weighted -> each class weighted by how often it appears, the paper uses this
                    (their recall always equals their accuracy, which only happens with weighted)
        macro    -> every class counts equally, the honest view of the rare up / down classes
    """
    out = {"accuracy": 100 * accuracy_score(y, pred)}
    for avg in ["weighted", "macro"]:
        p, r, f, _ = precision_recall_fscore_support(y, pred, average=avg, zero_division=0)
        out.update({f"precision_{avg}": 100 * p, f"recall_{avg}": 100 * r, f"f1_{avg}": 100 * f})
    return out


def metrics_table(preds, y, names):
    rows = {NICE.get(n, n): compute_metrics(y, preds[n].argmax(1)) for n in names if n in preds}
    df = pd.DataFrame(rows).T
    df.index.name = "model"
    return df


def comparison_table(preds, y):
    """the ladder, each rung adds one ingredient"""
    return save_table(metrics_table(preds, y, LADDER), "comparison_ladder")


def ablation_table(preds, y):
    """the 2x2 grid, which part of DeepLOB carries the gain"""
    df = metrics_table(preds, y, ABLATION)
    flags = {NICE["deeplob_rel"]: ("yes", "yes"), NICE["deeplob_no_inception_rel"]: ("no", "yes"),
             NICE["deeplob_no_lstm_rel"]: ("yes", "no"), NICE["deeplob_cnn_only_rel"]: ("no", "no")}
    df.insert(0, "inception", [flags[i][0] for i in df.index])
    df.insert(1, "LSTM", [flags[i][1] for i in df.index])
    return save_table(df[["inception", "LSTM", "accuracy", "f1_weighted", "f1_macro"]], "ablation")


def reproduction_table(preds, y, k=10, rows=None):
    """
    our numbers next to Table II of the paper, same weighted averaging they used,
    rows is a list of (paper row name, our model name, label for our row)
    """
    rows = rows or [("DeepLOB", "deeplob", "DeepLOB (ours, raw inputs as in the paper)"),
                    ("DeepLOB", "deeplob_rel", "DeepLOB (ours, relative inputs)"),
                    ("LSTM", "lstm_rel", "LSTM (ours, relative inputs)"),
                    ("MLP", "mlp_rel", "MLP (ours, relative inputs)")]
    out = {}
    for paper_name, ours, label in rows:
        paper = config.PAPER_RESULTS[k].get(paper_name)
        if paper is not None and f"{paper_name} (paper)" not in out:
            out[f"{paper_name} (paper)"] = {m: paper[m] for m in ["accuracy", "precision", "recall", "f1"]}
        if ours in preds:
            m = compute_metrics(y, preds[ours].argmax(1))
            out[label] = {"accuracy": m["accuracy"], "precision": m["precision_weighted"],
                          "recall": m["recall_weighted"], "f1": m["f1_weighted"]}
    df = pd.DataFrame(out).T
    df.index.name = f"k={k}, Setup 2"
    return save_table(df, f"reproduction_k{k}")


def input_mode_table(preds, y):
    """same model, raw FI-2010 inputs vs our relative inputs, this is the evidence for the preprocessing"""
    out = {}
    for raw, rel in INPUT_PAIRS:
        for n, mode in [(raw, "raw"), (rel, "relative")]:
            if n in preds:
                m = compute_metrics(y, preds[n].argmax(1))
                model = "DeepLOB" if raw == "deeplob" else "Logistic regression"
                out[f"{model}, {mode}"] = {"accuracy": m["accuracy"], "f1_weighted": m["f1_weighted"],
                                           "f1_macro": m["f1_macro"]}
    df = pd.DataFrame(out).T
    df.index.name = "model, inputs"
    return save_table(df, "input_mode_comparison")


# ---------------------------------------------------------------------------
# error analysis
# ---------------------------------------------------------------------------

def persistence_analysis(probs, test_ds):
    """
    FI-2010 labels are smoothed so neighbouring labels are usually the same, this splits the
    test set into windows whose label is the same as one row earlier vs windows where it just changed,
    if accuracy is far higher on 'same' the model is mostly riding persistence and turning points are hard
    """
    y, y_prev, pred = test_ds.targets(), test_ds.previous_targets(), probs.argmax(1)
    changed = y != y_prev
    rows = {}
    for name, mask in [("label same as previous", ~changed), ("label just changed", changed), ("all", np.ones_like(changed))]:
        m = compute_metrics(y[mask], pred[mask])
        rows[name] = {"share of test set (%)": 100 * mask.mean(), "accuracy": m["accuracy"], "f1_macro": m["f1_macro"]}
    df = pd.DataFrame(rows).T
    df.index.name = "subset"
    return save_table(df, "error_persistence")


def confidence_analysis(probs, y, n_bins=5):
    """bucket predictions by the models max probability, accuracy should rise with confidence"""
    conf, pred = probs.max(1), probs.argmax(1)
    edges = np.quantile(conf, np.linspace(0, 1, n_bins + 1))      # equal-count buckets
    edges[-1] += 1e-9
    rows = {}
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf >= lo) & (conf < hi)
        rows[f"{lo:.2f}-{hi:.2f}"] = {"mean confidence": 100 * conf[m].mean(), "accuracy": 100 * (pred[m] == y[m]).mean(), "n": int(m.sum())}
    df = pd.DataFrame(rows).T
    df.index.name = "confidence bucket"
    return save_table(df, "error_confidence")


def horizon_transfer(probs, test_ds):
    """out-of-distribution test, a model trained only on k=10 labels scored against longer horizons"""
    pred = probs.argmax(1)
    rows = {}
    for k in [10, 20, 50, 100]:
        y_k = test_ds.targets(config.HORIZONS.index(k))
        m = compute_metrics(y_k, pred)
        rows[f"k={k}"] = {"accuracy": m["accuracy"], "f1_weighted": m["f1_weighted"], "f1_macro": m["f1_macro"]}
    df = pd.DataFrame(rows).T
    df.index.name = "labels scored against"
    return save_table(df, "ood_horizon_transfer")


# ---------------------------------------------------------------------------
# interpretability, permutation importance
# ---------------------------------------------------------------------------

def feature_groups():
    """
    column groups to shuffle, FI-2010 column order per level i (0-based) is
    4i = ask price, 4i+1 = ask volume, 4i+2 = bid price, 4i+3 = bid volume
    """
    lv = lambda levels, offsets: [4 * i + o for i in levels for o in offsets]
    return {
        "all ask prices": lv(range(10), [0]),
        "all ask volumes": lv(range(10), [1]),
        "all bid prices": lv(range(10), [2]),
        "all bid volumes": lv(range(10), [3]),
        "level 1 (top of book)": lv([0], [0, 1, 2, 3]),
        "levels 2-5": lv(range(1, 5), [0, 1, 2, 3]),
        "levels 6-10 (deep book)": lv(range(5, 10), [0, 1, 2, 3]),
        "all prices": lv(range(10), [0, 2]),
        "all volumes": lv(range(10), [1, 3]),
    }


@torch.no_grad()
def permutation_importance(model, test_ds, n_samples=20000, batch_size=512, seed=0, device=None):
    """
    for each column group, swap those columns between random windows (so they no longer match
    the rest of their own window) and measure how much F1 falls, a big drop means the model needs them,
    the swap keeps each columns overall distribution, it only breaks its link to the label
    """
    device = device or get_device()
    model.eval().to(device)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(test_ds), size=min(n_samples, len(test_ds)), replace=False)
    X = torch.stack([test_ds[i][0] for i in idx])          # (n, 1, 100, 40) kept on CPU
    y = test_ds.targets()[idx]

    def score(Xb):
        preds = []
        for s in range(0, len(Xb), batch_size):
            preds.append(model(Xb[s:s + batch_size].to(device)).argmax(1).cpu())
        p = torch.cat(preds).numpy()
        m = compute_metrics(y, p)
        return m["f1_weighted"], m["f1_macro"]

    base_w, base_m = score(X)
    rows = {}
    perm = torch.from_numpy(rng.permutation(len(X)))
    for name, cols in feature_groups().items():
        Xp = X.clone()
        Xp[:, :, :, cols] = X[perm][:, :, :, cols]          # other windows values in these columns
        w, m = score(Xp)
        rows[name] = {"drop in weighted F1": base_w - w, "drop in macro F1": base_m - m}
    df = pd.DataFrame(rows).T.sort_values("drop in macro F1", ascending=False)
    df.index.name = f"shuffled group (baseline macro F1 {base_m:.1f})"
    return save_table(df, "permutation_importance")


# ---------------------------------------------------------------------------
# speed
# ---------------------------------------------------------------------------

@torch.no_grad()
def inference_timing(names, test_ds, device=None, batch_size=512, n_batches=20):
    """ms per window when batching, and latency for a single window (what a live system would see)"""
    device = device or get_device()
    rows = {}
    xb = torch.stack([test_ds[i][0] for i in range(batch_size)]).to(device)
    x1 = xb[:1]
    for n in names:
        try:
            model = load_trained(n, device)
        except FileNotFoundError:
            continue
        for _ in range(3):
            model(xb)                                   # warm-up, first calls are always slow
        if device.type == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(n_batches):
            model(xb)
        if device.type == "cuda":
            torch.cuda.synchronize()
        per_window = (time.perf_counter() - t) / (n_batches * batch_size) * 1000
        t = time.perf_counter()
        for _ in range(50):
            model(x1)
        if device.type == "cuda":
            torch.cuda.synchronize()
        single = (time.perf_counter() - t) / 50 * 1000
        rows[NICE.get(n, n)] = {"ms per window (batched)": per_window, "ms single window": single,
                                "windows per second": 1000 / per_window}
    df = pd.DataFrame(rows).T
    df.index.name = f"model ({device.type})"
    return save_table(df, "inference_timing", floatfmt="{:.3f}")


# ---------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------

def plot_training_curves(names):
    """train vs val loss per epoch for each neural model, one small panel each"""
    hist = {}
    for n in names:
        p = config.RESULTS_DIR / "histories" / f"{n}.json"
        if p.exists():
            hist[n] = json.load(open(p))
    if not hist:
        return
    fig, axes = plt.subplots(1, len(hist), figsize=(3.6 * len(hist), 3), squeeze=False)
    for ax, (n, h) in zip(axes[0], hist.items()):
        ep = np.arange(1, len(h["train_loss"]) + 1)
        ax.plot(ep, h["train_loss"], color=BLUE, lw=2, label="train")
        ax.plot(ep, h["val_loss"], color=ORANGE, lw=2, label="validation")
        best = int(np.argmin(h["val_loss"]))
        ax.scatter([best + 1], [h["val_loss"][best]], s=50, color=ORANGE, edgecolor="white", zorder=3)
        ax.set_title(NICE.get(n, n), fontsize=9)
        ax.set_xlabel("epoch")
    axes[0][0].set_ylabel("cross-entropy loss")
    axes[0][0].legend(frameon=False)
    save_fig(fig, "training_curves")


def plot_ladder(df, metric="f1_macro", name="comparison_ladder"):
    """horizontal bars, one per model, value written at the end of each bar"""
    fig, ax = plt.subplots(figsize=(6.5, 0.45 * len(df) + 1))
    vals = df[metric].values
    ax.barh(range(len(df)), vals, color=BLUE, height=0.6)
    for i, v in enumerate(vals):
        ax.text(v + 0.8, i, f"{v:.1f}", va="center", fontsize=9)
    ax.set_yticks(range(len(df)), df.index)
    ax.invert_yaxis()
    ax.set_xlim(0, max(100, vals.max() + 8))
    ax.set_xlabel(metric.replace("_", " ") + " (%) on test days 8-10")
    ax.grid(axis="y", visible=False)
    save_fig(fig, name)


def plot_confusion(probs, y, name="confusion_deeplob"):
    """row-normalized confusion matrix, each row shows where the true class ended up"""
    cm = confusion_matrix(y, probs.argmax(1), labels=[0, 1, 2], normalize="true") * 100
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=100)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm[i, j]:.1f}%", ha="center", va="center",
                    color="white" if cm[i, j] > 55 else "black", fontsize=10)
    ax.set_xticks(range(3), config.CLASS_NAMES)
    ax.set_yticks(range(3), config.CLASS_NAMES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046, label="% of true class")
    save_fig(fig, name)


def plot_permutation(df, name="permutation_importance"):
    col = "drop in macro F1"
    fig, ax = plt.subplots(figsize=(6.5, 0.4 * len(df) + 1))
    ax.barh(range(len(df)), df[col].values, color=BLUE, height=0.6)
    for i, v in enumerate(df[col].values):
        ax.text(v + 0.2, i, f"{v:.1f}", va="center", fontsize=9)
    ax.set_yticks(range(len(df)), df.index)
    ax.invert_yaxis()
    ax.set_xlabel("drop in macro F1 when shuffled (points)")
    ax.grid(axis="y", visible=False)
    save_fig(fig, name)


def plot_persistence(df, name="error_persistence"):
    sub = df.drop(index="all")
    fig, ax = plt.subplots(figsize=(5, 2.6))
    ax.barh(range(len(sub)), sub["accuracy"].values, color=BLUE, height=0.55)
    for i, (v, s) in enumerate(zip(sub["accuracy"].values, sub["share of test set (%)"].values)):
        ax.text(v + 1, i, f"{v:.1f}%  ({s:.0f}% of windows)", va="center", fontsize=9)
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
    ax.plot([lo, 100], [lo, 100], color=GRAY, lw=1, ls="--", label="perfect calibration")
    ax.set_xlabel("mean predicted confidence (%)")
    ax.set_ylabel("actual accuracy (%)")
    ax.legend(frameon=False)
    save_fig(fig, name)
