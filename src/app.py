# AI attribution: drafted with Claude (Anthropic) as a coding assistant, then reviewed, modified, and tested by Dhruva and Sam
# app, gradio replay of the test days through deeplob
# pick day + stock, slide through time, shows the book now, mid price (seen + next k), model probs vs actual
# run from repo root
#   python -m src.app            local, http://127.0.0.1:7860
#   python -m src.app --share    colab, prints a public link

import argparse
import json

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import torch

from src import config
from src.data import _stack_files, make_relative, mid_price
from src.train import get_device, load_trained

BLUE = "#257de0"
ORANGE = "#f47230"
GRAY = "#9c9c9c"
K = 10                                  # horizon the model was trained on
K_INDEX = config.HORIZONS.index(K)

# load model + test days once at startup
DEVICE = get_device()
MODEL = load_trained("deeplob_rel", DEVICE)        # deeplob on relative inputs
with open(config.MODELS_DIR / "input_stats.json") as f:
    stats = json.load(f)
VOL_MEAN = torch.tensor(stats["vol_mean"])
VOL_STD = torch.tensor(stats["vol_std"])
LOB, LABELS, SEG = _stack_files(config.TEST_FILES)
MID = mid_price(LOB)

# 1 dropdown entry per stock-day, each test file has 5 stocks back to back
SEGMENTS = {}
for s in np.unique(SEG):
    rows = np.where(SEG == s)[0]
    day = 8 + int(s) // 5
    stock = int(s) % 5 + 1
    SEGMENTS[f"Day {day}, stock {stock}"] = (rows[0], rows[-1])


def abs_label(v, pos):
    # no minus sign on the bid side
    return f"{abs(v):.2f}"


@torch.no_grad()
def show(segment, position):
    start, stop = SEGMENTS[segment]
    # need a full window behind t and k events after it
    first = start + config.WINDOW - 1
    last = stop - K
    t = int(first + position * (last - first))

    # predict
    window = torch.from_numpy(LOB[t - config.WINDOW + 1: t + 1])
    window = make_relative(window, VOL_MEAN, VOL_STD)
    x = window.view(1, 1, config.WINDOW, -1).to(DEVICE)
    probs = torch.softmax(MODEL(x).float(), dim=1)[0].cpu().numpy()
    truth = int(LABELS[t, K_INDEX])
    pred = int(probs.argmax())

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), gridspec_kw={"width_ratios": [1, 1.6, 1]})

    # panel 1, book now, bids left, asks right
    ax = axes[0]
    levels = np.arange(1, 11)
    ask_v = LOB[t, 1::4]
    bid_v = LOB[t, 3::4]
    ax.barh(levels, -bid_v, color=BLUE, height=0.7, label="bid volume")
    ax.barh(levels, ask_v, color=ORANGE, height=0.7, label="ask volume")
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(levels)
    ax.invert_yaxis()
    ax.set_ylabel("level (1 = best price)")
    ax.set_xlabel("volume (normalized), bids left, asks right")
    ax.set_title("order book now")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(abs_label))
    ax.legend(frameon=False, fontsize=8, loc="best")

    # panel 2, mid price the model saw + next k events
    ax = axes[1]
    past = np.arange(-config.WINDOW + 1, 1)
    fut = np.arange(0, K + 1)
    ax.plot(past, MID[t - config.WINDOW + 1: t + 1], color=BLUE, lw=2, label="what the model sees")
    ax.plot(fut, MID[t: t + K + 1], color=ORANGE, lw=2, label=f"next {K} events (hidden from model)")
    ax.axvline(0, color=GRAY, ls="--", lw=1)
    ax.set_xlabel("events relative to now")
    ax.set_ylabel("mid-price (normalized)")
    ax.set_title("mid-price")
    ax.legend(frameon=False, fontsize=8)

    # panel 3, prediction, predicted class in blue
    ax = axes[2]
    colors = []
    for i in range(3):
        if i == pred:
            colors.append(BLUE)
        else:
            colors.append(GRAY)
    bars = ax.bar(config.CLASS_NAMES, probs * 100, color=colors, width=0.6)
    for i in range(3):
        b = bars[i]
        ax.text(b.get_x() + b.get_width() / 2, probs[i] * 100 + 2, f"{probs[i]:.0%}", ha="center", fontsize=9)
    ax.set_ylim(0, 110)
    ax.set_ylabel("probability (%)")
    ax.set_title(f"DeepLOB says {config.CLASS_NAMES[pred]}, actual {config.CLASS_NAMES[truth]}")

    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()

    if pred == truth:
        verdict = "correct"
    else:
        verdict = "wrong"
    text = (f"**Prediction: {config.CLASS_NAMES[pred]}** ({probs[pred]:.0%} confident), "
            f"**actual: {config.CLASS_NAMES[truth]}**, so the model was **{verdict}** here.")
    return fig, text


def build_app():
    with gr.Blocks(title="DeepLOB, order book replay") as demo:
        gr.Markdown("# DeepLOB order book replay\nReplays the held-out test days (days 8-10 of FI-2010) "
                    f"and shows what the model predicts for the mid-price over the next {K} events.")
        with gr.Row():
            seg = gr.Dropdown(list(SEGMENTS), value=list(SEGMENTS)[0], label="test day and stock")
            pos = gr.Slider(0, 1, value=0.5, step=0.001, label="position in the trading day")
        plot = gr.Plot()
        verdict = gr.Markdown()
        # redraw when either input changes + on load
        seg.change(show, [seg, pos], [plot, verdict])
        pos.change(show, [seg, pos], [plot, verdict])
        demo.load(show, [seg, pos], [plot, verdict])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true", help="public link (needed on colab)")
    args = ap.parse_args()
    build_app().launch(share=args.share)
