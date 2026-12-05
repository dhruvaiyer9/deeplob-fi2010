# AI attribution: drafted with Claude (Anthropic) as a coding assistant, then reviewed, modified, and tested by Dhruva and Sam
"""builds the two project notebooks from plain python, run with  python notebooks/make_notebooks.py"""

from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).parent


def md(s):
    return nbf.v4.new_markdown_cell(s.strip())


def code(s):
    return nbf.v4.new_code_cell(s.strip())


SETUP = '''
# ---- setup, run this first every time you (re)connect ----
# paste your GitHub repo link here once
REPO_URL = "https://github.com/YOUR-USERNAME/YOUR-REPO.git"

import os, sys, subprocess
from google.colab import drive
drive.mount("/content/drive")

# the repo lives on Google Drive so checkpoints and results survive a Colab disconnect
WORK = "/content/drive/MyDrive/ece386_deeplob"
if not os.path.exists(WORK):
    subprocess.run(["git", "clone", REPO_URL, WORK], check=True)
os.chdir(WORK)
sys.path.insert(0, WORK)

# the raw data is big and re-downloads in seconds, so it goes on the fast local disk, not Drive
os.environ["FI2010_DATA_DIR"] = "/content/fi2010"
subprocess.run(["pip", "install", "-q", "-r", "requirements.txt"], check=True)

import torch
print("working in", os.getcwd())
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE, switch Runtime > Change runtime type > T4 GPU")
'''

# ---------------------------------------------------------------------------
# notebook 1, training (Dhruva)
# ---------------------------------------------------------------------------

train_cells = [
    md("""
# 01, Training (Dhruva)
**Reproducing DeepLOB (Zhang, Zohren & Roberts, IEEE TSP 2019) on FI-2010, Setup 2, horizon k = 10**

This notebook trains every model in the project and saves them to `models/`, Sam's notebook (`02_evaluate_results.ipynb`) only loads them.

Two input modes, same windows and labels
- **raw**, FI-2010 numbers exactly as the paper feeds them
- **relative** (our preprocessing), prices as distance from the current mid-price in basis points, volumes z-scored with train stats. In our tests models on raw inputs never left the 'always flat' plateau, the relative inputs fix that (see `make_relative` in `src/data.py`)

| Step | What | Rough T4 time |
|---|---|---|
| 1 | Download FI-2010, build windows | 2 min |
| 2 | Majority + logistic regression baselines | 1 min |
| 3 | DeepLOB on relative inputs, tune the optimizer (3 configs), then train the winner | 25-35 min |
| 4 | MLP and plain LSTM (comparison ladder) | 10 min |
| 5 | Ablations, DeepLOB without inception / without LSTM / CNN only | 25-35 min |
| 6 | DeepLOB on raw inputs, the faithful paper setup | 20-30 min |
| 7 | Quick look at the results | 1 min |
| 8 | Zip outputs for Sam | 1 min |

The most important results come first, so if time runs out, lower the epoch numbers below rather than skipping steps.

**If Colab disconnects**, reconnect, run the setup cell and the data cell, then rerun the step you were on, every run resumes from its last finished epoch.
"""),
    md("## 0, Setup\nRuntime > Change runtime type > **T4 GPU** first, then run this cell."),
    code(SETUP),
    code('''
# ---- training budget, lower these if you're short on time ----
TUNE_EPOCHS = 4        # short run per optimizer config, just to pick a winner
MAIN_EPOCHS = 30       # the winner keeps training up to this (early stopping often ends it sooner)
COMPARE_EPOCHS = 15    # MLP and plain LSTM
ABLATION_EPOCHS = 20   # each ablation variant
REPRO_EPOCHS = 40      # DeepLOB on raw inputs (paper setup), the authors' notebook ran 50
K = 10                 # prediction horizon for the main reproduction
'''),

    md("## 1, Data\nDownloads the authors' copy of FI-2010, flips each file so rows are moments in time, keeps the 40 order book columns, and builds 100-row windows that never cross a stock boundary. Last 20% of days 1-7 is validation (with a k-sample embargo), days 8-10 are test. Built twice, once per input mode."),
    code('''
import torch
from src import config
from src.data import download_fi2010, build_datasets

download_fi2010()
train_raw, val_raw, test_raw = build_datasets(k=K, input_mode="raw")
train_ds, val_ds, test_ds = build_datasets(k=K, input_mode="relative", verbose=False)

i = len(train_raw) // 2                     # any window, the middle one is fine
x_raw, y = train_raw[i]
x_rel, _ = train_ds[i]
print("window shape", tuple(x_raw.shape), " label", config.CLASS_NAMES[int(y)])
print("current snapshot, level 1, raw      ", x_raw[0, -1, :4].numpy().round(4))
print("current snapshot, level 1, relative ", x_rel[0, -1, :4].numpy().round(3))
'''),

    md("## 2, Baselines (rungs 0 and 1)\nMajority class = always predict the most common class. Logistic regression = linear model on only the current snapshot (40 numbers), no history, fitted on both input modes."),
    code('''
from src.train import fit_majority, fit_logistic
fit_majority(train_ds)
fit_logistic(train_raw, name="logistic")
fit_logistic(train_ds, name="logistic_rel")
'''),

    md("## 3, DeepLOB, tune the optimizer, then train the winner\nThree Adam configs (paper: lr 0.01 with eps = 1, the authors' PyTorch notebook: lr 1e-4, default: lr 1e-3) each get a short run, the one with the lowest validation loss keeps training up to `MAIN_EPOCHS` and is saved as `deeplob_rel`."),
    code('''
import pandas as pd
from src.train import train_model, promote
from src.evaluate import save_table

tuning = {}
for cfg_name, opt in config.OPTIM_CONFIGS.items():
    h = train_model(f"deeplob_tune_{cfg_name}_rel", train_ds, val_ds, {**opt, "epochs": TUNE_EPOCHS})
    n = TUNE_EPOCHS                              # compare everyone at the same epoch, even after the winner trains longer
    tuning[cfg_name] = {"lr": opt["lr"], "eps": opt["eps"], "best val loss": min(h["val_loss"][:n]),
                        "val accuracy": 100 * h["val_acc"][n - 1], "val weighted F1": 100 * h["val_f1"][n - 1]}

tuning = pd.DataFrame(tuning).T
tuning.index.name = f"config ({TUNE_EPOCHS} epochs each)"
save_table(tuning, "tuning", floatfmt="{:.4g}")
WINNER = tuning["best val loss"].astype(float).idxmin()
print(tuning)
print("winner:", WINNER)
'''),
    code('''
# keep training the winner (resumes from its tuning run, so nothing is wasted)
train_model(f"deeplob_tune_{WINNER}_rel", train_ds, val_ds, {**config.OPTIM_CONFIGS[WINNER], "epochs": MAIN_EPOCHS})
promote(f"deeplob_tune_{WINNER}_rel", "deeplob_rel")
'''),

    md("## 4, Comparison ladder, MLP and plain LSTM\nSame data, splits and inputs, standard Adam (lr 1e-3), dropout 0.3."),
    code('''
for name in ["mlp_rel", "lstm_rel"]:
    train_model(name, train_ds, val_ds, {"lr": 1e-3, "eps": 1e-8, "epochs": COMPARE_EPOCHS})
'''),

    md("## 5, Ablations (2 x 2 grid)\nSame optimizer as the DeepLOB winner, so the only thing that changes is the architecture."),
    code('''
for name in ["deeplob_no_inception_rel", "deeplob_no_lstm_rel", "deeplob_cnn_only_rel"]:
    train_model(name, train_ds, val_ds, {**config.OPTIM_CONFIGS[WINNER], "epochs": ABLATION_EPOCHS})
'''),

    md("## 6, DeepLOB on raw inputs, the faithful paper setup\nExactly the paper's inputs with the authors' PyTorch settings (Adam, lr 1e-4). This is the reproduction attempt, if it stays on the flat plateau that is a result too, compare it with step 3."),
    code('''
train_model("deeplob", train_raw, val_raw, {**config.OPTIM_CONFIGS["official_lr1e-4"], "epochs": REPRO_EPOCHS})
'''),

    md("## 7, Quick look\nTraining curves plus the headline test numbers, the full evaluation is in Sam's notebook."),
    code('''
from IPython.display import Image, display
from src import evaluate as ev
from src.train import load_trained, predict

ev.plot_training_curves(["deeplob_rel", "deeplob", "mlp_rel", "lstm_rel",
                         "deeplob_no_inception_rel", "deeplob_no_lstm_rel", "deeplob_cnn_only_rel"])
display(Image(str(config.FIG_DIR / "training_curves.png")))

for name, ds in [("deeplob_rel", test_ds), ("deeplob", test_raw)]:
    try:
        probs = predict(load_trained(name), ds)
    except FileNotFoundError:
        continue
    m = ev.compute_metrics(ds.targets(), probs.argmax(1))
    print(f"{name:12s} test, accuracy {m['accuracy']:.2f}, weighted F1 {m['f1_weighted']:.2f}, macro F1 {m['f1_macro']:.2f}")
print("paper (Table II, k=10), accuracy 84.47, weighted F1 83.40")
'''),

    md("## Optional, other horizons\nOnly if you have spare GPU time, trains DeepLOB (relative inputs) for k = 20 and k = 50 so Sam can add them to the reproduction table."),
    code('''
RUN_EXTRA_HORIZONS = False
if RUN_EXTRA_HORIZONS:
    for k in [20, 50]:
        tr_k, va_k, _ = build_datasets(k=k, input_mode="relative")
        train_model(f"deeplob_k{k}_rel", tr_k, va_k, {**config.OPTIM_CONFIGS[WINNER], "epochs": MAIN_EPOCHS})
'''),

    md("## 8, Hand off to Sam\nEverything is already saved in the repo folder on Drive. This zips the bits that go into git (best weights, baseline files, input stats, tables, histories, figures) so you can also commit them from your laptop."),
    code('''
import shutil, glob, os
from google.colab import files
os.makedirs("/content/handoff/models", exist_ok=True)
for f in glob.glob("models/*_best.pt") + glob.glob("models/*.json") + glob.glob("models/*.pkl"):
    shutil.copy(f, "/content/handoff/models/")
shutil.copytree("docs", "/content/handoff/docs", dirs_exist_ok=True)
shutil.make_archive("/content/training_outputs", "zip", "/content/handoff")
files.download("/content/training_outputs.zip")
'''),
]

# ---------------------------------------------------------------------------
# notebook 2, evaluation (Sam)
# ---------------------------------------------------------------------------

eval_cells = [
    md("""
# 02, Evaluation (Sam)
Loads the models Dhruva trained (no retraining, everything here takes minutes) and produces every table in `docs/results/` and every figure in `docs/figures/`.

| Step | What | Rubric item it supports |
|---|---|---|
| 1 | Comparison ladder, majority to DeepLOB | Compare multiple architectures, 3+ metrics |
| 2 | Reproduction table vs the paper | Reproduced published results |
| 3 | Raw vs relative inputs | Preprocessing with evidence of impact, normalization |
| 4 | Ablation grid | Ablation study |
| 5 | Confusion matrix, persistence and confidence analysis | Error analysis |
| 6 | Horizon transfer (k = 10 model on k = 20/50/100) | Out-of-distribution analysis |
| 7 | Permutation importance | Interpretability |
| 8 | Inference timing | Inference time |
| 9 | The web app | Deployed web application |
"""),
    md("## 0, Setup\nRuntime > Change runtime type > **T4 GPU** (CPU also works, just slower). Make sure Dhruva's trained models are in `models/` (pull the repo or unzip `training_outputs.zip` into it)."),
    code(SETUP),
    code('''
from IPython.display import Image, Markdown, display
from src import config
from src import evaluate as ev
from src.data import download_fi2010, build_datasets
from src.train import load_trained

def show_table(name):
    display(Markdown((config.RESULTS_DIR / f"{name}.md").read_text()))

def show_fig(name):
    display(Image(str(config.FIG_DIR / f"{name}.png")))

download_fi2010()
_, _, test_raw = build_datasets(k=10, input_mode="raw", verbose=False)
_, _, test_ds = build_datasets(k=10, input_mode="relative")
test_sets = {"raw": test_raw, "relative": test_ds}
y = test_ds.targets()                       # labels are identical in both modes
preds = ev.get_predictions(ev.ALL_MODELS, test_sets)
'''),

    md("## 1, Comparison ladder\nEach rung adds one ingredient, current book (logistic), history (MLP), time order (LSTM), structure (DeepLOB). Look at macro F1, accuracy alone is inflated by the ~70% flat class."),
    code('''
ladder = ev.comparison_table(preds, y)
ev.plot_ladder(ladder, "f1_macro")
show_table("comparison_ladder")
show_fig("comparison_ladder")
'''),

    md("## 2, Reproduction vs the paper (Table II, Setup 2)\nWeighted averages, same as the paper. Write down every gap and the likely reason for the README."),
    code('''
ev.reproduction_table(preds, y, k=10)
show_table("reproduction_k10")
show_table("tuning")
'''),
    code('''
# only if Dhruva ran the optional extra horizons
for k in [20, 50]:
    name = f"deeplob_k{k}_rel"
    if (config.MODELS_DIR / f"{name}_best.pt").exists():
        _, _, te_k = build_datasets(k=k, input_mode="relative", verbose=False)
        p_k = ev.get_predictions([name], {"relative": te_k}, cache_name=f"test_predictions_k{k}")
        ev.reproduction_table(p_k, te_k.targets(), k=k, rows=[("DeepLOB", name, "DeepLOB (ours, relative inputs)")])
        show_table(f"reproduction_k{k}")
'''),

    md("## 3, Raw vs relative inputs\nSame models, same windows, only the input preprocessing changes. This is the evidence for our preprocessing step."),
    code('''
inp = ev.input_mode_table(preds, y)
ev.plot_ladder(inp, "f1_macro", name="input_mode_comparison")
show_table("input_mode_comparison")
show_fig("input_mode_comparison")
'''),

    md("## 4, Ablation\nWhich part of DeepLOB carries the gain, the multi-timescale inception module, the LSTM memory, or both."),
    code('''
ev.ablation_table(preds, y)
show_table("ablation")
ev.plot_training_curves(["deeplob_rel", "deeplob", "mlp_rel", "lstm_rel",
                         "deeplob_no_inception_rel", "deeplob_no_lstm_rel", "deeplob_cnn_only_rel"])
show_fig("training_curves")
'''),

    md("## 5, Error analysis\nConfusion matrix, then the key test, accuracy when the label is the same as one moment earlier vs when it just changed. FI-2010 labels are smoothed, so a big gap means the model mostly rides persistence and turning points are the hard part. Last, is the model right more often when it is more confident."),
    code('''
p = preds[ev.BEST]
ev.plot_confusion(p, y)
show_fig("confusion_deeplob")

pers = ev.persistence_analysis(p, test_ds)
ev.plot_persistence(pers)
show_table("error_persistence")
show_fig("error_persistence")

conf = ev.confidence_analysis(p, y)
ev.plot_confidence(conf)
show_table("error_confidence")
show_fig("error_confidence")
'''),

    md("## 6, Out of distribution, horizon transfer\nThe model only ever saw k = 10 labels, how well does it do when scored against longer horizons."),
    code('''
ev.horizon_transfer(p, test_ds)
show_table("ood_horizon_transfer")
'''),

    md("## 7, Interpretability, permutation importance\nShuffle one group of order book columns between windows and see how much F1 drops."),
    code('''
pi = ev.permutation_importance(load_trained(ev.BEST), test_ds, n_samples=20000)
ev.plot_permutation(pi)
show_table("permutation_importance")
show_fig("permutation_importance")
'''),

    md("## 8, Inference time"),
    code('''
ev.inference_timing(["deeplob_rel", "mlp_rel", "lstm_rel", "deeplob_cnn_only_rel"], test_ds)
show_table("inference_timing")
'''),

    md("## 9, Web app\nStarts the Gradio replay app and prints a public link, screen-record it for the demo video. Stop the cell when done."),
    code('''
!python -m src.app --share
'''),

    md("## 10, Save\nEverything is already in `docs/` inside the repo on Drive, this zips it in case you'd rather commit from your laptop."),
    code('''
import shutil
from google.colab import files
shutil.make_archive("/content/eval_outputs", "zip", "docs")
files.download("/content/eval_outputs.zip")
'''),
]


def write(cells, name):
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata = {"accelerator": "GPU", "colab": {"provenance": []},
                   "kernelspec": {"display_name": "Python 3", "name": "python3"}}
    nbf.write(nb, HERE / name)
    print("wrote", name)


if __name__ == "__main__":
    write(train_cells, "01_train_models.ipynb")
    write(eval_cells, "02_evaluate_results.ipynb")
