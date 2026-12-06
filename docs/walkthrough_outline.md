# Technical walkthrough outline (5-10 min total)

Screen-record with the code and figures open, no slides needed. Dhruva does part 1, Sam does part 2, then stitch the two clips. Aim for about 4 minutes each. Rubric reminders in brackets.

## Part 1, Dhruva (problem, data, model, training)

**0:00, the problem (30 s)**
What a limit order book is, the mid-price, the question (up / flat / down over the next k = 10 events), why it matters (market making, execution timing). The paper we reproduce and its headline number (84.47% accuracy, 83.40 weighted F1, Table II Setup 2).

**0:30, the data (60 s)** (open `src/data.py`)
- FI-2010, 5 Nasdaq Nordic stocks, 10 days, stored sideways (149 rows x time), we flip it and keep the 40 order book columns.
- How labels are built, the average of the next k mid-prices vs now, with a threshold, and the smoothing caveat.
- Windows of the last 100 snapshots, why history matters (same snapshot, opposite trends).
- Leakage guards, chronological split, windows never cross a stock boundary (`find_segments`, show the jump), embargo of k samples before the validation split.

**1:20, the input problem and our fix (40 s)** (open `make_relative` in `src/data.py`)
Raw prices look like 0.2680 and move by 0.0001 per tick on top of very different per-stock levels, so raw-input DeepLOB sat on 'always flat' for its first 4 epochs, learned slowly and finished about 7 points lower (80.9% vs 88.0% test accuracy). We express each price as its distance from the current mid-price in basis points and z-score volumes with train stats, no future information involved. Point to `docs/results/input_mode_comparison.md`.

**2:00, baselines (20 s)** (open `src/train.py` `fit_majority`, `fit_logistic`, `src/models.py` `MLP`)
The ladder, each rung adds one ingredient. MLP has about 1M parameters vs DeepLOB's 144k.

**2:20, DeepLOB (80 s)** (open `src/models.py` `DeepLOB`) [explaining the mechanism beyond surface level, 3 pts]
- Block 1, 1x2 stride 2 pairs price with volume (40 to 20 columns), 4x1 convs look a few events back.
- Block 2, pairs ask with bid at each level (20 to 10), tanh for signed imbalance signals.
- Block 3, 1x10 spans the whole depth (10 to 1).
- Shape trail (B,1,100,40) to (B,32,82,1).
- Inception, 3 parallel timescales, 192 channels. LSTM with 64 units reads 82 steps, last hidden state to a linear layer.
- The double softmax we removed from the official code.

**3:40, training (40 s)** (open `src/train.py` `train_model`, show `docs/results/tuning.md` and training curves)
Cross-entropy, Adam and the paper's odd eps = 1 (acts close to SGD with momentum), the 3-config tuning and which won, AMP + gradient clipping, ReduceLROnPlateau, early stopping, checkpoint/resume on Colab, what we changed vs the paper to fit a T4.

## Part 2, Sam (results, analysis, app)

**4:15, reproduction (45 s)** (open `docs/results/reproduction_k10.md`)
Our numbers vs the paper, the gap, and why (epochs, batch size, inception width, optimizer). Weighted vs macro averaging and why we report both.

**5:00, comparison ladder + ablation (60 s)**
What each jump tells us. Which part of DeepLOB carries the gain from the 2x2 grid.

**6:00, error analysis (60 s)**
Confusion matrix (up/down get confused with flat, rarely with each other). The persistence split, accuracy when the label just changed vs stayed the same, and what that says about FI-2010's smoothed labels. Confidence vs accuracy.

**7:00, OOD + interpretability (45 s)**
k = 10 model scored on longer horizons. Permutation importance, which parts of the book it relies on.

**7:45, the app (30 s)**
Quick replay, pick a day, scrub, show a correct and a wrong call.

**8:15, challenges and contributions (30 s)**
What was hard (reproducing without the paper's compute, leakage traps in FI-2010), where the technical contribution is (leakage-safe pipeline, fixed loss, tuning, full ablation and error analysis on top of the reproduction).
