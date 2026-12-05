# Self-assessment evidence list (for filling in the template)

Category 1 allows 15 claims. These are the 15 we recommend, highest value first, with the evidence pointer to copy into the template. Points add up to about 104 against the 73 cap, so a few rejected claims still leave full marks. Items 3 and 5 are the shaky ones (3 is debatable, 5 may be seen as the same piece of work as 4), even if all three are rejected the rest is about 80, still over the cap. If our DeepLOB beats the paper's 83.40 weighted F1, also claim "Demonstrated improved performance over baseline from published paper" (10 pts, evidence `docs/results/reproduction_k10.md`). Check each pointer still matches before submitting (line numbers change if code is edited, so these point to functions and notebook sections).

| # | Rubric item | Pts | Evidence pointer |
|---|---|---|---|
| 1 | Reproduced quantitative results from a published paper with documented validation | 10 | `docs/results/reproduction_k10.md`, README Evaluation > Reproduction + Deviations, notebook 02 section 2 |
| 2 | Deployed model as a functional web application with UI | 10 | `src/app.py`, notebook 02 section 8, demo video |
| 3 | Designed / implemented architecture combining multiple paradigms (CNN + inception + LSTM) | 10 | `src/models.py` class `DeepLOB`, walkthrough. *Risky, we implemented it from the paper rather than designing it. If you would rather be safe, swap for "Applied a distinct model architecture for other modalities (LSTM for temporal modeling)" 7 pts* |
| 4 | Applied ML to time-series forecasting | 7 | whole project, `src/data.py` windowing, notebook 01 |
| 5 | Applied ML to a specialized domain not covered above (market microstructure / finance) | 7 | README What it Does, `src/data.py` docstrings, demo video |
| 6 | Compared multiple model architectures quantitatively with controlled setup | 7 | `docs/results/comparison_ladder.md`, `docs/figures/comparison_ladder.png`, notebook 02 section 1 |
| 7 | Ablation study varying at least two independent design choices | 7 | `docs/results/ablation.md`, `src/models.py` `DeepLOB(use_inception, use_lstm)`, models named `*_rel`, notebook 02 section 3 |
| 8 | Error analysis with visualization and discussion of failure cases | 7 | `src/evaluate.py` `persistence_analysis`, `confidence_analysis`, `docs/figures/confusion_deeplob.png`, `error_persistence.png`, notebook 02 section 4 |
| 9 | Interpretable model design or explainability analysis | 7 | `src/evaluate.py` `permutation_importance`, `docs/figures/permutation_importance.png`, notebook 02 section 6 |
| 10 | Preprocessing pipeline addressing two data quality challenges with evidence | 7 | `src/data.py` `make_relative` (raw prices unusable for learning, evidence in `docs/results/input_mode_comparison.md`) and `find_segments` + embargo in `build_datasets` (windows mixing two stocks, label leakage across the split) |
| 11 | Systematic hyperparameter tuning (3+ configs) | 5 | `docs/results/tuning.md`, `src/config.py` `OPTIM_CONFIGS`, notebook 01 section 3 |
| 12 | Regularization, at least two of L2 / dropout / early stopping | 5 | `src/train.py` `DEFAULT_TRAIN_CFG` (weight_decay, patience), dropout in `src/models.py` `MLP` / `PlainLSTM` |
| 13 | Analyzed edge cases or out-of-distribution examples | 5 | `src/evaluate.py` `horizon_transfer`, `docs/results/ood_horizon_transfer.md`, notebook 02 section 5 |
| 14 | Documented at least two iterations of model improvement driven by evaluation | 5 | tuning > winner, ladder rungs, README Evaluation. *Write this up as iterations in the README for it to count* |
| 15 | Both qualitative and quantitative evaluation with discussion | 5 | all tables + app replay examples + error analysis discussion in README |

**Spare items if any of the above get rejected or you want to swap** (3 pts each unless noted): training curves (`docs/figures/training_curves.png`), DataLoader with batching and shuffling (`src/train.py` `train_model`), baseline model (`fit_majority`, `fit_logistic`), properly normalized inputs (`make_relative`, volume z-scoring with train stats), train/val/test split documented (`src/data.py` `build_datasets`), learning rate scheduling (ReduceLROnPlateau in `train_model`), batch normalization (`src/models.py` `conv_unit`), gradient clipping + mixed precision (`train_model`), GPU training (notebook 01), inference time measured (`docs/results/inference_timing.md`), three or more metrics (`compute_metrics`), modular code (`src/`).

**Demonstrating Understanding (3 pts each, claim all three)**
- Explained a pretrained / used model's mechanism beyond surface level, technical walkthrough timestamps for the DeepLOB blocks.
- Documented a design decision between ML approaches with evidence, e.g. optimizer choice (`docs/results/tuning.md`) or accuracy vs latency (`docs/results/inference_timing.md`).
- Substantive AI usage account in `ATTRIBUTION.md`.

Categories 2 and 3, tick every item, they are all covered once the README TODOs, videos and reflection are done.
