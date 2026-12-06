# Attribution

## Research and data

- **DeepLOB**, Z. Zhang, S. Zohren, S. Roberts, "DeepLOB: Deep Convolutional Neural Networks for Limit Order Books", IEEE Transactions on Signal Processing, 2019, [arXiv:1808.03668](https://arxiv.org/abs/1808.03668). The model we reproduce and the Table II results we compare against.
- **Official DeepLOB code**, [zcakhaa/DeepLOB-Deep-Convolutional-Neural-Networks-for-Limit-Order-Books](https://github.com/zcakhaa/DeepLOB-Deep-Convolutional-Neural-Networks-for-Limit-Order-Books). Our DeepLOB layer settings (`src/models.py`) follow their PyTorch notebook, and our data loading reads the same files the same way. We also download FI-2010 from this repo.
- **FI-2010 dataset**, A. Ntakaris, M. Magris, J. Kanniainen, M. Gabbouj, A. Iosifidis, "Benchmark dataset for mid-price forecasting of limit order book data with machine learning methods", Journal of Forecasting, 2018.

## Libraries

PyTorch (models, training, mixed precision), scikit-learn (logistic regression baseline, metrics), NumPy and pandas (data handling, tables), Matplotlib (figures), Gradio (web app), nbformat (building the notebooks).

## AI-generated code

We used Claude (Anthropic) as a coding assistant. Every source file and notebook carries a header saying so.

**What was generated.** Claude drafted the first version of every file in `src/`, `data/download_fi2010.py`, both notebooks (through `notebooks/make_notebooks.py`) and the first drafts of this file, `SETUP.md` and the README skeleton. Before any code was written we worked through the design with it piece by piece, the data format and labels, the leakage guards, the baseline ladder, the DeepLOB architecture and shapes, the training setup and the evaluation plan, so we understood and agreed on each choice first.

**Design decisions that came out of that process**
- Removing the double softmax present in the official PyTorch notebook.
- Detecting where one stock ends and the next begins inside each FI-2010 file (by the mid-price jump) so 100-event windows never mix two stocks, the official code does not do this.
- An embargo of k samples before the train/validation split, since labels average future prices.
- The relative-input preprocessing (`make_relative` in `src/data.py`). In early tests a plain LSTM on the raw inputs sat at the majority class for every epoch, while the same LSTM on relative inputs reached about 85% validation accuracy within 3 epochs, so we kept the raw run as the faithful reproduction and used relative inputs for every other model. On the full T4 run the raw-input DeepLOB did learn, but slowly, it sat on 'always flat' for 4 epochs and finished at 80.9% test accuracy vs 88.0% with relative inputs.
- Tuning three optimizer settings (the paper's, the official code's and default Adam) instead of assuming one.

**What we checked, changed and debugged**
<!-- TODO (both): write this honestly in your own words, this is graded (3 pts, "substantive account"). Examples of the kind of thing to list, keep only what is true:
- verified tensor shapes after each DeepLOB block against our own hand calculation
- checked the segment detection on the raw files (train file is ordered stock by stock across 7 days, test files are day by day)
- what broke on Colab and how we fixed it
- anything we changed in the plots, tables, app or training budget after seeing results
-->
