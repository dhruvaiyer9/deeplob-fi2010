# Attribution

## Research and data

- **DeepLOB**, Z. Zhang, S. Zohren, S. Roberts, "DeepLOB: Deep Convolutional Neural Networks for Limit Order Books", IEEE Transactions on Signal Processing, 2019, [arXiv:1808.03668](https://arxiv.org/abs/1808.03668). The model we reproduce and the Table II results we compare against.
- **Official DeepLOB code**, [zcakhaa/DeepLOB-Deep-Convolutional-Neural-Networks-for-Limit-Order-Books](https://github.com/zcakhaa/DeepLOB-Deep-Convolutional-Neural-Networks-for-Limit-Order-Books). Our DeepLOB layer settings (`src/models.py`) follow their PyTorch notebook, and our data loading reads the same files the same way. We also download FI-2010 from this repo.
- **FI-2010 dataset**, A. Ntakaris, M. Magris, J. Kanniainen, M. Gabbouj, A. Iosifidis, "Benchmark dataset for mid-price forecasting of limit order book data with machine learning methods", Journal of Forecasting, 2018.

## Libraries

PyTorch (models, training, mixed precision), scikit-learn (logistic regression baseline, metrics), NumPy and pandas (data handling, tables), Matplotlib (figures), Gradio (web app), nbformat (building the notebooks).

## AI-generated code

We used Claude (Anthropic) as a coding assistant. Every source file and notebook carries a header saying so.

**What was generated.** Claude drafted the first version of files in `src/`, `data/download_fi2010.py`, both notebooks and the first drafts of this file, `SETUP.md` and the README skeleton. Before any code was written we worked through the design with it piece by piece, the data format and labels, the leakage guards, the baseline ladder, the DeepLOB architecture and shapes, the training setup and the evaluation plan, so we understood and agreed on each choice first.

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

Sam:
- Ran the full evaluation (notebook 02) and checked every table and figure against the notebook's output. The first commit of the results was scrambled: .md files held CSV data, .csv files held tables from different analyses, tuning.csv had been overwritten by the prediction cache, and ablation.csv was empty. I restored the originals and re-extracted the correct files from the notebook's zip output, and checked each one again.
- One of my main changes is that the first round of results raised a question the original plan didn't answer: our plain LSTM matched DeepLOB on relative inputs, while the paper's LSTM was 17 points behind. Since the paper trained every model on raw inputs, I designed a follow-up experiment training the LSTM and MLP on raw inputs with the same settings as their relative-input versions. I added a training cell to notebook 01 and updated src/evaluate.py: new model names, input pairs and reproduction table rows, ordered so each raw result sits next to the paper's number. Then I re-ran the evaluation.
- Checked the raw-input training logs rather than relying only on test scores. The MLP's validation accuracy stayed at 63.4%, exactly the share of "flat" labels in the validation set, for every epoch, so it never learned. The LSTM only began to improve around epoch 15. This is why the README says the raw MLP never learns, and adds a caveat about the 15-epoch budget.
- Revised the README's conclusions as the evidence changed. The first draft said the paper's baselines were most likely undertrained; after the follow-up experiment showed raw inputs alone reproduce them, I rewrote it. I replaced a comparison of LSTM-relative against DeepLOB-raw, which changed two things at once, with controlled comparisons that vary only the inputs or only the architecture.
- Cross-checked every output quoted in the README against the outputs in the figures files in docs/figures/ and in the result files in docs/results/ for all evaluation runs.
- Corrected factual details: (1) The raw-input DeepLOB uses the learning rate from the authors' released code (0.0001). (2) Described the relative inputs accurately: prices are measured from the current mid-price in basis points divided by 10, and only volumes are z-scored. (3) Updated the speed numbers to the latest timing run, since GPU timings vary between runs.
