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

Dhruva:
- Chose the direction: I wanted a finance project that Sam and I could reason about end to end, and suggested reproducing a published result instead of inventing a new problem, which led us to DeepLOB on FI-2010.
- Worked through the full design myself before anything was built (data format, labels, windowing, baselines, DeepLOB's layer shapes, training setup) and used Claude to check my reasoning and draft code for the parts we'd settled. I raised the look-ahead question myself, since the labels average the next k prices, and that's where the embargo before the validation split comes from. I'd seen a similar issue with moving-average warm-up rows in an earlier project, and separated the two: warm-up rows are dropped because the past is missing, the embargo is there because future prices would leak across the split.
- Reviewed every source file and edited the training notebook's comments and code to write it the way I understood it, replacing one-liners like dict unpacking and inline ternaries with plain loops and if/else, while keeping the behaviour the same.
- Ran the full training pipeline on a Colab T4 (about 3 hours) and set it up so the repo and every per-epoch checkpoint lived on Google Drive, so a disconnect would only cost the current epoch. This paid off when Colab reset the session after the run: I re-ran only the setup and data cells and the raw-input cell picked up its saved checkpoint instead of retraining 40 epochs.
- Checked the data pipeline on the full run instead of assuming it worked: segment detection found 5 stocks in the training file and 15 stock-days across the 3 test files, matching how FI-2010 is laid out, the class balance matched what we expected (about 60% flat in training and 71% in test, which is why we report macro F1), and printing the same window in both input modes showed the transform doing what we intended, raw level 1 prices around 0.17 that barely differ, versus about plus or minus 1.16 from the mid-price after make_relative.
- Read the optimizer tuning results before committing to the long run. The paper's listed setting (lr 0.01, eps 1) was clearly worst (val loss 0.497), while default Adam and the authors' released settings were close (0.398 vs 0.401), so we kept default Adam for the main model and used the authors' released settings for the raw-input reproduction to stay faithful to their setup. The main DeepLOB's best validation loss came at epoch 14 and early stopping ended it at epoch 22, so the saved model is the epoch 14 weights, not the last ones.
- Checked the raw-input DeepLOB's training log rather than just its final score. It predicted 'always flat' for its first 4 epochs (val accuracy stuck at 63.4%, the share of flat labels) before it started learning and reached 80.9% test accuracy, so I made sure the write-up describes raw inputs as learning slowly and landing lower, not failing to learn.

Sam:
- Ran the full evaluation (notebook 02) and checked every table and figure against the notebook's output. The first commit of the results was scrambled: .md files held CSV data, .csv files held tables from different analyses, tuning.csv had been overwritten by the prediction cache, and ablation.csv was empty. I restored the originals and re-extracted the correct files from the notebook's zip output, and checked each one again.
- One of my main changes is that the first round of results raised a question the original plan didn't answer: our plain LSTM matched DeepLOB on relative inputs, while the paper's LSTM was 17 points behind. Since the paper trained every model on raw inputs, I designed a follow-up experiment training the LSTM and MLP on raw inputs with the same settings as their relative-input versions. I added a training cell to notebook 01 and updated src/evaluate.py: new model names, input pairs and reproduction table rows, ordered so each raw result sits next to the paper's number. Then I re-ran the evaluation.
- Checked the raw-input training logs rather than relying only on test scores. The MLP's validation accuracy stayed at 63.4%, exactly the share of "flat" labels in the validation set, for every epoch, so it never learned. The LSTM only began to improve around epoch 15. This is why the README says the raw MLP never learns, and adds a caveat about the 15-epoch budget.
- Revised the README's conclusions as the evidence changed with follow ups and reruns.
- Cross-checked every output and number quoted in the README against the outputs in the figures files in docs/figures/ and in the result files in docs/results/ for all evaluation runs.
- Corrected factual details: (1) The raw-input DeepLOB uses the learning rate from the authors' released code (0.0001), not the published value in paper. (2) Described the relative inputs accurately: prices are measured from the current mid-price in basis points divided by 10, and only volumes are z-scored. (3) Updated the speed numbers to the latest timing run, since GPU timings vary between runs.
