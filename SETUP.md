# Setup

Everything runs in Google Colab on a free T4 GPU, no API keys or accounts are needed beyond a Google account. It also runs locally (CPU works for evaluation and the app, training on CPU is very slow).

## Option A, Google Colab (recommended, how we ran it)

1. Open `notebooks/02_evaluate_results.ipynb` in Colab (File > Open notebook > GitHub, paste this repo's URL).
2. Runtime > Change runtime type > **T4 GPU**.
3. In the first code cell set `REPO_URL` to this repo's URL, then run all cells. The setup cell mounts Google Drive, clones the repo into `MyDrive/ece386_deeplob`, installs `requirements.txt` and downloads FI-2010 (about 56 MB zipped) automatically.
4. The trained weights are already in `models/`, so notebook 02 only evaluates, it finishes in a few minutes and regenerates every table in `docs/results/` and figure in `docs/figures/`.
5. The last cells start the web app with a public `gradio.live` link.

To retrain everything from scratch, run `notebooks/01_train_models.ipynb` the same way (about 1.5 to 2 hours on a T4). Every run checkpoints each epoch to Drive, so after a disconnect you rerun the setup cell and the interrupted step and it resumes.

## Option B, local machine

```bash
git clone <https://github.com/dhruvaiyer9/deeplob-fi2010/>
cd <deeplob-fi2010>
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python data/download_fi2010.py                          # downloads + unzips FI-2010 into data/raw
```

Then

```bash
# web app with the included trained model, opens http://127.0.0.1:7860
python -m src.app

# or open the notebooks with Jupyter (skip the Colab setup cell and run from the repo root)
jupyter notebook notebooks/
```

## Data

FI-2010 (Ntakaris et al., 2018) is public. `src/data.py` downloads the exact copy the DeepLOB authors used from their GitHub repo, the `NoAuction`, decimal-precision normalized files, Setup 2 split (days 1-7 train, days 8-10 test). Nothing needs to be downloaded by hand.

## Requirements

Python 3.10+, PyTorch 2.1+, numpy, pandas, scikit-learn, matplotlib, gradio (see `requirements.txt`).
