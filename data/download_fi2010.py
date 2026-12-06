# AI attribution: drafted with Claude (Anthropic) as a coding assistant, then reviewed, modified, and tested by Dhruva and Sam
# downloads fi-2010 (authors copy) into data/raw
# run from repo root,  python data/download_fi2010.py
# dataset, Ntakaris et al. 2018 (J. of Forecasting), originally on Fairdata (etsin.fairdata.fi)

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # so 'src' imports work

from src.data import download_fi2010

if __name__ == "__main__":
    download_fi2010()
