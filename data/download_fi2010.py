# AI attribution: drafted with Claude (Anthropic) as a coding assistant, then reviewed, modified, and tested by Dhruva and Sam
"""
downloads FI-2010 (the exact copy the DeepLOB authors used) into data/raw

run from the repo root,   python data/download_fi2010.py
source dataset, Ntakaris et al. 2018 (J. of Forecasting), originally hosted on Fairdata (etsin.fairdata.fi)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # so 'src' imports work from anywhere

from src.data import download_fi2010

if __name__ == "__main__":
    download_fi2010()
