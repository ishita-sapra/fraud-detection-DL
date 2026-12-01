"""URL-only dataset for the RNN / transformer URL models: the repo's own build_kaggle_clean
(src/qrfraud/data.py) with the iteration-1 settings (20,000 URLs per class, split seed 0).

Cleaning (repo): scheme and leading 'www.' stripped (normalize_url), printable ASCII of length 4-200,
strings that occur under both labels dropped, duplicates removed, class-balanced sample, group split
70/15/15 (each URL is its own group). The repo also renders a QR image per URL; the URL models do not
use it, so the image cache is written at a tiny size (QRF_IMG_SIZE=32) only to keep disk use low.
Output: data/processed/kaggle_clean/manifest.parquet
"""
import os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
os.environ.setdefault("QRF_DATA", str(HERE.parents[1] / "data"))
os.environ["QRF_IMG_SIZE"] = "32"
sys.path.insert(0, str(HERE.parents[1] / "src"))  # the repo's own src/qrfraud
if __name__ == "__main__":
    from qrfraud import data as D
    D.build_kaggle_clean(per_class=20000, seed=0)
