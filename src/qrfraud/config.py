"""Paths and run profiles. Select a profile with QRF_PROFILE=smoke|fast|full (default: fast)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(os.environ.get("QRF_ROOT", Path(__file__).resolve().parents[2]))
DATA = Path(os.environ.get("QRF_DATA", ROOT / "data"))
RAW = DATA / "raw"
PROC = DATA / "processed"
RESULTS = Path(os.environ.get("QRF_RESULTS", ROOT / "results"))

IMG_SIZE = int(os.environ.get("QRF_IMG_SIZE", 224))  # [FuseX-v2 extension] default 224 unchanged; FuseX uses 138 (2 px per QR module)
BANGLA_URLS = {
    "README.txt": "d7bf76d5-5e42-48ad-99d2-9b116e6b2d74",
    "metadata.csv": "618de5cc-e12e-4d33-a479-9d133c874dd6",
    "benign.zip": "4436ac91-2104-41a6-a844-e920bcac2cb7",
    "malicious.zip": "06d05641-d377-489a-8894-035d054df568",
}
BANGLA_BASE = "https://data.mendeley.com/public-files/datasets/pz95pr8pyd/files/{}/file_downloaded"
KAGGLE_QR = "samahsadiq/benign-and-malicious-qr-codes"
KAGGLE_URLS = "samahsadiq/benign-and-malicious-urls"


@dataclass
class Profile:
    name: str
    kaggle_per_class: int          # Kaggle-raw and Kaggle-clean size per class
    bangla_groups: int | None      # number of twin pairs used (None = all 25k)
    epochs_img: int
    epochs_payload: int
    epochs_fusion: int
    batch_size: int
    hard_split_groups: int         # train-set cap (pairs) for LOAO / LOPO runs
    epochs_hard: int
    run_vit: bool = True
    seeds: list[int] = field(default_factory=lambda: [0])
    num_workers: int = 2


PROFILES = {
    "smoke": Profile("smoke", 300, 300, 1, 1, 1, 32, 200, 1, run_vit=True, num_workers=0),
    "fast": Profile("fast", 20000, None, 5, 10, 5, 128, 6000, 3),
    "full": Profile("full", 20000, None, 8, 15, 8, 128, 12000, 5, seeds=[0, 1, 2]),
}


def get_profile() -> Profile:
    return PROFILES[os.environ.get("QRF_PROFILE", "fast")]
