"""Stage 1+2 of the FuseX v2 workflow: run the team's finalised GitHub data pipeline
(src/qrfraud/data.py at commit f31d538) on BanglaQR-Quish v2.

    python run_pipeline.py

Environment set here (not code changes): QRF_DATA=<dl_project>/data, QRF_IMG_SIZE=138.
Outputs (intermediate, written by the repo's own _write):
    data/processed/banglaqr/                  cleaned + decoded + split + cached (all 50k)
    data/processed/banglaqr_neutral/          test split neutralised (original repo behaviour)
    data/processed/banglaqr_neutral_val/      val split neutralised (same procedure)
    data/processed/banglaqr_neutral_train/    train URL-injection rows neutralised (same procedure)
"""
import os, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
os.environ.setdefault("QRF_DATA", str(HERE.parents[1] / "data"))
os.environ.setdefault("QRF_IMG_SIZE", "138")
sys.path.insert(0, str(HERE.parents[1] / "src"))  # the repo's own src/qrfraud

if __name__ == "__main__":
    import pandas as pd
    from qrfraud import config as C, data as D
    from qrfraud.payload import parse_tlv
    assert C.IMG_SIZE == 138, C.IMG_SIZE
    t = time.time()
    # 1) cleaning + preprocessing: decode every QR, drop undecodable, label/group, stratified pair split, cache
    D.build_banglaqr(n_groups=None, seed=0)
    # 2) neutralisation of the test split: exact repo call (defaults)
    D.build_banglaqr_neutral(seed=0)
    host_of = lambda m: {D.url_host(parse_tlv(p)["26"]["00"]) for p in
                         m[(m.label == 1) & (m.attack_type == "provider_gui_url_injection")].payload}
    test_hosts = host_of(pd.read_parquet(C.PROC / "banglaqr_neutral" / "manifest.parquet"))
    # 3) same procedure on val (both attack types) and train (URL injection only), host-disjoint URL pools
    D.build_banglaqr_neutral(seed=1, split="val", exclude_hosts=test_hosts)
    val_hosts = host_of(pd.read_parquet(C.PROC / "banglaqr_neutral_val" / "manifest.parquet"))
    D.build_banglaqr_neutral(seed=2, split="train", attack_types={"provider_gui_url_injection"},
                             exclude_hosts=test_hosts | val_hosts)
    print(f"pipeline done in {time.time() - t:.0f}s")
