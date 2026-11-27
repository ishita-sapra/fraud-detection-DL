"""Re-run only the neutralisation stage (base 'banglaqr' already built by run_pipeline.py)."""
import os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
os.environ.setdefault("QRF_DATA", str(HERE.parents[1] / "data")); os.environ.setdefault("QRF_IMG_SIZE", "138")
sys.path.insert(0, str(HERE.parents[1] / "src"))  # the repo's own src/qrfraud
if __name__ == "__main__":
    import pandas as pd
    from qrfraud import config as C, data as D
    from qrfraud.payload import parse_tlv
    D.build_banglaqr_neutral(seed=0)
    host_of = lambda m: {D.url_host(parse_tlv(p)["26"]["00"]) for p in
                         m[(m.label == 1) & (m.attack_type == "provider_gui_url_injection")].payload}
    th = host_of(pd.read_parquet(C.PROC / "banglaqr_neutral" / "manifest.parquet"))
    D.build_banglaqr_neutral(seed=1, split="val", exclude_hosts=th)
    vh = host_of(pd.read_parquet(C.PROC / "banglaqr_neutral_val" / "manifest.parquet"))
    D.build_banglaqr_neutral(seed=2, split="train", attack_types={"provider_gui_url_injection"}, exclude_hosts=th | vh)
