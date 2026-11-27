"""Dataset acquisition, decoding, rebuilding and caching.

Produces, under data/processed/<name>/:
    manifest.parquet   one row per sample (label, group, payload, split, ...)
    images.npy         uint8 [N, 224, 224] grayscale cache aligned with the manifest

Datasets
    banglaqr           BanglaQR-Quish, all 50k (or a profile subsample of twin pairs)
    banglaqr_neutral   BanglaQR test pairs with generator artifacts neutralised (test only)
    kaggle_raw         Original Kaggle QR images (leaky payloads), class-balanced subsample
    kaggle_clean       Rebuilt from the source URL list: full URLs, scheme/www stripped, re-rendered
"""
from __future__ import annotations

import os
import re
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import qrcode
import requests
import zxingcpp
from PIL import Image
from tqdm import tqdm

from . import config as C
from .payload import build_tlv, flatten_tlv, normalize_url, parse_tlv
from .splits import group_split

QR_ECC = {"L": qrcode.constants.ERROR_CORRECT_L, "M": qrcode.constants.ERROR_CORRECT_M}


# --------------------------------------------------------------------------- downloads
def download_banglaqr() -> Path:
    root = C.RAW / "banglaqr"
    root.mkdir(parents=True, exist_ok=True)
    for name, fid in C.BANGLA_URLS.items():
        dst = root / name
        if not dst.exists():
            print(f"downloading BanglaQR {name}")
            with requests.get(C.BANGLA_BASE.format(fid), stream=True, timeout=120) as r:
                r.raise_for_status()
                with open(dst, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
        if name.endswith(".zip") and not (root / name[:-4]).exists():
            with zipfile.ZipFile(dst) as z:
                z.extractall(root)
    return root


def download_kaggle(handle: str) -> Path:
    import kagglehub  # public datasets download without credentials
    os.environ.setdefault("KAGGLEHUB_CACHE", str(C.RAW / "kagglehub"))
    return Path(kagglehub.dataset_download(handle))


# --------------------------------------------------------------------------- image helpers
def decode_file(path: str) -> str | None:
    res = zxingcpp.read_barcodes(Image.open(path))
    return res[0].text if res else None


def to_cache(img: Image.Image | np.ndarray) -> np.ndarray:
    a = np.asarray(img.convert("L") if isinstance(img, Image.Image) else img, dtype=np.uint8)
    return cv2.resize(a, (C.IMG_SIZE, C.IMG_SIZE), interpolation=cv2.INTER_AREA)


def load_cache(path: str) -> np.ndarray:
    return to_cache(Image.open(path))


def render_qr(text: str, version: int | None = None, ecc: str = "M", box: int = 10,
              border: int = 4) -> tuple[np.ndarray, int]:
    """Render text as a black-on-white QR. version=None lets the library pick (fit=True)."""
    q = qrcode.QRCode(version=version, error_correction=QR_ECC[ecc], box_size=box, border=border)
    q.add_data(text)
    q.make(fit=version is None)
    return np.asarray(q.make_image(fill_color="black", back_color="white").convert("L")), q.version


def estimate_modules(img: np.ndarray) -> int:
    """Modules per side of a clean QR render: bbox width / (top-left finder run / 7)."""
    dark = img < 128
    ys, xs = np.where(dark)
    if len(xs) == 0:
        return 0
    y0, x0, x1 = ys.min(), xs.min(), xs.max()
    run = 0
    while x0 + run <= x1 and dark[y0, x0 + run]:
        run += 1
    return int(round((x1 - x0 + 1) / (run / 7))) if run else 0


def _pmap(fn, items, desc, workers=None):
    workers = workers or min(8, os.cpu_count() or 2)
    with ProcessPoolExecutor(workers) as ex:
        return list(tqdm(ex.map(fn, items, chunksize=64), total=len(items), desc=desc))


def _write(name: str, df: pd.DataFrame, images: np.ndarray) -> None:
    out = C.PROC / name
    out.mkdir(parents=True, exist_ok=True)
    df = df.reset_index(drop=True)
    df.to_parquet(out / "manifest.parquet")
    np.save(out / "images.npy", images)
    print(f"[{name}] {len(df)} rows | label mean {df.label.mean():.3f} | "
          f"splits {df.split.value_counts().to_dict()}")


# --------------------------------------------------------------------------- BanglaQR
def build_banglaqr(n_groups: int | None, seed: int = 0) -> pd.DataFrame:
    root = download_banglaqr()
    m = pd.read_csv(root / "metadata.csv", encoding="utf-8-sig")
    m["label"] = (m.label == "malicious").astype(int)
    m["group"] = np.where(m.label == 0, m.image_name, m.source_benign_image_name)
    if n_groups:
        keep = pd.Series(m.group.unique()).sample(n_groups, random_state=seed)
        m = m[m.group.isin(keep)]
    m["path"] = [str(root / ("malicious" if l else "benign") / f"{n}.png")
                 for n, l in zip(m.image_name, m.label)]
    m["payload"] = _pmap(decode_file, m.path.tolist(), "decode banglaqr")
    fail = m.payload.isna().mean()
    print(f"BanglaQR decode failure rate: {fail:.4%}")
    m = m.dropna(subset=["payload"])
    # Stratify pairs by the malicious twin's attack type and provider.
    strat = m[m.label == 1].set_index("group").apply(
        lambda r: f"{r.attack_type}|{r.provider_family}", axis=1)
    m["split"] = group_split(m.group, strat, seed=seed)
    m = m.rename(columns={"provider_family": "provider"})
    m["payload_model"] = m.payload
    m["qr_version"] = 11
    m["dataset"] = "banglaqr"
    imgs = np.stack(_pmap(load_cache, m.path.tolist(), "cache banglaqr"))
    cols = ["image_name", "label", "group", "attack_type", "provider", "payload",
            "payload_model", "qr_version", "split", "dataset"]
    _write("banglaqr", m[cols], imgs)
    return m[cols]


def url_host(u: str) -> str:
    """[FuseX-v2 extension] host part of a URL, used only to keep URL pools of different splits disjoint."""
    from urllib.parse import urlsplit
    return (urlsplit(u).hostname or u).lower()


def _phishing_url_pool(n: int, seed: int, exclude_hosts: set[str] | None = None) -> list[str]:
    """Real malicious URLs (short enough for a provider-GUI field) from the Kaggle URL list.

    [FuseX-v2 extension] exclude_hosts (default None = original behaviour) removes URLs whose host
    was already used for another split, so train/val augmentation never reuses a test URL host."""
    try:
        csv = next(download_kaggle(C.KAGGLE_URLS).rglob("*.csv"))
        u = pd.read_csv(csv)
        u = u[u.label == "malicious"].url.astype(str)
        u = u[u.str.len().between(12, 25) & u.str.match(r"^[\x21-\x7e]+$")]
        u = [x if re.match(r"^https?://", x) else "http://" + x for x in u]
        if exclude_hosts:
            u = [x for x in u if url_host(x) not in exclude_hosts]
        rng = np.random.default_rng(seed)
        return list(rng.choice(u, size=n, replace=len(u) < n))
    except Exception as e:  # offline fallback: varied, non-placeholder domains
        print("URL pool fallback:", e)
        rng = np.random.default_rng(seed)
        words = ["secure", "verify", "pay", "wallet", "login", "account", "update", "bd"]
        tlds = ["com", "net", "xyz", "top", "info", "online"]
        return [f"http://{rng.choice(words)}-{rng.choice(words)}{rng.integers(10, 999)}."
                f"{rng.choice(tlds)}" for _ in range(n)]


def build_banglaqr_neutral(seed: int = 0, split: str = "test", attack_types: set[str] | None = None,
                           exclude_hosts: set[str] | None = None, name: str | None = None) -> pd.DataFrame:
    """Rewrite generator artifacts in the BanglaQR *test* malicious payloads.

    provider_gui_url_injection: '26.00' placeholder URL -> real phishing URL.
    payment_redirection:        each field the attack changed -> the same field taken from a
                                different benign merchant of the same provider (train split).
    Benign twins are kept unchanged. CRC is recomputed; images are re-rendered with the
    dataset's exact settings (v11, ECC M, box 10, border 4), which we verified reproduce the
    originals pixel-for-pixel.

    [FuseX-v2 extension] The defaults reproduce the original behaviour exactly (test split, both
    attack types, unrestricted URL pool, output 'banglaqr_neutral'). FuseX v2 additionally calls the
    SAME procedure on the train split (URL-injection rows only, for augmentation) and on the val split
    (both attack types, for model/threshold selection), with URL hosts disjoint from the test split.
    """
    man = pd.read_parquet(C.PROC / "banglaqr" / "manifest.parquet")
    imgs = np.load(C.PROC / "banglaqr" / "images.npy", mmap_mode="r")
    rng = np.random.default_rng(seed)
    test = man[man.split == split]
    benign_by_group = test[test.label == 0].set_index("group").payload
    donors = {p: g.payload.tolist() for p, g in
              man[(man.split == "train") & (man.label == 0)].groupby("provider")}
    real_payloads = set(man.payload)
    mal = test[test.label == 1]
    if attack_types is not None:
        mal = mal[mal.attack_type.isin(attack_types)]
    urls = iter(_phishing_url_pool(len(mal), seed, exclude_hosts))

    rows, new_imgs, skipped = [], [], 0
    for r in tqdm(mal.itertuples(), total=len(mal), desc="neutralise"):
        src = parse_tlv(benign_by_group[r.group])
        cur = parse_tlv(r.payload)
        changed = [k for k, v in flatten_tlv(cur).items()
                   if flatten_tlv(src).get(k) != v and k != "63"]
        if r.attack_type == "provider_gui_url_injection":
            cur["26"]["00"] = next(urls)
        else:
            # [FuseX-v2 fix] if copying the changed fields makes the code byte-identical to a real
            # (benign) BanglaQR payload, redraw the donor. Without this, 1 of 3,750 val rows became an
            # exact copy of a train benign code labelled malicious. No collision -> same rng draws as
            # the original code, so collision-free outputs (e.g. the test split) are unchanged.
            for _try in range(50):
                cur = parse_tlv(r.payload)
                donor = flatten_tlv(parse_tlv(donors[r.provider][rng.integers(len(donors[r.provider]))]))
                for k in changed:
                    if k not in donor:
                        continue
                    if "." in k:
                        a, b = k.split(".")
                        cur[a][b] = donor[k]
                    else:
                        cur[k] = donor[k]
                if build_tlv(cur) not in real_payloads:
                    break
        new = build_tlv(cur)
        try:
            img, _ = render_qr(new, version=11, ecc="M", box=10, border=4)
        except Exception:
            skipped += 1
            continue
        res = zxingcpp.read_barcodes(img)
        if not res or res[0].text != new:
            skipped += 1
            continue
        rows.append({**r._asdict(), "payload": new, "payload_model": new})
        new_imgs.append(to_cache(img))
    print(f"neutralised {len(rows)} malicious payloads, skipped {skipped}")

    neutral_mal = pd.DataFrame(rows).drop(columns=["Index"])
    keep_groups = set(neutral_mal.group)
    ben = test[(test.label == 0) & test.group.isin(keep_groups)]
    ben_imgs = imgs[ben.index.to_numpy()]
    df = pd.concat([ben, neutral_mal], ignore_index=True)
    name = name or ("banglaqr_neutral" if split == "test" else f"banglaqr_neutral_{split}")
    df["dataset"] = name
    _write(name, df, np.concatenate([ben_imgs, np.stack(new_imgs)]))
    return df


# --------------------------------------------------------------------------- Kaggle raw
_RAW_IDX = re.compile(r"^(\d+)\s+(\S+)")


def _cache_and_version(path: str) -> tuple[np.ndarray, int]:
    a = np.asarray(Image.open(path).convert("L"))
    return to_cache(a), (estimate_modules(a) - 17) // 4


def build_kaggle_raw(per_class: int, seed: int = 0) -> pd.DataFrame:
    root = download_kaggle(C.KAGGLE_QR)
    rows = []
    for lab in ("benign", "malicious"):
        d = next(p for p in root.rglob(lab) if p.is_dir() and any(p.glob("*.png")))
        files = sorted(d.glob("*.png"))
        pick = np.random.default_rng(seed).choice(len(files), per_class, replace=False)
        rows += [{"path": str(files[i]), "label": int(lab == "malicious")} for i in pick]
    df = pd.DataFrame(rows)
    df["payload"] = _pmap(decode_file, df.path.tolist(), "decode kaggle_raw")
    print(f"Kaggle-raw decode failure rate: {df.payload.isna().mean():.4%}")
    df = df.dropna(subset=["payload"]).reset_index(drop=True)
    m = df.payload.str.extract(_RAW_IDX)
    df["row_index"] = pd.to_numeric(m[0], errors="coerce")
    df["url"] = m[1]
    df["payload_model"] = df.payload            # raw, leaky string: what prior work sees
    df["group"] = df.path
    df["attack_type"] = np.where(df.label == 1, "malicious_url", "benign_valid")
    df["provider"] = "none"
    df["split"] = group_split(df.group, df.label.astype(str), seed=seed)
    out = _pmap(_cache_and_version, df.path.tolist(), "cache kaggle_raw")
    imgs = [im for im, _ in out]
    df["qr_version"] = [v for _, v in out]
    df["dataset"] = "kaggle_raw"
    cols = ["label", "group", "attack_type", "provider", "payload", "payload_model", "url",
            "row_index", "qr_version", "split", "dataset"]
    _write("kaggle_raw", df[cols], np.stack(imgs))
    return df[cols]


# --------------------------------------------------------------------------- Kaggle clean
def _render_clean(text: str) -> tuple[np.ndarray, int]:
    img, ver = render_qr(text, version=None, ecc="M", box=4, border=4)
    return to_cache(img), ver


def build_kaggle_clean(per_class: int, seed: int = 0, max_len: int = 200) -> pd.DataFrame:
    csv = next(download_kaggle(C.KAGGLE_URLS).rglob("*.csv"))
    u = pd.read_csv(csv)[["url", "label"]].dropna()
    u["label"] = (u.label == "malicious").astype(int)
    u["payload"] = u.url.astype(str).map(normalize_url)
    n0 = len(u)
    u = u[u.payload.str.len().between(4, max_len) & u.payload.str.match(r"^[\x20-\x7e]+$")]
    # Drop strings that appear under both labels, then deduplicate.
    amb = u.groupby("payload").label.nunique()
    u = u[~u.payload.isin(amb[amb > 1].index)].drop_duplicates("payload")
    print(f"Kaggle-clean: {n0} source URLs -> {len(u)} after normalise/filter/dedupe")
    df = pd.concat([g.sample(per_class, random_state=seed) for _, g in u.groupby("label")])
    df = df.reset_index(drop=True)
    out = _pmap(_render_clean, df.payload.tolist(), "render kaggle_clean")
    df["qr_version"] = [v for _, v in out]
    df["payload_model"] = df.payload
    df["group"] = df.payload
    df["attack_type"] = np.where(df.label == 1, "malicious_url", "benign_valid")
    df["provider"] = "none"
    df["split"] = group_split(df.group, df.label.astype(str), seed=seed)
    df["dataset"] = "kaggle_clean"
    cols = ["label", "group", "attack_type", "provider", "payload", "payload_model",
            "qr_version", "split", "dataset"]
    _write("kaggle_clean", df[cols], np.stack([im for im, _ in out]))
    return df[cols]


def prepare_all() -> None:
    p = C.get_profile()
    print(f"profile={p.name}")
    build_banglaqr(p.bangla_groups)
    build_banglaqr_neutral()
    build_kaggle_raw(p.kaggle_per_class)
    build_kaggle_clean(p.kaggle_per_class)


if __name__ == "__main__":
    prepare_all()
