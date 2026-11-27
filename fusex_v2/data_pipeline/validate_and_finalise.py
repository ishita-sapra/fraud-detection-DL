"""Stage 3 of the FuseX v2 workflow: validate the outputs of the repo pipeline and, only if every
check passes, write the FINAL dataset to data/final/banglaqr_fusex_v2/ (kept separate from the
intermediate data/processed/ outputs).

    python validate_and_finalise.py
"""
import os, sys, json, re
from pathlib import Path
HERE = Path(__file__).resolve().parent
os.environ.setdefault("QRF_DATA", str(HERE.parents[1] / "data"))
os.environ.setdefault("QRF_IMG_SIZE", "138")
sys.path.insert(0, str(HERE.parents[1] / "src"))  # the repo's own src/qrfraud
import numpy as np, pandas as pd
from qrfraud import config as C, data as D
from qrfraud.payload import parse_tlv, build_tlv, crc16_ccitt, flatten_tlv

SENTINEL = re.compile(r"example\.test|9999|7777|8888|DEAD")
REPORT, FAIL = {}, []


def check(name, ok, detail=None):
    REPORT[name] = {"ok": bool(ok), **({"detail": detail} if detail is not None else {})}
    print(("PASS " if ok else "FAIL ") + name + ("" if detail is None else f"  ->  {detail}"))
    if not ok:
        FAIL.append(name)


def load(name):
    m = pd.read_parquet(C.PROC / name / "manifest.parquet")
    im = np.load(C.PROC / name / "images.npy", mmap_mode="r")
    return m, im


def crc_ok(p):
    return p[-4:] == f"{crc16_ccitt(p[:-4]):04X}" and p[-8:-4] == "6304"


def render_matches(df, im, n, rng):
    idx = rng.choice(len(df), size=min(n, len(df)), replace=False)
    bad = sum(not np.array_equal(D.to_cache(D.render_qr(df.payload.iloc[i], 11, "M", 10, 4)[0]), im[i]) for i in idx)
    return bad, len(idx)


rng = np.random.default_rng(0)
REQ = ["image_name", "label", "group", "attack_type", "provider", "payload", "payload_model", "split"]

# ------------------------------------------------------------------ cleaned + preprocessed base set
base, bimg = load("banglaqr")
check("base: 50,000 rows (no row lost in cleaning)", len(base) == 50000, len(base))
check("base: required columns present", set(REQ) <= set(base.columns), sorted(set(REQ) - set(base.columns)))
check("base: no missing values in required columns", int(base[REQ].isna().sum().sum()) == 0,
      base[REQ].isna().sum()[lambda s: s > 0].to_dict())
check("base: dtypes (label int, text columns str)",
      pd.api.types.is_integer_dtype(base.label) and all(base[c].map(type).eq(str).all() for c in
                                                            ["image_name", "group", "attack_type", "provider", "payload", "split"]),
      {c: str(base[c].dtype) for c in REQ})
check("base: labels are {0,1} and balanced", set(base.label.unique()) == {0, 1} and base.label.mean() == 0.5,
      base.label.value_counts().to_dict())
pairs = base.groupby("group").label.agg(["count", "sum"])
check("base: every group = exactly 1 benign + 1 malicious twin", ((pairs["count"] == 2) & (pairs["sum"] == 1)).all(),
      f"{len(pairs)} groups")
check("base: no group spans two splits", (base.groupby("group").split.nunique() == 1).all())
dup = base.groupby("payload").split.nunique()
check("base: no payload string shared across splits", int((dup > 1).sum()) == 0, int((dup > 1).sum()))
check("base: split sizes 70/15/15", base.split.value_counts().to_dict() == {"train": 35000, "val": 7500, "test": 7500},
      base.split.value_counts().to_dict())
strat = base[base.label == 1].groupby(["split", "attack_type"]).size().unstack()
check("base: attack types stratified across splits", (strat.div(strat.sum(1), axis=0).std() < 0.01).all(), strat.to_dict())
check("base: every payload is valid EMVCo TLV with correct CRC",
      all(parse_tlv(p) is not None and build_tlv(parse_tlv(p)) == p and crc_ok(p) for p in base.payload))
lens = base.payload.str.encode("utf-8").str.len()
check("base: payload length fits FuseX MAX_BYTES=384", lens.max() <= 384, {"max": int(lens.max()), "mean": round(float(lens.mean()), 1)})
check("base: images uint8 [50000,138,138], aligned with manifest", bimg.dtype == np.uint8 and bimg.shape == (50000, 138, 138), bimg.shape)
bad, n = render_matches(base, bimg, 200, rng)
check("base: cached image == re-render of its decoded payload (sample)", bad == 0, f"{n - bad}/{n} identical")
check("base: sentinel present in every original malicious payload (shortcut exists)",
      base[base.label == 1].payload.map(lambda s: bool(SENTINEL.search(s))).mean() == 1.0)

# ------------------------------------------------------------------ neutralised sets
NEUT = {"test": "banglaqr_neutral", "val": "banglaqr_neutral_val", "train": "banglaqr_neutral_train"}
hosts, sets = {}, {}
for split, name in NEUT.items():
    m, im = load(name)
    sets[split] = (m, im)
    src = base[base.split == split]
    mal = m[m.label == 1]
    exp_types = {"provider_gui_url_injection"} if split == "train" else {"provider_gui_url_injection", "payment_redirection"}
    exp_n = int(((src.label == 1) & src.attack_type.isin(exp_types)).sum())
    check(f"{split}: all {exp_n} target malicious rows neutralised (none skipped)", len(mal) == exp_n, len(mal))
    check(f"{split}: no missing values", int(m[REQ].isna().sum().sum()) == 0)
    check(f"{split}: rows belong to split '{split}' and to known groups",
          (m.split == split).all() and m.group.isin(set(src.group)).all())
    ben = m[m.label == 0].set_index("image_name").payload
    orig = src.set_index("image_name").payload
    check(f"{split}: benign twins unchanged", (ben == orig.reindex(ben.index)).all())
    check(f"{split}: labels unchanged (malicious stay 1)", (mal.label == 1).all())
    check(f"{split}: every neutralised payload valid TLV + correct CRC",
          all(parse_tlv(p) is not None and crc_ok(p) for p in mal.payload))
    check(f"{split}: neutralised payloads differ from their original malicious payload",
          (mal.payload.values != orig.reindex(mal.image_name).values).all())
    check(f"{split}: no neutralised payload equals any real payload", not (set(mal.payload) & set(base.payload)))
    url = mal[mal.attack_type == "provider_gui_url_injection"]
    check(f"{split}: URL-injection rows carry no 'example.test'", not url.payload.str.contains("example.test").any())
    # only field 26.00 may differ from the original malicious payload for URL injection
    o = orig.reindex(url.image_name)
    diff_ok = all(set(k for k, v in flatten_tlv(parse_tlv(a)).items() if flatten_tlv(parse_tlv(b)).get(k) != v) <= {"26.00", "63"}
                  for a, b in zip(url.payload, o))
    check(f"{split}: URL injection changes only field 26.00 (+CRC)", diff_ok)
    rate_m = float(mal.payload.map(lambda s: bool(SENTINEL.search(s))).mean())
    rate_b = float(m[m.label == 0].payload.map(lambda s: bool(SENTINEL.search(s))).mean())
    check(f"{split}: sentinel rule no longer separates classes", abs(rate_m - rate_b) < 0.02,
          {"malicious_hit_rate": round(rate_m, 4), "benign_hit_rate": round(rate_b, 4)})
    red = mal[mal.attack_type == "payment_redirection"]
    if len(red):
        o = orig.reindex(red.image_name)
        twin = src[src.label == 0].set_index("group").payload
        left = 0
        for a_, b_, g_ in zip(red.payload, o, red.group):
            na, ob, tw = flatten_tlv(parse_tlv(a_)), flatten_tlv(parse_tlv(b_)), flatten_tlv(parse_tlv(twin[g_]))
            changed = [k for k, v in ob.items() if tw.get(k) != v and k != "63"]
            left += any(na.get(k) == ob[k] for k in changed)
        check(f"{split}: redirection rows keep no attack-changed field value", left == 0, f"{left} rows keep one")
    check(f"{split}: images uint8 [N,138,138] aligned with manifest", im.dtype == np.uint8 and im.shape == (len(m), 138, 138), im.shape)
    bad, n = render_matches(m, im, 200, rng)
    check(f"{split}: cached image == re-render of its payload (sample)", bad == 0, f"{n - bad}/{n} identical")
    hosts[split] = {D.url_host(parse_tlv(p)["26"]["00"]) for p in url.payload}
check("URL hosts disjoint: test vs val", not (hosts["test"] & hosts["val"]))
check("URL hosts disjoint: test vs train", not (hosts["test"] & hosts["train"]))
check("URL hosts disjoint: val vs train", not (hosts["val"] & hosts["train"]))
REPORT["_counts"] = {"url_hosts": {k: len(v) for k, v in hosts.items()},
                     "rows": {"base": len(base), **{k: len(v[0]) for k, v in sets.items()}}}

# ------------------------------------------------------------------ write FINAL dataset (only if all checks pass)
out = C.DATA / "final" / "banglaqr_fusex_v2"
if FAIL:
    print(f"\n{len(FAIL)} checks FAILED -> final dataset NOT written:", FAIL)
    sys.exit(1)
out.mkdir(parents=True, exist_ok=True)
for fname, (m, im) in {"clean": (base, bimg), **{f"neutral_{k}": v for k, v in sets.items()}}.items():
    m.to_parquet(out / f"{fname}.parquet")
    np.save(out / f"{fname}_images.npy", np.asarray(im))
json.dump({"source": "github ishita-sapra/fraud-detection-DL, src/qrfraud/data.py @ f31d538 (+ documented FuseX-v2 extensions)",
           "img_size": C.IMG_SIZE, "checks": REPORT}, open(out / "validation_report.json", "w"), indent=1, default=str)
print(f"\nALL {sum(1 for k in REPORT if not k.startswith('_'))} CHECKS PASSED -> final dataset written to {out}")
