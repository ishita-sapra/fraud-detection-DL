"""Joint URL + payment-string dataset: Kaggle-clean URLs and BanglaQR decoded payloads, each with its OWN fixed split.

    python joint_models/code/build_joint_data.py      ->  QR_Fraud_Project/outputs/joint/data/joint.parquet

* Kaggle-clean: the repository's leak-free Kaggle URL set, iteration-1 split (28,000 / 6,000 / 6,000).
* BanglaQR: exactly the FuseX v2 data (the v2 notebook's cells are executed verbatim): EDA split (seed 42),
  original val/test, neutralised validation and neutralised test, and the neutralised train URL-injection variants
  that are swapped in with probability 0.5 per epoch.  Text = the full decoded QR payload (EMVCo payment string).
* Cross-dataset leakage removed (the neutralised BanglaQR URLs were drawn from the same Kaggle URL list):
    - Kaggle TRAIN URLs whose host occurs in a BanglaQR validation/test URL are dropped;
    - BanglaQR train variants whose injected URL host occurs in Kaggle val/test are never swapped in.
  Test and validation sets are never changed, so their metrics stay comparable with earlier runs.
"""
import os, sys, json, re
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]   # repository root
os.chdir(ROOT)
NB = json.load(open(ROOT / "fusex_v2" / "notebooks" / "QR_FuseX_v2_executed_seed42.ipynb"))   # FuseX v2 (EDA split) notebook
_cell = lambda i: "".join(NB["cells"][i]["source"])
G = globals()
for i in (3, 5, 7, 9, 11, 13, 15, 17):
    exec(compile(_cell(i), f"v2_cell_{i}", "exec"), G)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import urlrnn as U

_PREFIX = re.compile(r"^(?:[a-zA-Z][\w+.-]*://)?(?:www\.)?", re.I)   # = repo normalize_url


def injected_host(payload):
    f = parse_tlv(payload)
    v = f.get("26", {}) if f else {}
    u = v.get("00", "") if isinstance(v, dict) else ""
    u = _PREFIX.sub("", u.strip())
    return U.url_host(u) if u else ""      # called for URL-injection rows only (field 26.00 holds a URL)


rows = []
kd = U.load_data()
for s in ("train", "val", "test"):
    for u, y in zip(kd[s].url, kd[s].label):
        rows.append({"text": u, "label": int(y), "dataset": "kaggle", "split": s, "attack_type": "malicious_url" if y else "benign_url",
                     "alt_index": -1, "host": U.url_host(u)})
for s in ("train", "val", "val_neutral", "test", "neutral"):
    fr = frames[s]
    alt = TRAIN_ALT[2] if s == "train" else np.full(len(fr), -1)
    for p, y, at, a in zip(fr.payload, fr.y, fr.attack_type, alt):
        rows.append({"text": p, "label": int(y), "dataset": "banglaqr", "split": s, "attack_type": at, "alt_index": int(a),
                     "host": injected_host(p) if at == "provider_gui_url_injection" else ""})
for p in TRAIN_ALT[0].payload:
    rows.append({"text": p, "label": 1, "dataset": "banglaqr", "split": "alt", "attack_type": "provider_gui_url_injection",
                 "alt_index": -1, "host": injected_host(p)})
D = pd.DataFrame(rows)
stats = {}

# ---- cross-dataset de-duplication -----------------------------------------------------------------------------------
bq_eval_hosts = set(D[(D.dataset == "banglaqr") & D.split.isin(["val", "val_neutral", "test", "neutral"]) & D.host.ne("")].host)
kg_eval_hosts = set(D[(D.dataset == "kaggle") & D.split.isin(["val", "test"])].host)
drop_k = (D.dataset == "kaggle") & (D.split == "train") & D.host.isin(bq_eval_hosts)
alt = D[(D.dataset == "banglaqr") & (D.split == "alt")].reset_index()
# v2 checked host-disjointness on raw hostnames, so "www.x.com" and "x.com" counted as different hosts; with the
# repo's normalisation (www. stripped) a few train variants share a host with BanglaQR val/test -> also disabled here.
bad_alt = set(np.flatnonzero(alt.host.isin(kg_eval_hosts | bq_eval_hosts).to_numpy()))
stats["banglaqr_variants_host_in_banglaqr_eval_after_www_normalisation"] = int(alt.host.isin(bq_eval_hosts).sum())
stats["banglaqr_variants_host_in_banglaqr_neutral_TEST"] = int(alt.host.isin(set(D[(D.dataset == "banglaqr") & (D.split == "neutral") & D.host.ne("")].host)).sum())
tr = (D.dataset == "banglaqr") & (D.split == "train")
D.loc[tr, "alt_index"] = [(-1 if a in bad_alt else a) for a in D.loc[tr, "alt_index"]]
D = D[~drop_k].reset_index(drop=True)
stats.update({"kaggle_train_dropped_host_in_banglaqr_eval": int(drop_k.sum()),
         "banglaqr_variants_disabled_host_in_kaggle_eval": len(bad_alt),
         "banglaqr_variants_usable": int((D.loc[(D.dataset == "banglaqr") & (D.split == "train"), "alt_index"] >= 0).sum())})

# ---- checks -----------------------------------------------------------------------------------------------------
train_txt = set(D[D.split == "train"].text) | set(D[(D.split == "alt")].text)
for s in ("val", "val_neutral", "test", "neutral"):
    assert not (set(D[D.split == s].text) & train_txt), f"text leak into {s}"
train_hosts = set(D[(D.split == "train") & D.host.ne("")].host) | set(
    D[(D.split == "alt")].host.iloc[[i for i in range(int((D.split == "alt").sum())) if i not in bad_alt]])
for ds, ss in (("banglaqr", ("val_neutral", "neutral")),):
    for s in ss:
        ov = set(D[(D.dataset == ds) & (D.split == s) & D.host.ne("")].host) & train_hosts
        if ov:
            src = D[D.host.isin(ov) & D.split.isin(["train", "alt"])][["dataset", "split", "host", "text"]]
            print(f"HOST OVERLAP {ds}/{s}: {len(ov)}", sorted(ov)[:10]); print(src.head(10).to_string())
            D.to_parquet(BASE / "outputs" / "joint_debug.parquet", index=False)
        assert not ov, f"host leak into {ds}/{s}"
kv = D[(D.dataset == "kaggle") & D.split.isin(["val", "test"])]
D["unseen_host"] = False
D.loc[kv.index, "unseen_host"] = ~kv.host.isin(train_hosts)
stats.update({f"rows_{d}_{s}": int(((D.dataset == d) & (D.split == s)).sum()) for d, s in D[["dataset", "split"]].drop_duplicates().itertuples(index=False)})
stats.update({"kaggle_val_unseen": int(D[(D.dataset == "kaggle") & (D.split == "val")].unseen_host.sum()),
              "kaggle_test_unseen": int(D[(D.dataset == "kaggle") & (D.split == "test")].unseen_host.sum())})
OUT = BASE / "outputs" / "joint" / "data"; OUT.mkdir(parents=True, exist_ok=True)
D.to_parquet(OUT / "joint.parquet", index=False)
json.dump(stats, open(OUT / "joint_stats.json", "w"), indent=1)
print(json.dumps(stats, indent=1))
