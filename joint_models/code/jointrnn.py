"""One model for both input formats: raw URLs (Kaggle-clean) and EMVCo payment strings (BanglaQR QR payloads).

Protocol (identical for every model; = FuseX v2 protocol extended to two datasets):
  * fixed splits: Kaggle-clean iteration-1 split; BanglaQR FuseX v2 EDA split (seed 42) incl. neutralised sets;
  * BanglaQR train URL-injection rows are swapped for their neutralised variant with probability 0.5 every epoch;
  * AdamW (weight decay 1e-3) + cosine schedule over the epoch budget, batch 128, grad-clip 1.0, BCE loss,
    up to 20 epochs, patience 5 (the Optuna-tuned model may use up to 30 epochs);
  * checkpoint = best selection score S = mean AP over {Kaggle val (unseen-host URLs only), BanglaQR val,
    BanglaQR neutralised val}; ties (1e-4) -> lower mean validation loss;
  * one threshold per input format (the format is known at inference: EMVCo strings start with "000201"):
    BanglaQR = max mean F1 over original+neutralised val (exactly v2), Kaggle = max F1 on Kaggle val; median of ties;
  * test sets scored once: Kaggle-clean test (all / unseen-host / seen-host), BanglaQR original test, BanglaQR
    neutralised test (+ recall per attack type); seeds 42, 1, 2.
"""
from __future__ import annotations
import sys, time, json, math, re
from dataclasses import asdict, replace
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch import nn
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, confusion_matrix, brier_score_loss, precision_recall_curve)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]   # repository root
sys.path.insert(0, str(HERE))
import urlrnn as U

OUT = ROOT / "QR_Fraud_Project" / "outputs" / "joint"
DATA = OUT / "data" / "joint.parquet"
EPOCHS, PATIENCE, BATCH, WD = 20, 5, 128, 1e-3

# ----------------------------------------------------------------------------- format-aware tokeniser
_NESTED = {f"{i:02d}" for i in range(26, 52)} | {"62", "64", "80"}


def parse_tlv(s, nested=True):
    """EMVCo merchant-presented QR: tag(2 digits) length(2 digits) value; templates 26-51, 62, 64, 80 are nested."""
    out, i = [], 0
    while i < len(s):
        if i + 4 > len(s) or not s[i:i + 4].isdigit():
            return None
        tag, ln = s[i:i + 2], int(s[i + 2:i + 4]); val = s[i + 4:i + 4 + ln]
        if len(val) != ln:
            return None
        if nested and tag in _NESTED:
            sub = parse_tlv(val, nested=False)
            out += [(f"{tag}.{t}", v) for t, v in sub] if sub is not None else [(tag, val)]
        else:
            out.append((tag, val))
        i += 4 + ln
    return out


def is_emv(s):
    return s.startswith("000201") and parse_tlv(s) is not None


def tok_value(v):
    return [t for w in U.tok_fine(v) for t in re.split(r"( )", w) if t]


def tok_fmt(s):
    """URL -> the 'fine' URL tokens.  EMVCo payment string -> for every field: a tag token <26.00> followed by the
    fine tokens of its value (so a URL inside field 26.00 is split exactly like a Kaggle URL)."""
    f = parse_tlv(s) if s.startswith("000201") else None
    if not f:
        return U.tok_fine(s)
    toks = []
    for tag, v in f:
        toks.append(f"<{tag}>"); toks += tok_value(v)
    return toks


U.TOKENISERS["fmt"] = tok_fmt


# ----------------------------------------------------------------------------- v2 threshold + metrics (verbatim logic)
def select_threshold_multi(pairs):
    cand = np.unique(np.concatenate([np.quantile(p, np.linspace(0, 1, 2001)) for _, p in pairs] + [np.array([.5])]))
    f1m = np.array([np.mean([f1_score(y, p >= t, zero_division=0) for y, p in pairs]) for t in cand])
    best = np.flatnonzero(f1m >= f1m.max() - 1e-9)
    return float(np.median(cand[best]))


def metrics(y, p, t):
    yp = (p >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yp, labels=[0, 1]).ravel()
    two = len(np.unique(y)) == 2
    return {'n': len(y), 'accuracy': accuracy_score(y, yp), 'balanced_accuracy': balanced_accuracy_score(y, yp),
            'precision': precision_score(y, yp, zero_division=0), 'recall_fraud': recall_score(y, yp, zero_division=0),
            'specificity': tn / max(tn + fp, 1), 'f1': f1_score(y, yp, zero_division=0),
            'roc_auc': roc_auc_score(y, p) if two else np.nan, 'average_precision': average_precision_score(y, p) if two else np.nan,
            'brier': brier_score_loss(y, p), 'threshold': t, 'FP': int(fp), 'FN': int(fn), 'TP': int(tp), 'TN': int(tn)}


def bce(y, p):
    p = np.clip(p, 1e-7, 1 - 1e-7); return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


# ----------------------------------------------------------------------------- data
EVAL = {"kval": ("kaggle", "val"), "bval": ("banglaqr", "val"), "bvaln": ("banglaqr", "val_neutral"),
        "ktest": ("kaggle", "test"), "btest": ("banglaqr", "test"), "bneut": ("banglaqr", "neutral")}
VALS, TESTS = ("kval", "bval", "bvaln"), ("ktest", "btest", "bneut")


def load_joint():
    D = pd.read_parquet(DATA)
    S = {"ktrain": D[(D.dataset == "kaggle") & (D.split == "train")].reset_index(drop=True),
         "btrain": D[(D.dataset == "banglaqr") & (D.split == "train")].reset_index(drop=True),
         "alt": D[(D.dataset == "banglaqr") & (D.split == "alt")].reset_index(drop=True)}
    for k, (d, s) in EVAL.items():
        S[k] = D[(D.dataset == d) & (D.split == s)].reset_index(drop=True)
    return S


def texts_for_vocab(S):
    return pd.concat([S["ktrain"], S["btrain"], S["alt"]], ignore_index=True)


def epoch_index(S, rng):
    nk, nb = len(S["ktrain"]), len(S["btrain"])
    alt = S["btrain"].alt_index.to_numpy()
    idx = np.arange(nk + nb)
    sw = (alt >= 0) & (rng.random(nb) < 0.5)
    idx[nk:][sw] = nk + nb + alt[sw]
    return idx


def selection_score(S, P):
    m = S["kval"].unseen_host.to_numpy()
    aps = {"kval_unseen": average_precision_score(S["kval"].label[m], P["kval"][m]),
           "bval": average_precision_score(S["bval"].label, P["bval"]),
           "bvaln": average_precision_score(S["bvaln"].label, P["bvaln"])}
    loss = np.mean([bce(S[k].label.to_numpy(), P[k]) for k in VALS])
    return float(np.mean(list(aps.values()))), float(loss), aps


def thresholds(S, P):
    return {"kaggle": select_threshold_multi([(S["kval"].label.to_numpy(), P["kval"])]),
            "banglaqr": select_threshold_multi([(S["bval"].label.to_numpy(), P["bval"]), (S["bvaln"].label.to_numpy(), P["bvaln"])])}


def evaluate(S, P, thr, name, seed, extra=None):
    rows = []
    for k, label in (("ktest", "Kaggle-clean test"), ("btest", "BanglaQR original test"), ("bneut", "BanglaQR neutralised test")):
        fr, y = S[k], S[k].label.to_numpy(); t = thr["kaggle" if k == "ktest" else "banglaqr"]
        r = metrics(y, P[k], t); r.update(model=name, seed=seed, test_set=label, **(extra or {}))
        if k == "ktest":
            for tag, mk in (("unseen", fr.unseen_host.to_numpy()), ("seen", ~fr.unseen_host.to_numpy())):
                r[f"{tag}_host_n"] = int(mk.sum()); r[f"{tag}_host_auc"] = roc_auc_score(y[mk], P[k][mk])
                r[f"{tag}_host_f1"] = f1_score(y[mk], P[k][mk] >= t)
        if k == "bneut":
            for at in ("provider_gui_url_injection", "payment_redirection"):
                mk = (fr.attack_type == at).to_numpy() & (y == 1)
                r[f"recall_{at}"] = float((P[k][mk] >= t).mean())
        rows.append(r)
    return rows


# ----------------------------------------------------------------------------- RNN training
def need_tokens(cfg, S):
    f = list if cfg.tokeniser == "char" else U.TOKENISERS[cfg.tokeniser]
    return max(len(f(t)) for k in S for t in S[k].text)


def train_joint(cfg, seed, S, log=print, eval_test=True, epoch_callback=None, save_path=None,
                epochs=EPOCHS, patience=PATIENCE, batch=BATCH):
    cfg = replace(cfg, max_tokens=max(cfg.max_tokens, need_tokens(cfg, S)))
    U.seed_all(seed); torch.manual_seed(seed)
    tr = texts_for_vocab(S)
    data = {"train": pd.DataFrame({"url": tr.text, "label": tr.label})}
    for k in VALS + (TESTS if eval_test else ()):
        data[k] = pd.DataFrame({"url": S[k].text, "label": S[k].label})
    X, vocab, stats = U.build_tensors(cfg, data)
    model = U.URLRNN(cfg, len(vocab)).to(U.DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay if cfg.weight_decay else WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    rng = np.random.default_rng(seed); gen = torch.Generator().manual_seed(seed)
    best, state, bad, hist, best_ep = (-np.inf, np.inf), None, 0, [], 0
    for ep in range(1, epochs + 1):
        t0 = time.time(); model.train(); tl, n = 0.0, 0
        idx = torch.from_numpy(epoch_index(S, rng))
        xe = {k: v[idx] for k, v in X["train"].items()}
        for b in U.batches(xe, batch, True, gen):
            loss = F.binary_cross_entropy_with_logits(U.fwd(model, b), b["y"].to(U.DEVICE))
            opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            tl += float(loss.detach()) * len(b["y"]); n += len(b["y"])
        sched.step()
        P = {k: U.predict(model, X[k]) for k in VALS}
        sc, vl, aps = selection_score(S, P)
        better = sc > best[0] + 1e-4 or (abs(sc - best[0]) <= 1e-4 and vl < best[1] - 1e-4)
        hist.append({"model": cfg.name, "seed": seed, "epoch": ep, "train_loss": tl / n, "val_loss": vl, "S": sc, **aps,
                     "sec": time.time() - t0})
        log(f"[{cfg.name} s{seed}] ep {ep:02d} | train {tl / n:.4f} | val loss {vl:.4f} | S {sc:.4f} "
            f"(kaggle-unseen {aps['kval_unseen']:.4f}, bq {aps['bval']:.4f}, bq-neutral {aps['bvaln']:.4f}) | {time.time() - t0:.0f}s{' *' if better else ''}")
        if epoch_callback is not None:
            epoch_callback(ep, max(sc, best[0]))
        if better:
            best = (max(sc, best[0]) if sc > best[0] + 1e-4 else best[0], vl); bad = 0; best_ep = ep
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(state)
    P = {k: U.predict(model, X[k]) for k in VALS + (TESTS if eval_test else ())}
    thr = thresholds(S, P)
    info = {"params": sum(p.numel() for p in model.parameters()), "best_epoch": best_ep, "epochs_run": len(hist),
            "S_best": best[0], "vocab": len(vocab), "max_tokens": cfg.max_tokens,
            "oov_ktest": stats.get("oov_rate_ktest"), "oov_bneut": stats.get("oov_rate_bneut")}
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"config": asdict(cfg), "vocab_itos": vocab.itos, "thresholds": thr, "seed": seed, "info": info,
                    "state_dict": {k: v.cpu() for k, v in model.state_dict().items()}}, save_path)
    return P, thr, hist, info


# ----------------------------------------------------------------------------- inference on new strings
def load_model(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = U.Config(**ck["config"])
    vocab = U.Vocab([], min_freq=1); vocab.itos = list(ck["vocab_itos"]); vocab.stoi = {t: i for i, t in enumerate(vocab.itos)}
    model = U.URLRNN(cfg, len(vocab)); model.load_state_dict(ck["state_dict"]); model.to(U.DEVICE).eval()
    return model, cfg, vocab, ck["thresholds"]


_PREFIX = re.compile(r"^(?:[a-zA-Z][\w+.-]*://)?(?:www\.)?", re.I)


def predict_strings(path, strings):
    """Score raw URLs and/or EMVCo payment strings with a saved joint model. Returns (probability, 0/1 flag, format)."""
    model, cfg, vocab, thr = load_model(path)
    fmt = ["emv" if is_emv(s) else "url" for s in strings]
    norm = [s if f == "emv" else _PREFIX.sub("", s.strip()) for s, f in zip(strings, fmt)]
    X, _, _ = U.build_tensors(cfg, {"new": pd.DataFrame({"url": norm, "label": 0})}, vocab=vocab)
    p = U.predict(model, X["new"])
    t = np.array([thr["banglaqr" if f == "emv" else "kaggle"] for f in fmt])
    return p, (p >= t).astype(int), fmt
