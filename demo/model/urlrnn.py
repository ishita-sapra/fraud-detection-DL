"""URL-only models for the professor's request (Week 6):
  * baseline RNN on URLs tokenised by '/' and '?'
  * frozen pretrained-transformer embeddings + a light classifier
  * step-by-step RNN improvements, each measured on 3 seeds
Data: data/processed/kaggle_clean/manifest.parquet (repo pipeline, see data_pipeline/run_url_pipeline.py).
"""
from __future__ import annotations

import json, math, os, re, time
from collections import Counter
from dataclasses import dataclass, asdict, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, confusion_matrix)

ROOT = Path(__file__).resolve().parents[2]   # repository root (joint_models/code/urlrnn.py)
DATA = Path(os.environ.get("QRF_DATA", ROOT / "data")) / "processed" / "kaggle_clean" / "manifest.parquet"
OUT = Path(os.environ.get("URL_OUT", ROOT / "QR_Fraud_Project" / "outputs" / "URL_models"))
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def load_data():
    m = pd.read_parquet(DATA)
    return {s: m[m.split == s].reset_index(drop=True)[["payload", "label"]].rename(columns={"payload": "url"})
            for s in ("train", "val", "test")}


# ----------------------------------------------------------------------------- tokenisers
def tok_slash_q(url: str) -> list[str]:
    """Professor's tokenisation: split on '/' and '?', keeping them as tokens."""
    return [t for t in re.split(r"([/?])", url) if t]


_FINE = re.compile(r"([/?.\-_=&:;,%+#~@])")


def tok_fine(url: str) -> list[str]:
    """Improvement: same '/' and '?' split, then also split on the other URL delimiters
    (. - _ = & : ; , % + # ~ @), keeping every delimiter as its own token."""
    return [t for t in _FINE.split(url) if t]


TOKENISERS = {"slash_q": tok_slash_q, "fine": tok_fine}

# URL component of every token (R5+): 1 host (subdomain / port / delimiters), 2 host second-level label,
# 3 host top-level label (TLD), 4 path, 5 query, 6 fragment. 0 = padding.
SEG_HOST, SEG_SLD, SEG_TLD, SEG_PATH, SEG_QUERY, SEG_FRAG = 1, 2, 3, 4, 5, 6
_PARTS = re.compile(r"^([^/?#]*)([^?#]*)(\?[^#]*)?(#.*)?$", re.S)


def tok_struct(url: str) -> tuple[list[str], list[int]]:
    """Exactly the tokens of tok_fine, plus the URL component each token belongs to."""
    host, path, query, frag = (g or "" for g in _PARTS.match(url).groups())
    toks, segs = [], []
    hostname, port = (host.split(":", 1) + [""])[:2] if ":" in host else (host, None)
    ht = [t for t in _FINE.split(hostname) if t]
    words = [i for i, t in enumerate(ht) if not _FINE.fullmatch(t)]
    for i, t in enumerate(ht):
        seg = SEG_TLD if words and i == words[-1] else SEG_SLD if len(words) > 1 and i == words[-2] else SEG_HOST
        toks.append(t); segs.append(seg)
    if port is not None:                                   # ':' + port stays host, never TLD/SLD
        for t in _FINE.split(":" + port):
            if t:
                toks.append(t); segs.append(SEG_HOST)
    for part, seg in ((path, SEG_PATH), (query, SEG_QUERY), (frag, SEG_FRAG)):
        for t in _FINE.split(part):
            if t:
                toks.append(t); segs.append(seg)
    return toks, segs


_DIGIT = re.compile(r"\d")


def digit_norm(tok: str) -> str:
    """Word-vocabulary key with every digit mapped to 0 ('pal215' -> 'pal000'); the char-CNN still sees the digits."""
    return _DIGIT.sub("0", tok)





class Vocab:
    PAD, UNK = 0, 1

    def __init__(self, token_lists, min_freq=2, max_size=50000):
        c = Counter(t for toks in token_lists for t in toks)
        self.itos = ["<pad>", "<unk>"] + [t for t, n in c.most_common(max_size) if n >= min_freq]
        self.stoi = {t: i for i, t in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)

    def encode(self, toks):
        return [self.stoi.get(t, self.UNK) for t in toks]


CHAR_PAD, CHAR_UNK = 0, 1


def char_ids(tok: str, max_chars: int) -> list[int]:
    ids = [(ord(c) - 30) if 32 <= ord(c) < 127 else CHAR_UNK for c in tok[:max_chars]]
    return ids + [CHAR_PAD] * (max_chars - len(ids))   # printable ASCII -> 2..96


@dataclass
class Config:
    name: str
    tokeniser: str = "slash_q"       # slash_q | fine | char
    encoder: str = "lstm"            # lstm | gru
    bidirectional: bool = False
    layers: int = 1
    emb: int = 128
    hidden: int = 128
    pooling: str = "last"            # last | meanmax | attn
    char_cnn: bool = False           # add a char-CNN representation of every token
    char_emb: int = 32
    char_filters: int = 64
    dropout: float = 0.0
    emb_dropout: float = 0.0
    lr: float = 1e-3
    weight_decay: float = 0.0
    epochs: int = 15
    patience: int = 3
    batch: int = 128
    max_tokens: int = 64
    max_chars: int = 20
    min_freq: int = 2
    segments: bool = False           # R5+: URL-component embedding per token (tokeniser must be 'fine')
    seg_emb: int = 16
    digit_norm: bool = False         # word vocabulary keyed on digit-normalised tokens
    schedule: str = "none"           # none | cosine (1-epoch linear warm-up, cosine decay)
    select_on: str = "auc"           # validation metric for early stopping / checkpoint: auc | unseen_auc
    # general RNN techniques (all off by default)
    word_dropout: float = 0.0        # train-time: replace a token's word id with <unk> (chars kept) -> no reliance on memorised tokens
    highway: int = 0                 # highway layers over [word emb ; char-CNN] (Kim et al. 2016)
    locked_dropout: float = 0.0      # variational dropout: one mask per sequence on RNN inputs and outputs (Gal & Ghahramani 2016)
    weight_drop: float = 0.0         # DropConnect on hidden-to-hidden LSTM weights (AWD-LSTM, Merity et al. 2018)
    residual_ln: bool = False        # stack of 1-layer BiLSTMs with residual connections + LayerNorm (needs layers >= 2)
    label_smoothing: float = 0.0     # BCE targets y*(1-e)+e/2
    note: str = ""


# ----------------------------------------------------------------------------- data tensors
def build_tensors(cfg: Config, data, vocab=None):
    """vocab=None builds the word vocabulary from the train split; pass a saved Vocab to encode new URLs."""
    segs = None
    if cfg.tokeniser == "char":
        toks = {s: [list(u) for u in d.url] for s, d in data.items()}
    elif cfg.segments:
        assert cfg.tokeniser == "fine"
        ts = {s: [tok_struct(u) for u in d.url] for s, d in data.items()}
        toks = {s: [t for t, _ in v] for s, v in ts.items()}
        segs = {s: [g for _, g in v] for s, v in ts.items()}
        assert all(toks[s][i] == tok_fine(u) for s, d in data.items() for i, u in enumerate(d.url[:2000]))
    else:
        f = TOKENISERS[cfg.tokeniser]
        toks = {s: [f(u) for u in d.url] for s, d in data.items()}
    key = (lambda t: digit_norm(t)) if cfg.digit_norm else (lambda t: t)
    wtoks = {s: [[key(t) for t in tl] for tl in v] for s, v in toks.items()}
    if vocab is None:
        vocab = Vocab(wtoks["train"], min_freq=cfg.min_freq)
    out, stats = {}, {"vocab": len(vocab)}
    for s, tl in toks.items():
        tl = [t[: cfg.max_tokens] for t in tl]
        L = max(1, max(len(t) for t in tl))
        ids = np.zeros((len(tl), L), dtype=np.int64)
        for i, t in enumerate(tl):
            ids[i, : len(t)] = vocab.encode([key(w) for w in t])
        lens = np.array([max(1, len(t)) for t in tl])
        x = {"ids": torch.from_numpy(ids), "lens": torch.from_numpy(lens),
             "y": torch.tensor(data[s].label.to_numpy(), dtype=torch.float32)}
        if segs is not None:
            sg = np.zeros((len(tl), L), dtype=np.int64)
            for i, g in enumerate(segs[s]):
                g = g[: cfg.max_tokens]; sg[i, : len(g)] = g
            x["segs"] = torch.from_numpy(sg)
        if cfg.char_cnn:
            ch = np.zeros((len(tl), L, cfg.max_chars), dtype=np.int64)
            for i, t in enumerate(tl):
                for j, w in enumerate(t):
                    ch[i, j] = char_ids(w, cfg.max_chars)
            x["chars"] = torch.from_numpy(ch)
        out[s] = x
        n_tok = sum(len(t) for t in tl)
        stats[f"oov_rate_{s}"] = float(sum(1 for t in tl for w in t if key(w) not in vocab.stoi) / max(1, n_tok))
        stats[f"mean_tokens_{s}"] = float(np.mean([len(t) for t in tl]))
        stats[f"truncated_{s}"] = int(sum(len(t) > cfg.max_tokens for t in toks[s]))
    return out, vocab, stats


# ----------------------------------------------------------------------------- model
class CharCNN(nn.Module):
    def __init__(self, emb, filters):
        super().__init__()
        self.emb = nn.Embedding(98, emb, padding_idx=CHAR_PAD)
        self.convs = nn.ModuleList([nn.Conv1d(emb, filters, k, padding=k // 2) for k in (2, 3, 4)])
        self.out_dim = 3 * filters

    def forward(self, chars):                       # B, T, C
        B, T, C = chars.shape
        e = self.emb(chars.view(B * T, C)).transpose(1, 2)
        h = torch.cat([F.relu(c(e)).max(-1).values for c in self.convs], -1)
        return h.view(B, T, -1)


class Highway(nn.Module):
    def __init__(self, d, n):
        super().__init__()
        self.h = nn.ModuleList([nn.Linear(d, d) for _ in range(n)]); self.g = nn.ModuleList([nn.Linear(d, d) for _ in range(n)])
        for g in self.g: nn.init.constant_(g.bias, -1.0)          # start close to identity

    def forward(self, x):
        for h, g in zip(self.h, self.g):
            t = torch.sigmoid(g(x)); x = t * F.relu(h(x)) + (1 - t) * x
        return x


def locked_dropout(x, p, training):
    """Same dropout mask for every time step of a sequence. x: B, T, D."""
    if not training or p == 0:
        return x
    m = x.new_empty(x.size(0), 1, x.size(2)).bernoulli_(1 - p) / (1 - p)
    return x * m


class _DropW(nn.Module):
    def __init__(self, p):
        super().__init__(); self.p = p

    def forward(self, w):
        return F.dropout(w, self.p, self.training)


class URLRNN(nn.Module):
    def __init__(self, cfg: Config, vocab_size: int):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(vocab_size, cfg.emb, padding_idx=0)
        in_dim = cfg.emb
        if cfg.char_cnn:
            self.char = CharCNN(cfg.char_emb, cfg.char_filters)
            in_dim += self.char.out_dim
        if cfg.segments:
            self.seg = nn.Embedding(7, cfg.seg_emb, padding_idx=0)
            in_dim += cfg.seg_emb
        if cfg.highway:
            self.hw = Highway(in_dim, cfg.highway)
        rnn = nn.LSTM if cfg.encoder == "lstm" else nn.GRU
        d = cfg.hidden * (2 if cfg.bidirectional else 1)
        if cfg.residual_ln:
            assert cfg.layers >= 2 and cfg.pooling != "last"
            self.rnns = nn.ModuleList([rnn(in_dim if i == 0 else d, cfg.hidden, batch_first=True, bidirectional=cfg.bidirectional)
                                       for i in range(cfg.layers)])
            self.lns = nn.ModuleList([nn.LayerNorm(d) for _ in range(cfg.layers)])
        else:
            self.rnns = nn.ModuleList([rnn(in_dim, cfg.hidden, num_layers=cfg.layers, batch_first=True,
                                           bidirectional=cfg.bidirectional, dropout=cfg.dropout if cfg.layers > 1 else 0.0)])
        if cfg.weight_drop > 0:
            import torch.nn.utils.parametrize as P
            for r in self.rnns:
                for name, _ in list(r.named_parameters()):
                    if name.startswith("weight_hh"):
                        P.register_parametrization(r, name, _DropW(cfg.weight_drop))
        if cfg.pooling == "attn":
            self.att = nn.Linear(d, 1)
        pool_dim = 2 * d if cfg.pooling == "meanmax" else d
        self.drop = nn.Dropout(cfg.dropout)
        self.emb_drop = nn.Dropout(cfg.emb_dropout)
        self.head = nn.Linear(pool_dim, 1)

    def forward(self, ids, lens, chars=None, segs=None):
        if self.training and self.cfg.word_dropout > 0:
            drop = (torch.rand(ids.shape, device=ids.device) < self.cfg.word_dropout) & (ids > Vocab.UNK)
            ids = ids.masked_fill(drop, Vocab.UNK)
        x = self.emb(ids)
        if self.cfg.char_cnn:
            x = torch.cat([x, self.char(chars)], -1)
        if self.cfg.segments:
            x = torch.cat([x, self.seg(segs)], -1)
        x = self.emb_drop(x)
        if self.cfg.highway:
            x = self.hw(x)
        x = locked_dropout(x, self.cfg.locked_dropout, self.training)

        def run(r, inp):
            packed = nn.utils.rnn.pack_padded_sequence(inp, lens.cpu(), batch_first=True, enforce_sorted=False)
            out, hid = r(packed)
            out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=ids.shape[1])
            return out, hid
        if self.cfg.residual_ln:
            o = None
            for i, (r, ln) in enumerate(zip(self.rnns, self.lns)):
                out, h = run(r, x if i == 0 else o)
                o = ln(out if i == 0 else out + o)
                if i < len(self.rnns) - 1:
                    o = locked_dropout(o, self.cfg.locked_dropout, self.training)
        else:
            o, h = run(self.rnns[0], x)
        o = locked_dropout(o, self.cfg.locked_dropout, self.training)
        mask = (torch.arange(ids.shape[1], device=ids.device)[None] < lens[:, None].to(ids.device))
        if self.cfg.pooling == "last":
            hn = h[0] if isinstance(h, tuple) else h            # layers*dirs, B, H
            if self.cfg.bidirectional:
                z = torch.cat([hn[-2], hn[-1]], -1)
            else:
                z = hn[-1]
        elif self.cfg.pooling == "meanmax":
            m = mask.unsqueeze(-1).float()
            mean = (o * m).sum(1) / m.sum(1).clamp_min(1)
            mx = o.masked_fill(~mask.unsqueeze(-1), -1e4).max(1).values
            z = torch.cat([mean, mx], -1)
        else:
            a = self.att(o).squeeze(-1).masked_fill(~mask, -1e4).softmax(-1)
            z = (a.unsqueeze(-1) * o).sum(1)
        return self.head(self.drop(z)).squeeze(-1)


# ----------------------------------------------------------------------------- train / eval
def batches(x, bs, shuffle, gen=None):
    n = len(x["y"])
    idx = torch.randperm(n, generator=gen) if shuffle else torch.arange(n)
    for i in range(0, n, bs):
        b = idx[i:i + bs]
        L = int(x["lens"][b].max())
        yield {k: (v[b][:, :L] if k in ("ids", "chars", "segs") else v[b]) for k, v in x.items()}


def fwd(model, b):
    g = lambda k: b[k].to(DEVICE) if k in b else None
    return model(b["ids"].to(DEVICE), b["lens"], g("chars"), g("segs"))


@torch.no_grad()
def predict(model, x, bs=512):
    model.eval(); out = []
    for b in batches(x, bs, False):
        out.append(torch.sigmoid(fwd(model, b)).float().cpu())
    return torch.cat(out).numpy()


def best_threshold(y, p):
    pr, rc, th = precision_recall_curve(y, p)
    f1 = 2 * pr[:-1] * rc[:-1] / np.maximum(pr[:-1] + rc[:-1], 1e-12)
    return float(th[int(np.argmax(f1))]) if len(th) else 0.5


def metrics(y, p, thr):
    yp = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yp, labels=[0, 1]).ravel()
    return {"accuracy": accuracy_score(y, yp), "precision": precision_score(y, yp, zero_division=0),
            "recall": recall_score(y, yp, zero_division=0), "f1": f1_score(y, yp, zero_division=0),
            "roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "threshold": thr, "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn)}


def seed_all(s):
    import random
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def train_rnn(cfg: Config, seed: int, data, log=print, eval_test: bool = True, epoch_callback=None, save_path=None):
    """eval_test=False: tuning mode -- the test split is never encoded, predicted or scored.
    save_path: if given, the selected checkpoint (weights + config + vocabulary + val threshold) is saved there."""
    if not eval_test:
        data = {k: v for k, v in data.items() if k != "test"}
    seed_all(seed)
    t0 = time.time()
    X, vocab, stats = build_tensors(cfg, data)
    model = URLRNN(cfg, len(vocab)).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps_ep = math.ceil(len(X["train"]["y"]) / cfg.batch); total = steps_ep * cfg.epochs
    sched = None
    if cfg.schedule == "cosine":
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: (k + 1) / steps_ep if k < steps_ep else
                                                  0.5 * (1 + math.cos(math.pi * (k - steps_ep) / max(1, total - steps_ep))))
    gen = torch.Generator().manual_seed(seed)
    yv = X["val"]["y"].numpy().astype(int)
    unseen_v = (~data["val"].url.map(url_host).isin(set(data["train"].url.map(url_host)))).to_numpy()
    best, best_state, bad, hist = -1, None, 0, []
    for ep in range(1, cfg.epochs + 1):
        model.train(); tl, n = 0.0, 0; te = time.time()
        for b in batches(X["train"], cfg.batch, True, gen):
            logit = fwd(model, b)
            yb = b["y"].to(DEVICE)
            if cfg.label_smoothing > 0:
                yb = yb * (1 - cfg.label_smoothing) + 0.5 * cfg.label_smoothing
            loss = F.binary_cross_entropy_with_logits(logit, yb)
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            if sched is not None: sched.step()
            tl += float(loss.detach()) * len(b["y"]); n += len(b["y"])
        pv = predict(model, X["val"])
        vl = float(F.binary_cross_entropy(torch.tensor(pv).clamp(1e-7, 1 - 1e-7), torch.tensor(yv, dtype=torch.float32)))
        vauc = roc_auc_score(yv, pv)
        vua = roc_auc_score(yv[unseen_v], pv[unseen_v])
        sel = vua if cfg.select_on == "unseen_auc" else vauc
        hist.append({"epoch": ep, "train_loss": tl / n, "val_loss": vl, "val_auc": vauc, "val_unseen_auc": vua, "sec": time.time() - te})
        star = sel > best + 1e-4
        log(f"[{cfg.name} s{seed}] epoch {ep:02d} | train loss {tl / n:.4f} | val loss {vl:.4f} | val AUC {vauc:.4f} | unseen-host val AUC {vua:.4f} | {time.time() - te:.1f}s{' *' if star else ''}")
        if epoch_callback is not None:
            epoch_callback(ep, sel)             # e.g. Optuna reports the selection metric and may prune the trial
        if star:
            best, bad = sel, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    model.load_state_dict(best_state)
    pv = predict(model, X["val"])
    thr = best_threshold(yv, pv)
    if eval_test:
        pt = predict(model, X["test"]); yt = X["test"]["y"].numpy().astype(int)
        test_m = metrics(yt, pt, thr)
    else:
        pt, test_m = None, {"threshold": thr}
    res = {"model": cfg.name, "seed": seed, **test_m, "params": n_params,
           "best_epoch": int(np.argmax([h["val_unseen_auc" if cfg.select_on == "unseen_auc" else "val_auc"] for h in hist]) + 1), "epochs_run": len(hist),
           "train_sec": time.time() - t0, "sec_per_epoch": float(np.mean([h["sec"] for h in hist])), **stats}
    res["val_auc_best"] = float(roc_auc_score(yv, pv))
    res["val_f1_at_thr"] = float(f1_score(yv, (pv >= thr).astype(int)))
    res.update(host_breakdown(data, pv, pt, thr))
    res["val_loss_best"] = float(hist[res["best_epoch"] - 1]["val_loss"])
    res["memorisation_gap_val"] = res["val_seen_auc"] - res["val_unseen_auc"]
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"config": asdict(cfg), "vocab_itos": vocab.itos, "threshold": thr, "seed": seed,
                    "state_dict": {k: v.cpu() for k, v in model.state_dict().items()}}, save_path)
    return res, hist, pt


def load_checkpoint(path):
    """Rebuild a trained URLRNN from a checkpoint written by train_rnn(save_path=...). Returns (model, cfg, vocab, threshold)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = Config(**ck["config"])
    vocab = Vocab([], min_freq=1); vocab.itos = list(ck["vocab_itos"]); vocab.stoi = {t: i for i, t in enumerate(vocab.itos)}
    model = URLRNN(cfg, len(vocab)); model.load_state_dict(ck["state_dict"]); model.to(DEVICE).eval()
    return model, cfg, vocab, ck["threshold"]


def predict_urls(path, urls):
    """Score raw URLs with a saved checkpoint: returns (probability malicious, 0/1 prediction at the val threshold).
    URLs are normalised the same way as the training data (scheme and leading www. stripped)."""
    model, cfg, vocab, thr = load_checkpoint(path)
    norm = [re.sub(r"^(?:[a-zA-Z][\w+.-]*://)?(?:www\.)?", "", u.strip(), flags=re.I) for u in urls]   # = repo normalize_url
    X, _, _ = build_tensors(cfg, {"new": pd.DataFrame({"url": norm, "label": 0})}, vocab=vocab)
    p = predict(model, X["new"])
    return p, (p >= thr).astype(int)


def url_host(u: str) -> str:
    return _PARTS.match(u).group(1).lower()


def host_breakdown(data, pv, pt, thr):
    """Metrics separately for val/test URLs whose host does / does not occur in the train split."""
    seen = set(data["train"].url.map(url_host))
    out = {}
    for split, p in (("val", pv), ("test", pt)):
        if p is None:
            continue
        d = data[split]; m = d.url.map(url_host).isin(seen).to_numpy(); y = d.label.to_numpy()
        for tag, mk in (("seen", m), ("unseen", ~m)):
            out[f"{split}_{tag}_n"] = int(mk.sum())
            out[f"{split}_{tag}_auc"] = float(roc_auc_score(y[mk], p[mk]))
            out[f"{split}_{tag}_f1"] = float(f1_score(y[mk], (p[mk] >= thr).astype(int)))
    return out


def save_run(res, hist, probs, cfg: Config):
    d = OUT / "runs" / cfg.name
    d.mkdir(parents=True, exist_ok=True)
    s = res["seed"]
    json.dump({"config": asdict(cfg), "result": res}, open(d / f"seed_{s}.json", "w"), indent=1, default=float)
    pd.DataFrame(hist).to_csv(d / f"history_seed_{s}.csv", index=False)
    np.save(d / f"test_probs_seed_{s}.npy", probs)


# ----------------------------------------------------------------------------- pretrained transformer embeddings
@torch.no_grad()
def transformer_embeddings(model_name: str, urls: list[str], bs=128, max_len=64):
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    enc = AutoModel.from_pretrained(model_name).to(DEVICE).eval()
    outs, n_unk, n_tok = [], 0, 0
    for i in range(0, len(urls), bs):
        b = tok(urls[i:i + bs], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        if tok.unk_token_id is not None:
            n_unk += int((b["input_ids"] == tok.unk_token_id).sum()); n_tok += int(b["attention_mask"].sum())
        h = enc(**{k: v.to(DEVICE) for k, v in b.items()}).last_hidden_state
        m = b["attention_mask"].to(DEVICE).unsqueeze(-1).float()
        outs.append(((h * m).sum(1) / m.sum(1)).float().cpu())       # mean pooling over real tokens
    n_params = sum(p.numel() for p in enc.parameters())
    return torch.cat(outs).numpy(), {"encoder_params": n_params, "unk_rate": n_unk / max(1, n_tok)}
