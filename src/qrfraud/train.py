"""Training / inference loop shared by all models."""
from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from . import config as C
from .models import augment
from .payload import CharTokenizer


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@dataclass
class Split:
    """Arrays for one subset of a dataset. Images stay memory-mapped until batching."""
    images: np.ndarray            # uint8 [N, H, W] (memmap ok)
    rows: np.ndarray              # row indices into `images`
    ids: np.ndarray               # int64 [N, L] token ids
    y: np.ndarray                 # float32 [N]
    meta: pd.DataFrame            # manifest rows (for per-attack metrics)

    def __len__(self):
        return len(self.rows)


def load_dataset(name: str):
    d = C.PROC / name
    man = pd.read_parquet(d / "manifest.parquet")
    imgs = np.load(d / "images.npy", mmap_mode="r")
    return man, imgs


def make_split(man: pd.DataFrame, imgs: np.ndarray, mask, tok: CharTokenizer) -> Split:
    sub = man[mask]
    return Split(imgs, sub.index.to_numpy(), tok.encode_batch(sub.payload_model.tolist()),
                 sub.label.to_numpy(np.float32), sub.reset_index(drop=True))


def batches(split: Split, bs: int, shuffle: bool, rng: np.random.Generator | None = None,
            need_images: bool = True):
    """Yield (img uint8 [B,1,H,W], ids [B,L'], y). Token ids are trimmed to the longest
    sequence in the batch (padding is masked, so this only saves compute); images are
    skipped for payload-only models."""
    order = rng.permutation(len(split)) if shuffle else np.arange(len(split))
    for i in range(0, len(order), bs):
        j = order[i:i + bs]
        ids = split.ids[j]
        ids = ids[:, : max(1, int((ids != 0).sum(1).max()))]
        if need_images:
            r = split.rows[j]
            srt = np.argsort(r)                   # sequential memmap reads
            img = np.empty((len(j),) + split.images.shape[1:], np.uint8)
            img[srt] = split.images[r[srt]]
        else:
            img = np.zeros((len(j), 1, 1), np.uint8)
        yield torch.from_numpy(img).unsqueeze(1), torch.from_numpy(ids), torch.from_numpy(split.y[j])


def _param_groups(model: nn.Module, lr: float, lr_img: float, wd: float):
    img, rest = [], []
    for n, p in model.named_parameters():
        (img if n.startswith(("encoder.net", "img_enc.net")) else rest).append(p)
    return [{"params": img, "lr": lr_img, "weight_decay": wd},
            {"params": rest, "lr": lr, "weight_decay": wd}]


@torch.no_grad()
def predict(model, split: Split, bs: int = 256, device=None, return_emb: bool = False, **fwd):
    device = device or get_device()
    model.eval().to(device)
    probs, embs = [], []
    need = getattr(model, "modality", "") != "payload"
    for img, ids, _ in batches(split, bs, shuffle=False, need_images=need):
        img = img.to(device, non_blocking=True).float().div_(255)
        ids = ids.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            if return_emb:
                e = model.embed(img, ids, **fwd)
                logit = model.head(e).squeeze(-1)
                embs.append(e.float().cpu())
            else:
                logit = model(img, ids, **fwd)
        probs.append(torch.sigmoid(logit.float()).cpu())
    p = torch.cat(probs).numpy()
    return (p, torch.cat(embs).numpy()) if return_emb else p


def fit(model: nn.Module, train: Split, val: Split, epochs: int, bs: int = 128,
        lr: float = 1e-3, lr_img: float = 3e-4, wd: float = 0.05, seed: int = 0,
        aug: bool = True, log=print) -> tuple[nn.Module, list[dict]]:
    """AdamW + warmup/cosine; keeps the weights with the best validation AUC."""
    device = get_device()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model.to(device)
    opt = torch.optim.AdamW(_param_groups(model, lr, lr_img, wd))
    steps = epochs * math.ceil(len(train) / bs)
    warm = max(1, int(0.05 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    loss_fn = nn.BCEWithLogitsLoss()
    best, best_auc, hist = None, -1.0, []
    uses_image = getattr(model, "modality", "") in ("image", "fusion")

    for ep in range(1, epochs + 1):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for img, ids, y in batches(train, bs, shuffle=True, rng=rng, need_images=uses_image):
            img = img.to(device, non_blocking=True).float().div_(255)
            ids, y = ids.to(device, non_blocking=True), y.to(device, non_blocking=True)
            if aug and uses_image:
                img = augment(img)
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                loss = loss_fn(model(img, ids).float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * len(y)
            n += len(y)
        p = predict(model, val, device=device)
        vy = val.y
        auc = roc_auc_score(vy, p) if len(np.unique(vy)) > 1 else float("nan")
        eps = 1e-7
        vloss = float(-np.mean(vy * np.log(p + eps) + (1 - vy) * np.log(1 - p + eps)))
        rec = {"epoch": ep, "train_loss": tot / max(n, 1), "val_loss": vloss, "val_auc": auc,
               "val_acc": float(((p > 0.5) == vy).mean()), "sec": time.time() - t0}
        hist.append(rec)
        log(f"  ep {ep}/{epochs} loss {rec['train_loss']:.4f} val_loss {vloss:.4f} "
            f"val_auc {auc:.4f} acc {rec['val_acc']:.4f} ({rec['sec']:.0f}s)")
        if not (auc <= best_auc):  # also true for the first NaN
            best_auc = auc
            best = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
    if best is not None:
        model.load_state_dict(best)
    return model, hist
