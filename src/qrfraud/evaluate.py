"""Metrics with bootstrap confidence intervals."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             roc_auc_score)


def _auc(y, p):
    return roc_auc_score(y, p) if len(np.unique(y)) > 1 else np.nan


def metrics(y: np.ndarray, p: np.ndarray, thr: float = 0.5, n_boot: int = 1000,
            seed: int = 0) -> dict:
    yhat = (p >= thr).astype(int)
    out = {
        "n": len(y),
        "acc": accuracy_score(y, yhat),
        "prec": precision_score(y, yhat, zero_division=0),
        "rec": recall_score(y, yhat, zero_division=0),
        "f1": f1_score(y, yhat, zero_division=0),
        "auc": _auc(y, p),
    }
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), size=(n_boot, len(y)))
    aucs, f1s = [], []
    for b in idx:
        aucs.append(_auc(y[b], p[b]))
        f1s.append(f1_score(y[b], yhat[b], zero_division=0))
    out["auc_lo"], out["auc_hi"] = np.nanpercentile(aucs, [2.5, 97.5])
    out["f1_lo"], out["f1_hi"] = np.percentile(f1s, [2.5, 97.5])
    return out


def per_attack_recall(meta: pd.DataFrame, p: np.ndarray, thr: float = 0.5) -> dict:
    """Detection rate per malicious attack type, plus false-positive rate on benign."""
    d = meta.assign(pred=(p >= thr).astype(int))
    out = {f"recall[{a}]": g.pred.mean() for a, g in d[d.label == 1].groupby("attack_type")}
    out["fpr[benign]"] = d[d.label == 0].pred.mean()
    return out
