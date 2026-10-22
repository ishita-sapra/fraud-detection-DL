"""Group-aware splits. A 'group' is a set of samples that must never be separated
(for BanglaQR: a benign image and the malicious twin generated from it)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def group_split(groups: pd.Series, strata: pd.Series, frac=(0.70, 0.15, 0.15),
                seed: int = 0) -> np.ndarray:
    """Assign train/val/test per group, stratified by `strata`.

    `strata` is indexed either like `groups` (one value per row) or by group id.
    """
    g = pd.Series(groups).reset_index(drop=True)
    uniq = g.drop_duplicates()
    if strata.index.isin(uniq.values).all() and len(strata) == len(uniq):
        s = strata.reindex(uniq.values).fillna("na").to_numpy()
    else:
        s = pd.Series(strata).reset_index(drop=True).loc[uniq.index].to_numpy()
    rng = np.random.default_rng(seed)
    assign = {}
    for stratum in np.unique(s.astype(str)):
        ids = uniq.values[s.astype(str) == stratum]
        ids = ids[rng.permutation(len(ids))]
        n_tr = int(round(frac[0] * len(ids)))
        n_va = int(round(frac[1] * len(ids)))
        for i, gid in enumerate(ids):
            assign[gid] = "train" if i < n_tr else ("val" if i < n_tr + n_va else "test")
    out = g.map(assign).to_numpy()
    check_no_group_leak(g, out)
    return out


def check_no_group_leak(groups, split) -> None:
    per = pd.DataFrame({"g": np.asarray(groups), "s": np.asarray(split)}).groupby("g").s.nunique()
    assert (per == 1).all(), f"{(per > 1).sum()} groups span multiple splits"


def leave_one_out(man: pd.DataFrame, key: str, held: str, train_cap: int | None = None,
                  seed: int = 0) -> pd.DataFrame:
    """Hard split for BanglaQR: groups whose malicious twin has `key == held` are test only.

    Train/val use the remaining groups (keeping the original train/val assignment); test is
    the original test split restricted to held-out groups, so no pair leaks.
    key: 'attack_type' (LOAO) or 'provider' (LOPO).
    """
    mal_key = man[man.label == 1].set_index("group")[key]
    held_groups = set(mal_key[mal_key == held].index)
    gid_held = man.group.isin(held_groups)
    tr = man[(man.split == "train") & ~gid_held]
    va = man[(man.split == "val") & ~gid_held]
    te = man[(man.split == "test") & gid_held]
    if train_cap:
        keep = pd.Series(tr.group.unique()).sample(min(train_cap, tr.group.nunique()),
                                                   random_state=seed)
        tr = tr[tr.group.isin(keep)]
    out = pd.concat([tr, va, te])
    check_no_group_leak(out.group, out.split)
    return out
