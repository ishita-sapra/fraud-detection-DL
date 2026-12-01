"""Improve R3 with general RNN techniques, selected for generalisation to UNSEEN hosts.

    python tune_r3.py all        # ablate -> combine -> search (random vs Optuna) -> final

Rules that keep the result honest
  * Every decision (which technique, which hyperparameters, which epoch, which threshold) uses the VALIDATION split only.
    During tuning the test split is not even passed to the trainer (eval_test=False).
  * The selection metric is ROC-AUC on validation URLs whose host never occurs in the training split
    ("unseen-host val AUC"), so a change is only kept if it helps on sites the model could not have memorised.
  * Each ablation / combination step is averaged over 2 seeds; search winners are re-checked on 2 further seeds.
  * Only 'final' touches the test split, once, for R3 and the chosen model on seeds 0, 1, 2.
"""
import sys, json, random, time
from dataclasses import asdict, replace
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import urlrnn as U

OUT = U.OUT / "r3_tuning"; OUT.mkdir(parents=True, exist_ok=True)
R3 = U.Config("R3_char_CNN", tokeniser="fine", bidirectional=True, pooling="meanmax", max_tokens=96, char_cnn=True,
              select_on="unseen_auc")
VALCOLS = ["val_unseen_auc", "val_auc_best", "val_f1_at_thr", "val_unseen_f1", "val_seen_auc", "memorisation_gap_val",
           "val_loss_best", "best_epoch", "epochs_run", "sec_per_epoch", "params"]
TECHNIQUES = [  # (name, settings, why)
    ("word_dropout", {"word_dropout": 0.2}, "randomly hide a token's word id so the model must use its characters/context"),
    ("highway", {"highway": 1}, "gated mixing of word and char-CNN features (char-aware LMs)"),
    ("locked_dropout", {"locked_dropout": 0.3}, "variational dropout on RNN inputs/outputs"),
    ("weight_drop", {"weight_drop": 0.3}, "DropConnect on recurrent weights (AWD-LSTM)"),
    ("residual_2layer_ln", {"residual_ln": True, "layers": 2}, "deeper BiLSTM with residual + LayerNorm"),
    ("label_smoothing", {"label_smoothing": 0.1}, "less over-confident targets"),
    ("cosine_30ep", {"schedule": "cosine", "epochs": 30, "patience": 5}, "warm-up + cosine LR, longer training"),
    ("component_tags", {"segments": True}, "tag each token host/SLD/TLD/path/query (generic URL grammar)"),
    ("digit_norm", {"digit_norm": True}, "digits -> 0 in the word vocabulary (no memorised IDs)"),
]
SPACE = {"emb": [64, 128, 192], "hidden": [128, 192, 256], "char_filters": [64, 96, 128], "char_emb": [24, 32, 48],
         "dropout": [0.0, 0.2, 0.3, 0.4], "emb_dropout": [0.0, 0.1, 0.2], "lr": [5e-4, 1e-3, 2e-3],
         "weight_decay": [0.0, 1e-4, 1e-3], "batch": [64, 128, 256], "min_freq": [1, 2, 3]}
log = lambda *a: print(*a, flush=True)


def run_val(cfg, seeds, data, tag, quiet=True):
    rows = []
    for s in seeds:
        r, h, _ = U.train_rnn(cfg, s, data, eval_test=False, log=(lambda *a: None) if quiet else print)
        rows.append({k: r[k] for k in ["model", "seed", *VALCOLS]})
        pd.DataFrame(h).to_csv(OUT / f"{tag}__{cfg.name}__s{s}_history.csv", index=False)
    df = pd.DataFrame(rows)
    json.dump({"config": asdict(cfg), "runs": rows}, open(OUT / f"{tag}__{cfg.name}.json", "w"), indent=1, default=float)
    m = df[VALCOLS].mean()
    log(f"==> [{tag}] {cfg.name}: unseen-host val AUC {m.val_unseen_auc:.4f} | val AUC {m.val_auc_best:.4f} | "
        f"val F1 {m.val_f1_at_thr:.4f} | seen-unseen gap {m.memorisation_gap_val:.4f} | best epoch {df.best_epoch.tolist()} | {m.sec_per_epoch:.1f}s/ep")
    return m


def ablate(data):
    res = {"R3": run_val(replace(R3, name="B0_R3"), [0, 1], data, "ablate")}
    for name, kw, _ in TECHNIQUES:
        res[name] = run_val(replace(R3, name=f"B_{name}", **kw), [0, 1], data, "ablate")
    df = pd.DataFrame(res).T; df["gain_unseen_auc"] = df.val_unseen_auc - df.loc["R3", "val_unseen_auc"]
    df.to_csv(OUT / "ablation_val.csv"); log(df[["val_unseen_auc", "gain_unseen_auc", "val_auc_best", "memorisation_gap_val"]].round(4))
    return df


def combine(data, abl):
    """Greedy forward selection: add helpful techniques in order of their single gain; keep one only if the
    combined unseen-host val AUC improves (2 seeds)."""
    cand = abl.drop(index="R3"); cand = cand[cand.gain_unseen_auc > 0].sort_values("gain_unseen_auc", ascending=False)
    kw_by = {n: kw for n, kw, _ in TECHNIQUES}
    chosen, kw, best = [], {}, float(abl.loc["R3", "val_unseen_auc"]); steps = []
    for n in cand.index:
        trial = {**kw, **kw_by[n]}
        m = run_val(replace(R3, name="C_" + "+".join(chosen + [n]), **trial), [0, 1], data, "combine")
        keep = m.val_unseen_auc > best + 5e-4
        steps.append({"added": n, "val_unseen_auc": float(m.val_unseen_auc), "kept": bool(keep)})
        if keep:
            chosen.append(n); kw = trial; best = float(m.val_unseen_auc)
    json.dump({"chosen": chosen, "kw": kw, "val_unseen_auc": best, "steps": steps}, open(OUT / "combine.json", "w"), indent=1)
    log(f"combined techniques: {chosen} -> unseen-host val AUC {best:.4f}")
    return chosen, kw


def _row(name, kw, r, sec, pruned=False):
    g = (lambda k: r[k]) if r else (lambda k: np.nan)
    return {"trial": name, **kw, **{k: g(k) for k in ["val_unseen_auc", "val_auc_best", "val_f1_at_thr", "best_epoch", "epochs_run"]},
            "seconds": sec, "pruned": pruned}


def search_random(data, base_kw, n, seed=0):
    rng = random.Random(seed); base = replace(R3, **base_kw); rows, tried = [], set()
    for i in range(n):
        while True:
            kw = {k: rng.choice(v) for k, v in SPACE.items()}
            if tuple(sorted(kw.items())) not in tried: tried.add(tuple(sorted(kw.items()))); break
        t0 = time.time(); r, _, _ = U.train_rnn(replace(base, name=f"RS{i:02d}", **kw), 0, data, eval_test=False, log=lambda *a: None)
        rows.append(_row(f"RS{i:02d}", kw, r, time.time() - t0))
        log(f"==> random trial {i}: unseen-host val AUC {r['val_unseen_auc']:.4f} ({time.time() - t0:.0f}s)")
    df = pd.DataFrame(rows); df.to_csv(OUT / "search_random.csv", index=False); return df


def search_optuna(data, base_kw, n, seed=0):
    """TPE sampler (multivariate) over the same space and budget, with a median pruner on per-epoch unseen-host val AUC."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    base = replace(R3, **base_kw); rows = []

    def objective(trial):
        kw = {k: trial.suggest_categorical(k, v) for k, v in SPACE.items()}

        def cb(ep, metric):
            trial.report(metric, ep)
            if trial.should_prune():
                raise optuna.TrialPruned()
        t0 = time.time()
        try:
            r, _, _ = U.train_rnn(replace(base, name=f"OP{trial.number:02d}", **kw), 0, data, eval_test=False,
                                  epoch_callback=cb, log=lambda *a: None)
        except optuna.TrialPruned:
            rows.append(_row(f"OP{trial.number:02d}", kw, None, time.time() - t0, pruned=True))
            log(f"==> optuna trial {trial.number}: pruned ({time.time() - t0:.0f}s)"); raise
        rows.append(_row(f"OP{trial.number:02d}", kw, r, time.time() - t0))
        log(f"==> optuna trial {trial.number}: unseen-host val AUC {r['val_unseen_auc']:.4f} ({time.time() - t0:.0f}s)")
        return r["val_unseen_auc"]
    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=seed, multivariate=True, n_startup_trials=4),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=4, n_warmup_steps=3))
    study.optimize(objective, n_trials=n)
    df = pd.DataFrame(rows); df.to_csv(OUT / "search_optuna.csv", index=False); return df


def search(data, base_kw, n=12):
    out = {}
    for tag, fn in (("random", search_random), ("optuna", search_optuna)):
        t0 = time.time(); df = fn(data, base_kw, n); done = df[~df.pruned]
        top = done.sort_values("val_unseen_auc", ascending=False).iloc[0]
        kw = {k: (top[k].item() if hasattr(top[k], "item") else top[k]) for k in SPACE}
        conf = run_val(replace(R3, name=f"best_{tag}", **{**base_kw, **kw}), [1, 2], data, "confirm")
        out[tag] = {"kw": kw, "best_seed0_unseen_auc": float(top.val_unseen_auc),
                    "top3_mean_unseen_auc": float(done.val_unseen_auc.nlargest(3).mean()),
                    "confirm_seeds12_unseen_auc": float(conf.val_unseen_auc), "confirm_seeds12_val_auc": float(conf.val_auc_best),
                    "full_trainings": int(len(done)), "pruned": int(df.pruned.sum()), "minutes": (time.time() - t0) / 60,
                    "best_so_far": done.val_unseen_auc.cummax().tolist()}
        log(f"[{tag}] best {out[tag]['best_seed0_unseen_auc']:.4f} | top-3 mean {out[tag]['top3_mean_unseen_auc']:.4f} | "
            f"confirmed (seeds 1,2) {out[tag]['confirm_seeds12_unseen_auc']:.4f} | {out[tag]['full_trainings']} full / {out[tag]['pruned']} pruned | {out[tag]['minutes']:.1f} min")
    json.dump(out, open(OUT / "search_summary.json", "w"), indent=1, default=float)
    winner = max(out, key=lambda t: out[t]["confirm_seeds12_unseen_auc"])
    return winner, out


def final(data, cfg):
    rows = []
    for c in (replace(R3, name="R3_char_CNN_reference", select_on="auc"), cfg):
        for s in (0, 1, 2):
            r, h, p = U.train_rnn(c, s, data, eval_test=True)
            U.save_run(r, h, p, c); rows.append(r)
    df = pd.DataFrame(rows); df.to_csv(OUT / "final_test.csv", index=False)
    cols = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "test_unseen_auc", "test_unseen_f1", "test_seen_auc"]
    log(df.groupby("model")[cols].agg(["mean", "std"]).round(4).T)
    return df


if __name__ == "__main__":
    data = U.load_data()
    t0 = time.time()
    abl = ablate(data)
    chosen, kw = combine(data, abl)
    base_kw = {**kw, "epochs": max(kw.get("epochs", 15), 30), "patience": max(kw.get("patience", 3), 5)}   # longer training budget
    winner, summ = search(data, base_kw, n=10)
    best = replace(R3, name="R3_improved", **{**base_kw, **summ[winner]["kw"]},
                   note=f"R3 + {chosen} + {winner} search; selected on unseen-host val AUC")
    json.dump({"techniques": chosen, "search_winner": winner, "config": asdict(best)}, open(OUT / "final_config.json", "w"), indent=1)
    final(data, best)
    log(f"total {(time.time() - t0) / 60:.0f} min")
