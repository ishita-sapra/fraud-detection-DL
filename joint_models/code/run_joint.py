"""Stages (run in this order):  python joint_models/code/run_joint.py baselines|transformers|optuna|final|all

baselines    : R0 (professor's baseline) -> R1 -> R2 -> R3 -> R4, C1, then the joint-data changes
               R5 = R3 + format-aware tokens, R6 = R5 + R3_improved's architecture fixes (locked dropout,
               2-layer residual BiLSTM + LayerNorm); seeds 42, 1, 2; test scored; weights saved.
transformers : frozen DistilBERT / CodeBERT embeddings + LogReg / MLP heads, and the char n-gram LR reference.
optuna       : TPE (multivariate) + median pruner, 12 trials, seed 42, validation only (test never loaded);
               objective = best selection score S over epochs; base model = the best of R0-R6 on validation S.
final        : the Optuna configuration ("<base>_improved_joint") on seeds 42, 1, 2; test scored; weights saved.
"""
import sys, json, time
from dataclasses import asdict, replace
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import jointrnn as J
U = J.U

OUT = J.OUT; RES = OUT / "results"; W = OUT / "weights"
for d in (RES, W): d.mkdir(parents=True, exist_ok=True)
SEEDS = [42, 1, 2]
log = lambda *a: print(*a, flush=True)

B = dict(bidirectional=True, pooling="meanmax", max_tokens=96)
FIXES = dict(locked_dropout=0.3, residual_ln=True, layers=2)
MODELS = [
    U.Config("R0_baseline_LSTM", tokeniser="slash_q", note="professor's baseline: / ? tokens, uni-LSTM, last state"),
    U.Config("R1_BiLSTM_meanmax", tokeniser="slash_q", bidirectional=True, pooling="meanmax"),
    U.Config("R2_fine_tokens", tokeniser="fine", **B),
    U.Config("R3_char_CNN", tokeniser="fine", **B, char_cnn=True),
    U.Config("R4_attn_regularised", tokeniser="fine", **{**B, "pooling": "attn"}, char_cnn=True, dropout=0.3, emb_dropout=0.1, weight_decay=1e-4),
    U.Config("C1_char_BiLSTM", tokeniser="char", bidirectional=True, pooling="meanmax", max_tokens=200, emb=32, min_freq=1),
    U.Config("R5_fmt_tokens", tokeniser="fmt", **B, char_cnn=True, note="R3 + format-aware tokens (EMVCo fields / URL delimiters)"),
    U.Config("R6_fmt_fixes", tokeniser="fmt", **B, char_cnn=True, **FIXES, note="R5 + locked dropout + residual 2-layer LN"),
]
SPACE = {"emb": [64, 128, 192], "hidden": [128, 192, 256], "char_filters": [64, 96, 128], "char_emb": [24, 32, 48],
         "max_chars": [20, 32], "locked_dropout": [0.0, 0.2, 0.3, 0.4], "dropout": [0.0, 0.2, 0.3], "emb_dropout": [0.0, 0.1, 0.2],
         "lr": [5e-4, 1e-3, 2e-3], "weight_decay": [1e-4, 1e-3, 1e-2], "batch": [64, 128, 256], "min_freq": [1, 2, 3]}


def save_rows(rows, name):
    df = pd.DataFrame(rows); df.to_csv(RES / name, index=False); return df


def stage_baselines(S, only=None):
    rows, hist = [], []
    for cfg in MODELS:
        if only and cfg.name not in only: continue
        for seed in SEEDS:
            t0 = time.time()
            P, thr, h, info = J.train_joint(cfg, seed, S, log=log, save_path=W / cfg.name / f"seed{seed}.pt")
            rows += J.evaluate(S, P, thr, cfg.name, seed, info); hist += h
            np.savez_compressed(W / cfg.name / f"probs_seed{seed}.npz", **P)
            r = rows[-3:]
            log(f"== {cfg.name} s{seed}: Kaggle F1 {r[0]['f1']:.4f} AUC {r[0]['roc_auc']:.4f} (unseen {r[0]['unseen_host_auc']:.4f}) | "
                f"BQ orig F1 {r[1]['f1']:.4f} | BQ neutral F1 {r[2]['f1']:.4f} AUC {r[2]['roc_auc']:.4f} | S {info['S_best']:.4f} | "
                f"best ep {info['best_epoch']}/{info['epochs_run']} | {(time.time() - t0) / 60:.1f} min")
            save_rows(rows, "baselines_test_metrics.csv"); save_rows(hist, "baselines_history.csv")
    return rows


def stage_transformers(S):
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.feature_extraction.text import TfidfVectorizer
    rows = []
    keys = ["ktrain", "btrain", "alt", *J.VALS, *J.TESTS]
    feats = {}
    for short, name in (("DistilBERT", "distilbert-base-uncased"), ("CodeBERT", "microsoft/codebert-base")):
        cache = W / f"emb_{short}.npz"
        if cache.exists():
            Z = dict(np.load(cache))
        else:
            t0 = time.time(); Z = {k: U.transformer_embeddings(name, S[k].text.tolist(), max_len=512)[0] for k in keys}
            np.savez_compressed(cache, **Z); log(f"{short} embeddings: {(time.time() - t0) / 60:.1f} min")
        feats[short] = Z
    vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 4), min_df=2, sublinear_tf=True, max_features=300_000)
    vec.fit(pd.concat([S["ktrain"].text, S["btrain"].text, S["alt"].text]))
    feats["CharNgram"] = {k: vec.transform(S[k].text) for k in keys}
    for seed in SEEDS:
        idx = J.epoch_index(S, np.random.default_rng(seed))          # one static 0.5 swap draw per seed
        for short, Z in feats.items():
            import scipy.sparse as sp
            cat = sp.vstack if sp.issparse(Z["ktrain"]) else np.concatenate
            Ztr = cat([Z["ktrain"], Z["btrain"], Z["alt"]])[idx]
            ytr = np.r_[S["ktrain"].label, S["btrain"].label, S["alt"].label][idx]
            heads = []
            Cs = (0.01, 0.1, 1.0, 10.0) if short != "CharNgram" else (0.1, 1.0, 10.0)
            fits = {C: LogisticRegression(C=C, max_iter=3000, random_state=seed).fit(Ztr, ytr) for C in Cs}
            score = lambda clf: J.selection_score(S, {k: clf.predict_proba(Z[k])[:, 1] for k in J.VALS})[0]
            Cb = max(fits, key=lambda C: score(fits[C])); heads.append(("LogReg", fits[Cb], {"C": Cb}))
            if short != "CharNgram":
                heads.append(("MLP", MLPClassifier((256,), early_stopping=True, random_state=seed, max_iter=200).fit(Ztr, ytr), {}))
            for hname, clf, extra in heads:
                name = f"{short}+{hname}" if short != "CharNgram" else "Char n-gram LR"
                P = {k: clf.predict_proba(Z[k])[:, 1] for k in (*J.VALS, *J.TESTS)}
                thr = J.thresholds(S, P)
                rows += J.evaluate(S, P, thr, name, seed, {**extra, "S_best": J.selection_score(S, P)[0]})
                r = rows[-3:]
                log(f"== {name} s{seed}: Kaggle F1 {r[0]['f1']:.4f} AUC {r[0]['roc_auc']:.4f} | BQ orig F1 {r[1]['f1']:.4f} | "
                    f"BQ neutral F1 {r[2]['f1']:.4f} AUC {r[2]['roc_auc']:.4f}")
        save_rows(rows, "transformers_test_metrics.csv")
    return rows


def stage_optuna(S, n_trials=12):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    # base = the best of R0-R6 on VALIDATION (selection score S, mean of seeds 42, 1, 2); the test sets play no part
    bl = pd.read_csv(RES / "baselines_test_metrics.csv").drop_duplicates(["model", "seed"]).groupby("model").S_best.mean()
    cand = [m for m in MODELS if m.name.split("_")[0] in ("R0", "R1", "R2", "R3", "R4", "R5", "R6")]
    base = max(cand, key=lambda m: bl[m.name])
    json.dump({m.name: float(bl[m.name]) for m in cand}, open(RES / "base_selection_val_S.json", "w"), indent=1)
    log("Optuna base: " + base.name + " | validation S: " + ", ".join(f"{m.name.split('_')[0]} {bl[m.name]:.4f}" for m in cand)); rows = []

    def objective(trial):
        kw = {k: trial.suggest_categorical(k, v) for k, v in SPACE.items()}
        batch = kw.pop("batch"); cfg = replace(base, name=f"OP{trial.number:02d}", **kw)

        def cb(ep, s):
            trial.report(s, ep)
            if trial.should_prune(): raise optuna.TrialPruned()
        t0 = time.time()
        try:
            _, _, h, info = J.train_joint(cfg, 42, S, log=lambda *a: None, eval_test=False, epoch_callback=cb,
                                          epochs=30, patience=5, batch=batch)
        except optuna.TrialPruned:
            rows.append({"trial": trial.number, **kw, "batch": batch, "S": np.nan, "pruned": True, "sec": time.time() - t0})
            log(f"optuna trial {trial.number}: pruned ({time.time() - t0:.0f}s)"); save_rows(rows, "optuna_trials.csv"); raise
        rows.append({"trial": trial.number, **kw, "batch": batch, "S": info["S_best"], "best_epoch": info["best_epoch"],
                     "epochs_run": info["epochs_run"], "pruned": False, "sec": time.time() - t0})
        log(f"optuna trial {trial.number}: S {info['S_best']:.4f} (best ep {info['best_epoch']}/{info['epochs_run']}, {time.time() - t0:.0f}s) {kw} batch {batch}")
        save_rows(rows, "optuna_trials.csv")
        return info["S_best"]
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42, multivariate=True, n_startup_trials=4),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=4, n_warmup_steps=3))
    # trial 0 = the base's own settings (weight decay 0 means the protocol default 1e-3 in train_joint)
    start = {k: (128 if k == "batch" else getattr(base, k)) for k in SPACE}
    start["weight_decay"] = start["weight_decay"] or 1e-3
    assert all(start[k] in SPACE[k] for k in SPACE), start
    study.enqueue_trial(start)
    study.optimize(objective, n_trials=n_trials)
    best = dict(study.best_params); batch = best.pop("batch")
    cfg = replace(base, name=f"{base.name}_improved_joint", **best,
                  note=f"{base.name} (best of R0-R6 on validation) + Optuna (batch {batch}); selected on validation S")
    json.dump({"config": asdict(cfg), "batch": batch, "best_S_seed42": study.best_value, "epochs": 30, "patience": 5},
              open(RES / "optuna_best.json", "w"), indent=1)
    log(f"Optuna best S {study.best_value:.4f}: {best} batch {batch}")
    return cfg, batch


def stage_final(S):
    b = json.load(open(RES / "optuna_best.json")); cfg = U.Config(**b["config"]); rows, hist = [], []
    for seed in SEEDS:
        P, thr, h, info = J.train_joint(cfg, seed, S, log=log, epochs=b["epochs"], patience=b["patience"], batch=b["batch"],
                                        save_path=W / cfg.name / f"seed{seed}.pt")
        rows += J.evaluate(S, P, thr, cfg.name, seed, info); hist += h
        np.savez_compressed(W / cfg.name / f"probs_seed{seed}.npz", **P)
        # reload check: the saved weights reproduce the test probabilities
        p2, _, _ = J.predict_strings(W / cfg.name / f"seed{seed}.pt", S["bneut"].text.tolist())
        log(f"reload check seed {seed}: max |diff| on neutral test {np.abs(p2 - P['bneut']).max():.2e}")
        save_rows(rows, "final_test_metrics.csv"); save_rows(hist, "final_history.csv")
    return rows


if __name__ == "__main__":
    stage = sys.argv[1]; S = J.load_joint()
    only = sys.argv[2].split(",") if len(sys.argv) > 2 else None
    log({k: len(v) for k, v in S.items()})
    if stage in ("baselines", "all"): stage_baselines(S, only)
    if stage in ("transformers", "all"): stage_transformers(S)
    if stage in ("optuna", "all"): stage_optuna(S)
    if stage in ("final", "all"): stage_final(S)
    log("DONE", stage)
