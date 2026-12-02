"""Seed-robust improvement study for R5 (architecture unchanged: format-aware tokens -> word embedding + char-CNN ->
1-layer BiLSTM -> mean||max pooling -> linear).

Why: Optuna picked its winner on ONE seed. Its best trial (S 0.9403, seed 42) did not reproduce: re-training the same
configuration gave S 0.9304 / 0.9192 / 0.9236 (seeds 42 / 1 / 2), mean 0.9244 < plain R5's 0.9278. So here every
candidate is judged on the MEAN validation S over seeds 42, 1, 2 (test sets never used for the decision).

Candidates (only training settings / regularisation switches that already exist in the model, no new layers):
  P0  R5 with the 30-epoch budget (Optuna trial 0 suggested the longer cosine schedule alone helps)
  P1  P0 + word dropout 0.1   (randomly hide word ids -> rely more on the char-CNN for unique tokens)
  P2  P0 + word dropout 0.25
  P3  P0 + vocabulary min-frequency 5: 4,488 tokens instead of the 50,000 cap (min-frequency 1, 2 and 3 all give
      45-50k tokens, mostly one-off account numbers / merchant names); rare tokens then go through the char-CNN only
  P4  Optuna's wide configuration, tamed: lr 1e-3 (not 2e-3), min-frequency 2 (not 1)

    python joint_models/improve_r5.py      ->  outputs/joint/results/improve_r5_runs.csv, improve_r5_summary.json
Each run is saved (weights + val/test probabilities). Test metrics are recorded but only the validation S is used to
choose; the chosen candidate's test metrics are then read from the same runs (no re-training).
"""
import sys, json, time
from dataclasses import replace, asdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import jointrnn as J, run_joint as R
U = J.U
S = J.load_joint()
base = [m for m in R.MODELS if m.name == "R5_fmt_tokens"][0]
opt = json.load(open(R.RES / "optuna_best.json"))["config"]
CANDS = [
    ("P0_R5_30ep", replace(base), 128),
    ("P1_R5_worddrop0.1", replace(base, word_dropout=0.1), 128),
    ("P2_R5_worddrop0.25", replace(base, word_dropout=0.25), 128),
    ("P3_R5_minfreq5", replace(base, min_freq=5), 128),
    ("P4_wide_lr1e-3_minfreq2", replace(U.Config(**opt), lr=1e-3, min_freq=2), 128),
]
rows, out = [], R.RES / "improve_r5_runs.csv"
done = set()
if out.exists():
    old = pd.read_csv(out); rows = old.to_dict("records"); done = set(zip(old.model, old.seed))
for name, cfg, batch in CANDS:
    cfg = replace(cfg, name=name)
    for seed in (42, 1, 2):
        if (name, seed) in done: continue
        t0 = time.time()
        P, thr, h, info = J.train_joint(cfg, seed, S, log=R.log, epochs=30, patience=5, batch=batch,
                                        save_path=R.W / name / f"seed{seed}.pt")
        np.savez_compressed(R.W / name / f"probs_seed{seed}.npz", **P)
        rows += J.evaluate(S, P, thr, name, seed, {**info, "config": json.dumps(asdict(cfg))})
        pd.DataFrame(rows).to_csv(out, index=False)
        R.log(f"== {name} s{seed}: val S {info['S_best']:.4f} | best ep {info['best_epoch']}/{info['epochs_run']} | {(time.time() - t0) / 60:.1f} min")
d = pd.DataFrame(rows).drop_duplicates(["model", "seed"])
summ = d.groupby("model").S_best.agg(["mean", "std", "count"]).sort_values("mean", ascending=False)
ref = pd.read_csv(R.RES / "baselines_test_metrics.csv").drop_duplicates(["model", "seed"])
r5 = ref[ref.model == "R5_fmt_tokens"].S_best.mean()
best = summ.index[0]
json.dump({"validation_S_mean_std": summ.round(5).to_dict("index"), "R5_20ep_reference_S": r5,
           "chosen_by_validation": best, "beats_R5_on_validation": bool(summ.loc[best, "mean"] > r5)},
          open(R.RES / "improve_r5_summary.json", "w"), indent=1)
R.log(summ.round(4).to_string()); R.log(f"R5 (20-epoch baseline) mean S {r5:.4f} -> chosen: {best}")
