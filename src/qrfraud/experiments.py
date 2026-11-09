"""Run every iteration-1 experiment and write results/ (metrics, predictions, histories,
embeddings, dataset stats). Usage:  QRF_PROFILE=fast python -m qrfraud.experiments

E1  kaggle_raw    M1, M3, M4 + classical baselines   (reproduces leak-inflated prior numbers)
E2  kaggle_clean  M1, M2, M3, M4 + baselines         (primary test of hypothesis H)
E3  banglaqr      M1, M2, M3, M4, M3-pre, M4-pre     (payment-specific; also on neutralised test)
E4  zero-shot     E2 models -> banglaqr test         (cross-dataset transfer, novelty #3)
E5  LOAO          leave-one-attack-type-out on banglaqr
E6  LOPO          leave-one-provider-out on banglaqr
"""
from __future__ import annotations

import json
import time

import torch

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.preprocessing import StandardScaler

from . import config as C
from .evaluate import metrics, per_attack_recall
from .models import build_model
from .payload import CharTokenizer
from .splits import leave_one_out
from .train import fit, get_device, load_dataset, make_split, predict

LR = {  # (lr for payload/head params, lr for pretrained image backbone)
    "M1": (1e-3, 3e-4), "M2": (5e-4, 1e-4), "M3": (5e-4, 5e-4), "M4": (5e-4, 3e-4),
}


class Runner:
    def __init__(self):
        self.p = C.get_profile()
        self.tok = CharTokenizer(max_len=384)
        self.out = C.RESULTS
        for sub in ("preds", "history", "embeddings", "data_stats", "samples", "checkpoints"):
            (self.out / sub).mkdir(parents=True, exist_ok=True)
        # Resume: keep rows from earlier (interrupted) runs and skip finished evaluations.
        load = lambda f: pd.read_csv(self.out / f).to_dict("records") if (self.out / f).exists() else []
        self.metric_rows, self.attack_rows = load("metrics.csv"), load("per_attack.csv")
        self.done = {(r["exp"], r["model"], r["test"], int(r["seed"])) for r in self.metric_rows}
        self._cache = {}
        self.logf = open(self.out / "run_log.txt", "a")
        self.log(f"=== run start {time.ctime()} profile={self.p.name} device={get_device()} "
                 f"(resuming with {len(self.done)} finished evaluations)")

    def todo(self, seed, *pairs):
        """True if any (exp, model, test) evaluation for this seed is still missing."""
        return any((e, m, t, seed) not in self.done for e, m, t in pairs)

    def ckpt(self, exp, kind, seed):
        return self.out / "checkpoints" / f"{exp}__{kind}__s{seed}.pt"

    def log(self, msg):
        print(msg, flush=True)
        self.logf.write(msg + "\n")
        self.logf.flush()

    # ------------------------------------------------------------------ data
    def data(self, name):
        if name not in self._cache:
            self._cache[name] = load_dataset(name)
        return self._cache[name]

    def splits(self, name, man=None):
        m0, imgs = self.data(name)
        man = m0 if man is None else man
        return {s: make_split(m0, imgs, m0.index.isin(man.index[man.split == s]), self.tok)
                for s in ("train", "val", "test") if (man.split == s).any()}

    def test_split(self, name):
        m, imgs = self.data(name)
        return make_split(m, imgs, m.split == "test", self.tok)

    # ------------------------------------------------------------------ train / eval
    def train(self, kind, sp, exp, seed, epochs, init=None):
        model = build_model(kind)
        if init is not None:
            model.load_pretrained_encoders(*init)
        lr, lr_img = LR[kind]
        self.log(f"[{exp}] train {kind} seed={seed} n_train={len(sp['train'])}")
        model, hist = fit(model, sp["train"], sp["val"], epochs=epochs, bs=self.p.batch_size,
                          lr=lr, lr_img=lr_img, seed=seed, log=self.log)
        with open(self.out / "history" / f"{exp}__{kind}{'-pre' if init else ''}__s{seed}.json", "w") as f:
            json.dump(hist, f, indent=1)
        return model

    def record(self, exp, model_name, test_name, seed, y, p, meta, save=True):
        key = (exp, model_name, test_name, seed)
        same = lambda row: (row["exp"], row["model"], row["test"], int(row["seed"])) == key
        self.metric_rows = [row for row in self.metric_rows if not same(row)]
        self.attack_rows = [row for row in self.attack_rows if not same(row)]
        r = {"exp": exp, "model": model_name, "test": test_name, "seed": seed, **metrics(y, p)}
        self.metric_rows.append(r)
        self.done.add(key)
        self.attack_rows.append({"exp": exp, "model": model_name, "test": test_name, "seed": seed,
                                 **per_attack_recall(meta, p)})
        if save:
            np.savez_compressed(self.out / "preds" / f"{exp}__{model_name}__{test_name}__s{seed}.npz",
                                y=y, p=p, attack=meta.attack_type.to_numpy().astype(str),
                                provider=meta.provider.to_numpy().astype(str))
        self.log(f"   -> {model_name:10s} on {test_name:18s} acc {r['acc']:.4f} f1 {r['f1']:.4f} "
                 f"auc {r['auc']:.4f} [{r['auc_lo']:.4f},{r['auc_hi']:.4f}]")
        self.flush()

    def evaluate(self, model, exp, name, test, test_name, seed, ablate=False, emb=False):
        if emb:
            p, e = predict(model, test, return_emb=True)
            # Random subset (test sets are stored benign-first, so a prefix would be one class).
            k = min(3000, len(e))
            idx = np.sort(np.random.default_rng(seed).choice(len(e), k, replace=False))
            np.savez_compressed(self.out / "embeddings" / f"{exp}__{name}__{test_name}__s{seed}.npz",
                                emb=e[idx], y=test.y[idx], attack=test.meta.attack_type.to_numpy()[idx].astype(str))
        else:
            p = predict(model, test)
        self.record(exp, name, test_name, seed, test.y, p, test.meta)
        if ablate:  # zero out one modality's embedding at test time
            for flag, tag in (("drop_image", "-img"), ("drop_payload", "-pay")):
                pa = predict(model, test, **{flag: True})
                self.record(exp, f"{name}[{tag}]", test_name, seed, test.y, pa, test.meta, save=False)

    def flush(self):
        pd.DataFrame(self.metric_rows).to_csv(self.out / "metrics.csv", index=False)
        pd.DataFrame(self.attack_rows).to_csv(self.out / "per_attack.csv", index=False)

    # ------------------------------------------------------------------ classical baselines
    def baselines(self, exp, sp, extra_tests=()):
        tr, te = sp["train"], sp["test"]
        tests = [(exp.split("_", 1)[1], te), *extra_tests]
        if not self.todo(0, *[(exp, b, tn) for b in ("B-ngram", "B-len", "B-pix") for tn, _ in tests]):
            return
        # B-ngram: TF-IDF char 1-4 grams + logistic regression on the payload string
        v = TfidfVectorizer(analyzer="char", ngram_range=(1, 4), min_df=2, max_features=200_000)
        clf = LogisticRegression(max_iter=2000, C=4).fit(v.fit_transform(tr.meta.payload_model), tr.y)
        for tn, t in tests:
            self.record(exp, "B-ngram", tn, 0, t.y, clf.predict_proba(v.transform(t.meta.payload_model))[:, 1], t.meta)
        # B-len: payload length + QR version only (structural proxy, secondary RQ)
        f = lambda s: np.c_[s.meta.payload_model.str.len(), s.meta.qr_version]
        sc = StandardScaler().fit(f(tr))
        clf = LogisticRegression(max_iter=1000).fit(sc.transform(f(tr)), tr.y)
        for tn, t in tests:
            self.record(exp, "B-len", tn, 0, t.y, clf.predict_proba(sc.transform(f(t)))[:, 1], t.meta)
        # B-pix: logistic regression on flattened 96x96 pixels (Trad & Chehab-style)
        pix = lambda s: np.stack([np.asarray(Image.fromarray(np.asarray(s.images[i])).resize((96, 96), Image.BOX))
                                  for i in s.rows]).reshape(len(s), -1).astype(np.float32) / 255
        Xtr = pix(tr)
        sc = StandardScaler().fit(Xtr)
        clf = SGDClassifier(loss="log_loss", alpha=1e-3, max_iter=30, random_state=0).fit(sc.transform(Xtr), tr.y)
        for tn, t in tests:
            self.record(exp, "B-pix", tn, 0, t.y, clf.predict_proba(sc.transform(pix(t)))[:, 1], t.meta)

    # ------------------------------------------------------------------ dataset stats
    def dump_stats(self):
        if (self.out / "data_stats" / "samples.csv.gz").exists():
            return
        frames = []
        for name in ("banglaqr", "banglaqr_neutral", "kaggle_raw", "kaggle_clean"):
            m, imgs = self.data(name)
            frames.append(pd.DataFrame({
                "dataset": name, "label": m.label, "attack_type": m.attack_type,
                "provider": m.provider, "split": m.split, "qr_version": m.qr_version,
                "payload_len": m.payload_model.str.len()}))
            if name == "kaggle_raw":
                frames[-1]["row_index"] = m.row_index.to_numpy()
            for lab in (0, 1):  # example images for the report
                i = int(m.index[m.label == lab][0])
                Image.fromarray(np.asarray(imgs[i])).save(self.out / "samples" / f"{name}_{lab}.png")
                with open(self.out / "samples" / f"{name}_{lab}.txt", "w") as f:
                    f.write(m.loc[i, "payload"])
        pd.concat(frames).to_csv(self.out / "data_stats" / "samples.csv.gz", index=False)

    # ------------------------------------------------------------------ experiments
    def run(self):
        p = self.p
        self.dump_stats()
        bq_test, bq_neutral = self.test_split("banglaqr"), self.test_split("banglaqr_neutral")

        # E1 - Kaggle raw (leaky)
        sp = self.splits("kaggle_raw")
        self.baselines("E1_kaggle_raw", sp)
        for seed in p.seeds:
            for kind in ("M1", "M3", "M4"):
                if not self.todo(seed, ("E1_kaggle_raw", kind, "kaggle_raw")):
                    continue
                m = self.train(kind, sp, "E1_kaggle_raw", seed, self._ep(kind))
                self.evaluate(m, "E1_kaggle_raw", kind, sp["test"], "kaggle_raw", seed, ablate=kind == "M4")

        # E2 - Kaggle clean (primary H test) + E4 zero-shot to BanglaQR
        sp = self.splits("kaggle_clean")
        self.baselines("E2_kaggle_clean", sp)
        pre = {}
        for seed in p.seeds:
            kinds = ("M1", "M2", "M3", "M4") if p.run_vit else ("M1", "M3", "M4")
            for kind in kinds:
                ck = self.ckpt("E2_kaggle_clean", kind, seed)
                if not self.todo(seed, ("E2_kaggle_clean", kind, "kaggle_clean"),
                                 ("E4_zeroshot", kind, "banglaqr")) and (kind == "M2" or kind == "M4" or ck.exists()):
                    if kind in ("M1", "M3") and seed == p.seeds[0]:
                        m = build_model(kind)
                        m.load_state_dict(torch.load(ck, map_location="cpu"))
                        pre[kind] = m
                    continue
                m = self.train(kind, sp, "E2_kaggle_clean", seed, self._ep(kind))
                if kind in ("M1", "M3"):
                    torch.save(m.state_dict(), ck)
                self.evaluate(m, "E2_kaggle_clean", kind, sp["test"], "kaggle_clean", seed,
                              ablate=kind == "M4", emb=kind == "M4")
                self.evaluate(m, "E4_zeroshot", kind, bq_test, "banglaqr", seed)
                if seed == p.seeds[0] and kind in ("M1", "M3"):
                    pre[kind] = m.cpu()

        # E3 - BanglaQR in-domain (+ neutralised test), scratch vs staged pretraining
        sp = self.splits("banglaqr")
        self.baselines("E3_banglaqr", sp, extra_tests=[("banglaqr_neutral", bq_neutral)])
        for seed in p.seeds:
            kinds = ("M1", "M2", "M3", "M4") if p.run_vit else ("M1", "M3", "M4")
            for kind in kinds:
                if not self.todo(seed, ("E3_banglaqr", kind, "banglaqr"), ("E3_banglaqr", kind, "banglaqr_neutral")):
                    continue
                m = self.train(kind, sp, "E3_banglaqr", seed, self._ep(kind))
                self.evaluate(m, "E3_banglaqr", kind, sp["test"], "banglaqr", seed,
                              ablate=kind == "M4", emb=kind == "M4")
                self.evaluate(m, "E3_banglaqr", kind, bq_neutral, "banglaqr_neutral", seed,
                              ablate=kind == "M4")
            if self.todo(seed, ("E3_banglaqr", "M3-pre", "banglaqr"), ("E3_banglaqr", "M3-pre", "banglaqr_neutral")):
                m = build_model("M3")
                m.encoder.load_state_dict(pre["M3"].encoder.state_dict())
                m = self._train_init(m, "M3-pre", sp, seed)
                self.evaluate(m, "E3_banglaqr", "M3-pre", sp["test"], "banglaqr", seed)
                self.evaluate(m, "E3_banglaqr", "M3-pre", bq_neutral, "banglaqr_neutral", seed)
            if self.todo(seed, ("E3_banglaqr", "M4-pre", "banglaqr"), ("E3_banglaqr", "M4-pre", "banglaqr_neutral")):
                m = self.train("M4", sp, "E3_banglaqr", seed, p.epochs_fusion, init=(pre["M1"], pre["M3"]))
                self.evaluate(m, "E3_banglaqr", "M4-pre", sp["test"], "banglaqr", seed)
                self.evaluate(m, "E3_banglaqr", "M4-pre", bq_neutral, "banglaqr_neutral", seed)

        # E5 / E6 - hard generalisation splits on BanglaQR (seed 0)
        man, _ = self.data("banglaqr")
        for exp, key, values in (("E5_loao", "attack_type", ["provider_gui_url_injection", "payment_redirection"]),
                                 ("E6_lopo", "provider", sorted(man.provider.unique()))):
            for held in values:
                sub = leave_one_out(man, key, held, train_cap=p.hard_split_groups)
                hsp = self.splits("banglaqr", sub)
                for kind in ("M1", "M3", "M4"):
                    if not self.todo(0, (exp, kind, held)):
                        continue
                    m = self.train(kind, hsp, f"{exp}[{held}]", 0, p.epochs_hard)
                    self.evaluate(m, exp, kind, hsp["test"], held, 0)
        self.log(f"=== run end {time.ctime()}")

    def _ep(self, kind):
        return {"M1": self.p.epochs_img, "M2": self.p.epochs_img,
                "M3": self.p.epochs_payload, "M4": self.p.epochs_fusion}[kind]

    def _train_init(self, model, name, sp, seed):
        lr, lr_img = LR["M3"]
        self.log(f"[E3_banglaqr] train {name} seed={seed}")
        model, hist = fit(model, sp["train"], sp["val"], epochs=self.p.epochs_payload,
                          bs=self.p.batch_size, lr=lr, lr_img=lr_img, seed=seed, log=self.log)
        with open(self.out / "history" / f"E3_banglaqr__{name}__s{seed}.json", "w") as f:
            json.dump(hist, f, indent=1)
        return model


if __name__ == "__main__":
    Runner().run()
