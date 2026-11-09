"""All report figures and LaTeX tables, generated from results/ only.

Usage:  python -m qrfraud.plots [results_dir]
"""
from __future__ import annotations

import glob
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix, roc_curve

# --- palette (validated with the dataviz skill's validator, light mode) -----------------
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
MODEL_COLORS = {"M4": "#2a78d6", "M3": "#eb6834", "M1": "#1baf7a", "M2": "#eda100",
                "M4-pre": "#2a78d6", "M3-pre": "#eb6834",
                "B-ngram": "#8f8e88", "B-pix": "#b3b2ab", "B-len": "#cfcec8"}
CLASS_COLORS = {0: "#2a78d6", 1: "#eb6834"}          # benign, malicious
MODEL_LABEL = {"M1": "M1 CNN (image)", "M2": "M2 ViT (image)", "M3": "M3 Transformer (payload)",
               "M4": "M4 Fusion", "M3-pre": "M3 pretrained", "M4-pre": "M4 Fusion pretrained",
               "B-ngram": "Char n-gram LR", "B-pix": "Pixel LR", "B-len": "Length+version LR"}
DATASET_LABEL = {"kaggle_raw": "Kaggle (raw, leaky)", "kaggle_clean": "Kaggle (clean rebuild)",
                 "banglaqr": "BanglaQR (original test)", "banglaqr_neutral": "BanglaQR (neutralised)"}
SEQ = LinearSegmentedColormap.from_list("blue", ["#f4f8fd", "#9ec5f4", "#2a78d6", "#104281"])

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "legend.frameon": False,
    "lines.linewidth": 2, "figure.dpi": 150,
})


class Plotter:
    def __init__(self, res: Path):
        self.res = res
        self.fig = res / "figures"
        self.tab = res / "tables"
        self.fig.mkdir(exist_ok=True)
        self.tab.mkdir(exist_ok=True)
        self.m = pd.read_csv(res / "metrics.csv")
        self.att = pd.read_csv(res / "per_attack.csv")
        st = res / "data_stats" / "samples.csv.gz"
        self.stats = pd.read_csv(st) if st.exists() else None

    def save(self, fig, name):
        fig.savefig(self.fig / f"{name}.pdf", bbox_inches="tight")
        fig.savefig(self.fig / f"{name}.png", bbox_inches="tight", dpi=200)
        plt.close(fig)
        print("wrote", name)

    def agg(self, df):
        """Mean over seeds (CI from the first seed's bootstrap when only one seed)."""
        g = df.groupby(["exp", "model", "test"], sort=False)
        out = g[["acc", "prec", "rec", "f1", "auc", "auc_lo", "auc_hi"]].mean()
        out["auc_std"] = g.auc.std().fillna(0)
        out["n_seeds"] = g.size()
        return out.reset_index()

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _bars(ax, labels, values, colors, lo=None, hi=None, fmt="{:.3f}", xlim=(0.4, 1.0)):
        """Horizontal bars from xlim[0]; value label always sits just past the CI whisker."""
        y = np.arange(len(labels))
        ax.barh(y, [v - xlim[0] for v in values], left=xlim[0], height=0.6, color=colors)
        if lo is not None:
            ax.errorbar(values, y, xerr=[np.subtract(values, lo), np.subtract(hi, values)],
                        fmt="none", ecolor=INK2, elinewidth=1, capsize=2)
        ends = hi if hi is not None else values
        for yi, v, h in zip(y, values, ends):
            ax.text(max(h, v) + 0.012, yi, fmt.format(v), va="center", ha="left", color=INK, fontsize=8)
        ax.set_yticks(y, labels)
        ax.invert_yaxis()
        ax.set_xlim(xlim[0], xlim[1] + 0.14)
        ax.set_xticks(np.round(np.arange(np.ceil(xlim[0] * 5) / 5, xlim[1] + 1e-9, 0.2), 1))
        ax.grid(axis="y", visible=False)

    # ------------------------------------------------------------------ dataset figures
    def fig_dataset(self):
        if self.stats is None:
            return
        s = self.stats
        fig, axes = plt.subplots(1, 3, figsize=(11, 3))
        for ax, ds, title in ((axes[0], "kaggle_clean", "Kaggle-clean: URL length"),
                              (axes[1], "banglaqr", "BanglaQR: payload length")):
            d = s[s.dataset == ds]
            bins = np.linspace(d.payload_len.quantile(0.005), d.payload_len.quantile(0.995), 40)
            for lab in (0, 1):
                ax.hist(d[d.label == lab].payload_len, bins=bins, histtype="step", linewidth=2,
                        color=CLASS_COLORS[lab], label=["benign", "malicious"][lab], density=True)
            ax.set_title(title)
            ax.set_xlabel("characters")
            ax.set_ylabel("density")
            ax.legend()
        d = s[s.dataset == "kaggle_clean"]
        ct = pd.crosstab(d.qr_version, d.label, normalize="columns")
        x = ct.index.to_numpy()
        w = 0.4
        for k, lab in enumerate((0, 1)):
            axes[2].bar(x + (k - 0.5) * w, ct[lab], width=w * 0.9, color=CLASS_COLORS[lab],
                        label=["benign", "malicious"][lab])
        axes[2].set_title("Kaggle-clean: QR version (auto)")
        axes[2].set_xlabel("QR version")
        axes[2].set_ylabel("share of class")
        axes[2].legend()
        self.save(fig, "fig_dataset_lengths")

    def fig_kaggle_leak(self):
        if self.stats is None or "row_index" not in self.stats:
            return
        d = self.stats[self.stats.dataset == "kaggle_raw"].dropna(subset=["row_index"])
        fig, ax = plt.subplots(figsize=(6, 2.6))
        bins = np.linspace(0, d.row_index.max(), 60)
        for lab in (0, 1):
            ax.hist(d[d.label == lab].row_index, bins=bins, color=CLASS_COLORS[lab], alpha=0.85,
                    label=["benign", "malicious"][lab])
        ax.set_xlabel("row index embedded in the QR payload")
        ax.set_ylabel("count")
        ax.set_title("Kaggle QR set: the embedded row index separates the classes")
        ax.legend()
        self.save(fig, "fig_kaggle_leak")

    # ------------------------------------------------------------------ main results
    def fig_main(self):
        a = self.agg(self.m)
        order = ["B-len", "B-pix", "B-ngram", "M1", "M2", "M3", "M4"]
        panels = [("E1_kaggle_raw", "kaggle_raw"), ("E2_kaggle_clean", "kaggle_clean"),
                  ("E3_banglaqr", "banglaqr"), ("E3_banglaqr", "banglaqr_neutral")]
        fig, axes = plt.subplots(1, 4, figsize=(13, 3.2), sharey=False)
        for ax, (exp, test) in zip(axes, panels):
            d = a[(a.exp == exp) & (a.test == test)].set_index("model")
            ms = [m for m in order if m in d.index]
            self._bars(ax, [MODEL_LABEL[m] for m in ms], d.loc[ms, "auc"].tolist(),
                       [MODEL_COLORS[m] for m in ms], d.loc[ms, "auc_lo"].tolist(),
                       d.loc[ms, "auc_hi"].tolist(), xlim=(0.3, 1.0))
            ax.set_title(DATASET_LABEL[test])
            ax.set_xlabel("test ROC-AUC (95% bootstrap CI)")
            if ax is not axes[0]:
                ax.set_yticklabels([])
        self.save(fig, "fig_main_auc")

    def fig_roc(self):
        sets = [("E2_kaggle_clean", "kaggle_clean"), ("E3_banglaqr", "banglaqr"),
                ("E3_banglaqr", "banglaqr_neutral"), ("E1_kaggle_raw", "kaggle_raw")]
        fig, axes = plt.subplots(1, 4, figsize=(13, 3.3))
        for ax, (exp, test) in zip(axes, sets):
            for mdl in ("M1", "M2", "M3", "M4"):
                f = self.res / "preds" / f"{exp}__{mdl}__{test}__s0.npz"
                if not f.exists():
                    continue
                z = np.load(f)
                fpr, tpr, _ = roc_curve(z["y"], z["p"])
                auc = self.m[(self.m.exp == exp) & (self.m.model == mdl) & (self.m.test == test)
                             & (self.m.seed == 0)].auc.iloc[0]
                ax.plot(fpr, tpr, color=MODEL_COLORS[mdl], label=f"{mdl}  AUC {auc:.3f}")
            ax.plot([0, 1], [0, 1], color=GRID, linewidth=1)
            ax.set_title(DATASET_LABEL[test])
            ax.set_xlabel("false positive rate")
            ax.set_ylabel("true positive rate")
            ax.legend(loc="lower right", fontsize=7.5)
            ax.set_aspect("equal")
        self.save(fig, "fig_roc")

    def fig_neutral(self):
        a = self.agg(self.m[self.m.exp == "E3_banglaqr"])
        ms = [m for m in ["B-ngram", "B-pix", "M1", "M2", "M3", "M3-pre", "M4", "M4-pre"]
              if m in set(a.model)]
        o = a[a.test == "banglaqr"].set_index("model")
        n = a[a.test == "banglaqr_neutral"].set_index("model")
        fig, ax = plt.subplots(figsize=(6.5, 3.2))
        y = np.arange(len(ms))
        for yi, m in zip(y, ms):
            ax.plot([n.loc[m, "auc"], o.loc[m, "auc"]], [yi, yi], color=GRID, linewidth=3, zorder=1)
        ax.scatter(o.loc[ms, "auc"], y, s=60, color=INK2, zorder=2, edgecolor=SURFACE, linewidth=2)
        ax.scatter(n.loc[ms, "auc"], y, s=60, color=[MODEL_COLORS[m] for m in ms], zorder=3,
                   edgecolor=SURFACE, linewidth=2)
        for yi, m in zip(y, ms):
            ax.text(n.loc[m, "auc"] - 0.015, yi, f"{n.loc[m, 'auc']:.2f}", ha="right", va="center", fontsize=8)
        ax.set_yticks(y, [MODEL_LABEL[m] for m in ms])
        ax.invert_yaxis()
        ax.set_xlim(0.3, 1.02)
        ax.set_xlabel("test ROC-AUC")
        ax.set_title("BanglaQR: performance once generator artifacts are removed\n"
                     "gray dot = original test   ·   coloured dot = neutralised test", fontsize=9)
        ax.grid(axis="y", visible=False)
        self.save(fig, "fig_neutral_dumbbell")

    def fig_per_attack(self):
        d = self.att[(self.att.exp == "E3_banglaqr") & self.att.model.isin(["M1", "M2", "M3", "M4"])]
        d = d.groupby(["model", "test"]).mean(numeric_only=True).reset_index()
        cols = ["recall[provider_gui_url_injection]", "recall[payment_redirection]"]
        fig, axes = plt.subplots(1, 2, figsize=(10, 2.8), sharey=True)
        for ax, test in zip(axes, ["banglaqr", "banglaqr_neutral"]):
            dd = d[d.test == test].set_index("model")
            ms = [m for m in ["M1", "M2", "M3", "M4"] if m in dd.index]
            groups = cols + ["fpr[benign]"]
            x = np.arange(len(groups))
            w = 0.8 / len(ms)
            for k, m in enumerate(ms):
                vals = dd.loc[m, groups].to_numpy(float)
                xs = x + (k - (len(ms) - 1) / 2) * w
                ax.bar(xs, vals, width=w * 0.9, color=MODEL_COLORS[m], label=MODEL_LABEL[m])
                for xi, vi in zip(xs, vals):
                    ax.text(xi, vi + 0.015, f"{vi:.2f}", ha="center", fontsize=6.5, color=INK)
            ax.set_xticks(x, [g.replace("recall[", "recall:\n").replace("fpr[benign]", "false-positive rate\n(benign)")
                              .replace("]", "").replace("provider_gui_url_injection", "URL injection")
                              .replace("payment_redirection", "redirection") for g in groups])
            ax.set_ylim(0, 1.05)
            ax.set_title(DATASET_LABEL[test])
        axes[0].set_ylabel("rate at threshold 0.5")
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, fontsize=8)
        self.save(fig, "fig_per_attack")

    def fig_transfer(self):
        a = self.agg(self.m)
        ms = [m for m in ["M1", "M2", "M3", "M4"] if m in set(a[a.exp == "E4_zeroshot"].model)]
        zs = a[a.exp == "E4_zeroshot"].set_index("model")
        ind = a[(a.exp == "E3_banglaqr") & (a.test == "banglaqr")].set_index("model")
        src = a[(a.exp == "E2_kaggle_clean") & (a.test == "kaggle_clean")].set_index("model")
        fig, ax = plt.subplots(figsize=(6.5, 2.8))
        x = np.arange(len(ms))
        w = 0.26
        for k, (lab, d, c) in enumerate((("train Kaggle-clean, test Kaggle-clean", src, "#86b6ef"),
                                         ("train Kaggle-clean, test BanglaQR (zero-shot)", zs, "#eb6834"),
                                         ("train BanglaQR, test BanglaQR", ind, "#184f95"))):
            v = d.loc[ms, "auc"].to_numpy()
            ax.bar(x + (k - 1) * w, v, width=w * 0.9, color=c, label=lab)
            for xi, vi in zip(x + (k - 1) * w, v):
                ax.text(xi, vi + 0.01, f"{vi:.2f}", ha="center", fontsize=7)
        ax.axhline(0.5, color=INK2, linewidth=1)
        ax.set_xticks(x, [MODEL_LABEL[m] for m in ms], fontsize=8)
        ax.set_ylim(0, 1.12)
        ax.set_ylabel("test ROC-AUC")
        ax.set_title("Cross-dataset transfer: generic quishing -> payment QR", pad=34)
        ax.legend(fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)
        self.save(fig, "fig_transfer")

    def fig_hard(self):
        a = self.agg(self.m[self.m.exp.isin(["E5_loao", "E6_lopo"])])
        if a.empty:
            return
        fig, axes = plt.subplots(1, 2, figsize=(11, 3), gridspec_kw={"width_ratios": [2, 5]})
        for ax, exp, title in ((axes[0], "E5_loao", "Leave one attack type out"),
                               (axes[1], "E6_lopo", "Leave one provider out")):
            d = a[a.exp == exp]
            tests = list(dict.fromkeys(d.test))
            ms = [m for m in ["M1", "M3", "M4"] if m in set(d.model)]
            x = np.arange(len(tests))
            w = 0.8 / len(ms)
            for k, m in enumerate(ms):
                v = d[d.model == m].set_index("test").loc[tests, "auc"].to_numpy()
                ax.bar(x + (k - (len(ms) - 1) / 2) * w, v, width=w * 0.9, color=MODEL_COLORS[m],
                       label=MODEL_LABEL[m])
            ax.axhline(0.5, color=INK2, linewidth=1)
            ax.set_xticks(x, [t.replace("provider_gui_url_injection", "URL injection")
                              .replace("payment_redirection", "redirection") for t in tests], fontsize=8)
            ax.set_ylim(0, 1.05)
            ax.set_title(title)
            ax.set_xlabel("held-out (unseen in training)")
        axes[0].set_ylabel("test ROC-AUC")
        h, l = axes[1].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=8)
        self.save(fig, "fig_hard_splits")

    def fig_ablation(self):
        rows = []
        for exp, test in (("E1_kaggle_raw", "kaggle_raw"), ("E2_kaggle_clean", "kaggle_clean"),
                          ("E3_banglaqr", "banglaqr"), ("E3_banglaqr", "banglaqr_neutral")):
            d = self.agg(self.m[(self.m.exp == exp) & (self.m.test == test)]).set_index("model")
            if "M4" in d.index:
                rows.append((test, d.loc["M4", "auc"], d.loc["M4[-img]", "auc"], d.loc["M4[-pay]", "auc"]))
        if not rows:
            return
        fig, ax = plt.subplots(figsize=(7, 2.8))
        x = np.arange(len(rows))
        w = 0.26
        for k, (lab, c) in enumerate((("both modalities", "#2a78d6"), ("image zeroed", "#eb6834"),
                                       ("payload zeroed", "#1baf7a"))):
            v = [r[k + 1] for r in rows]
            ax.bar(x + (k - 1) * w, v, width=w * 0.9, color=c, label=lab)
            for xi, vi in zip(x + (k - 1) * w, v):
                ax.text(xi, vi + 0.01, f"{vi:.2f}", ha="center", fontsize=7)
        ax.axhline(0.5, color=INK2, linewidth=1)
        ax.set_xticks(x, [DATASET_LABEL[r[0]].replace(" (", "\n(") for r in rows], fontsize=8)
        ax.set_ylim(0, 1.12)
        ax.set_ylabel("test ROC-AUC")
        ax.set_title("Fusion model (M4): which modality does it rely on?", pad=30)
        ax.legend(fontsize=7.5, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
        self.save(fig, "fig_fusion_ablation")

    def fig_curves(self):
        fig, axes = plt.subplots(1, 3, figsize=(12, 2.9))
        for ax, exp in zip(axes, ("E1_kaggle_raw", "E2_kaggle_clean", "E3_banglaqr")):
            for mdl in ("M1", "M2", "M3", "M4"):
                f = self.res / "history" / f"{exp}__{mdl}__s0.json"
                if not f.exists():
                    continue
                h = pd.DataFrame(json.load(open(f)))
                ax.plot(h.epoch, h.val_auc, color=MODEL_COLORS[mdl], marker="o", markersize=4,
                        markeredgecolor=SURFACE, label=MODEL_LABEL[mdl])
            ax.set_title(DATASET_LABEL[exp.split("_", 1)[1]])
            ax.set_xlabel("epoch")
            ax.set_ylabel("validation ROC-AUC")
        axes[-1].legend(fontsize=7.5, loc="lower right")
        self.save(fig, "fig_training_curves")

    def fig_loss_curves(self):
        fig, axes = plt.subplots(1, 3, figsize=(12, 2.9))
        for ax, exp in zip(axes, ("E1_kaggle_raw", "E2_kaggle_clean", "E3_banglaqr")):
            for mdl in ("M1", "M2", "M3", "M4"):
                f = self.res / "history" / f"{exp}__{mdl}__s0.json"
                if not f.exists():
                    continue
                h = pd.DataFrame(json.load(open(f)))
                ax.plot(h.epoch, h.train_loss, color=MODEL_COLORS[mdl], label=f"{mdl} train")
                ax.plot(h.epoch, h.val_loss, color=MODEL_COLORS[mdl], linestyle=(0, (2, 2)),
                        linewidth=1.5, label=f"{mdl} val")
            ax.set_title(DATASET_LABEL[exp.split("_", 1)[1]])
            ax.set_xlabel("epoch")
            ax.set_ylabel("BCE loss")
        axes[-1].legend(fontsize=6.5, ncol=2, loc="upper right")
        self.save(fig, "fig_loss_curves")

    def fig_confusion(self):
        sets = [("E2_kaggle_clean", "kaggle_clean"), ("E3_banglaqr", "banglaqr"),
                ("E3_banglaqr", "banglaqr_neutral")]
        fig, axes = plt.subplots(1, 3, figsize=(9, 2.9))
        for ax, (exp, test) in zip(axes, sets):
            f = self.res / "preds" / f"{exp}__M4__{test}__s0.npz"
            if not f.exists():
                continue
            z = np.load(f)
            cm = confusion_matrix(z["y"], (z["p"] >= 0.5).astype(int), normalize="true")
            ax.imshow(cm, cmap=SEQ, vmin=0, vmax=1)
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center",
                            color="white" if cm[i, j] > 0.55 else INK, fontsize=10)
            ax.set_xticks([0, 1], ["benign", "malicious"])
            ax.set_yticks([0, 1], ["benign", "malicious"] if ax is axes[0] else ["", ""])
            ax.set_xlabel("predicted")
            if ax is axes[0]:
                ax.set_ylabel("true")
            ax.set_title(f"M4 - {DATASET_LABEL[test]}", fontsize=9)
            ax.grid(False)
        self.save(fig, "fig_confusion_m4")

    def fig_tsne(self):
        files = [("E2_kaggle_clean", "kaggle_clean"), ("E3_banglaqr", "banglaqr")]
        fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.6))
        for ax, (exp, test) in zip(axes, files):
            f = self.res / "embeddings" / f"{exp}__M4__{test}__s0.npz"
            if not f.exists():
                continue
            z = np.load(f)
            if len(np.unique(z["y"])) < 2:
                raise ValueError(f"{f.name} holds a single class; re-run the experiment to regenerate it")
            k = min(2000, len(z["y"]))
            xy = TSNE(2, init="pca", perplexity=min(30, k // 4), random_state=0).fit_transform(z["emb"][:k])
            groups = (z["attack"][:k] if test == "banglaqr" else np.where(z["y"][:k] == 1, "malicious", "benign"))
            names = {"benign_valid": "benign", "benign": "benign", "malicious": "malicious",
                     "provider_gui_url_injection": "URL injection", "payment_redirection": "redirection"}
            colors = {"benign": "#2a78d6", "malicious": "#eb6834", "URL injection": "#eb6834",
                      "redirection": "#1baf7a"}
            for g in dict.fromkeys(names[x] for x in groups):
                sel = np.array([names[x] == g for x in groups])
                ax.scatter(xy[sel, 0], xy[sel, 1], s=8, color=colors[g], label=g, alpha=0.8, linewidths=0)
            ax.set_title(f"M4 fused embedding - {DATASET_LABEL[test]}")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.legend(fontsize=7.5, markerscale=2)
        self.save(fig, "fig_tsne_m4")

    def fig_samples(self):
        names = [("kaggle_raw", "Kaggle raw"), ("kaggle_clean", "Kaggle clean"),
                 ("banglaqr", "BanglaQR"), ("banglaqr_neutral", "BanglaQR neutralised")]
        fig, axes = plt.subplots(2, 4, figsize=(9, 4.8))
        for j, (ds, title) in enumerate(names):
            for i in (0, 1):
                f = self.res / "samples" / f"{ds}_{i}.png"
                ax = axes[i, j]
                ax.axis("off")
                if f.exists():
                    ax.imshow(plt.imread(f), cmap="gray", vmin=0, vmax=1)
                ax.set_title(f"{title}\n{['benign', 'malicious'][i]}", fontsize=8)
        self.save(fig, "fig_samples")

    # ------------------------------------------------------------------ tables
    def tables(self):
        a = self.agg(self.m)
        a = a[~a.model.str.contains(r"\[")]

        def fmt(r):
            pm = f"$\\pm${r.auc_std:.3f}" if r.n_seeds > 1 else ""
            return (f"{MODEL_LABEL.get(r.model, r.model)} & {r.acc:.3f} & {r.prec:.3f} & {r.rec:.3f} & "
                    f"{r.f1:.3f} & {r.auc:.3f}{pm} \\\\")

        order = {m: i for i, m in enumerate(["B-len", "B-pix", "B-ngram", "M1", "M2", "M3", "M3-pre", "M4", "M4-pre"])}
        for exp, test in (("E1_kaggle_raw", "kaggle_raw"), ("E2_kaggle_clean", "kaggle_clean"),
                          ("E3_banglaqr", "banglaqr"), ("E3_banglaqr", "banglaqr_neutral"),
                          ("E4_zeroshot", "banglaqr")):
            d = a[(a.exp == exp) & (a.test == test)].copy()
            d["o"] = d.model.map(order)
            body = "\n".join(fmt(r) for r in d.sort_values("o").itertuples())
            (self.tab / f"{exp}__{test}.tex").write_text(
                "\\begin{tabular}{lccccc}\n\\toprule\nModel & Acc & Prec & Rec & F1 & AUC \\\\\n"
                f"\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n")
        for exp in ("E5_loao", "E6_lopo"):
            d = a[a.exp == exp]
            if d.empty:
                continue
            pv = d.pivot(index="test", columns="model", values="auc")
            ms = [m for m in ["M1", "M3", "M4"] if m in pv.columns]
            body = "\n".join(
                f"{t.replace('_', ' ')} & " + " & ".join(f"{pv.loc[t, m]:.3f}" for m in ms) + " \\\\"
                for t in pv.index)
            (self.tab / f"{exp}.tex").write_text(
                f"\\begin{{tabular}}{{l{'c' * len(ms)}}}\n\\toprule\nHeld out & "
                + " & ".join(ms) + f" \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n")
        a.to_csv(self.res / "metrics_summary.csv", index=False)
        print("wrote tables")

    def run(self):
        for f in (self.fig_samples, self.fig_dataset, self.fig_kaggle_leak, self.fig_main,
                  self.fig_roc, self.fig_neutral, self.fig_per_attack, self.fig_transfer,
                  self.fig_hard, self.fig_ablation, self.fig_curves, self.fig_loss_curves,
                  self.fig_confusion, self.fig_tsne, self.tables):
            try:
                f()
            except Exception as e:  # one missing input should not block the rest
                print(f"[skip] {f.__name__}: {type(e).__name__}: {e}")


if __name__ == "__main__":
    from . import config as C
    Plotter(Path(sys.argv[1]) if len(sys.argv) > 1 else C.RESULTS).run()
