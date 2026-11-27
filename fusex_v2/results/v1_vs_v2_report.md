# QR-FuseX v1 vs v2 — diagnosis, changes and before/after metrics (3 seeds: 42, 1, 2)

Same data split, same neutralised **test** set (identical rows/URLs/donors), same epochs/patience/optimiser in both versions.
v1 results: `outputs/results_v1/` · v2 results: `outputs/QR_FuseX_v2/` · per-seed tables: `v1_vs_v2_per_seed.csv`, `v1_vs_v2_fusion_deltas.csv`, `v1_vs_v2_fusex_slices.csv`.

## 1. Why FuseX v1 had the lowest F1 (from reloading the saved v1 checkpoints)
| Finding | Evidence |
|---|---|
| Neutralised `payment_redirection` codes are undetectable from the QR for **every** model | AUC vs benign 0.49–0.51, all models, all seeds. So F1 is capped at 2·0.4933/(1+0.4933) = **0.661** (all URL-injection caught, no FP). |
| FuseX v1 learned the generator sentinel (`example.test`) instead of "unexpected URL in the merchant field" | Neutralised URL-injection recall: 0.70 ± 0.26 for FuseX (seed 1: 25th-percentile score = 0.000) vs ≥ 0.98 for the standalone image CNN. |
| Validation could not detect this | Validation AP = 1.000 for every model from epoch 1–2; 100% of FuseX val scores saturated (<0.001 or >0.999). Early stopping kept FuseX at epoch 2–3; thresholds landed at arbitrary points in a [0.01, 0.99] plateau (0.976–1.000 for FuseX). |
| Image branch under-used | Gate weight ~3% image, 92–98% joint; joint-trained image head neutral AUC 0.73 vs 0.745 standalone (aux weight only 0.2). |
| Precision was never the problem | FuseX precision 1.000 in every seed; the deficit was recall on URL injection. |

## 2. Changes in v2 (each tied to a finding above)
1. **Artifact-neutralised training augmentation** — each train URL-injection row gets a neutralised variant (sentinel URL → real malicious URL), swapped in with p = 0.5 per epoch. Applied to FuseX **and** both baselines. Redirection rows are not augmented (no in-QR signal → label noise).
2. **Neutralised validation set** — checkpoint selection on mean AP(original val, neutralised val); thresholds maximise mean F1 over both.
3. **Equal-weight deep supervision** in FuseX (image/payload/joint aux weights 1.0/1.0/1.0 instead of 0.2/0.2/0.1).
Leakage controls: URL pools are host-disjoint (test 1,787 hosts / train 22,007 / val 5,393, asserted); no neutralised payload equals any real payload (asserted); the test set is never used for training, selection or thresholds.

## 3. Before / after (neutralised test, mean ± std over 3 seeds)
| Model | Version | Precision | Recall | **F1** | AUC | AP |
|---|---|---|---|---|---|---|
| **FuseX** | v1 | 1.000 ± 0 | 0.347 ± 0.126 | **0.507 ± 0.143** | 0.735 ± 0.013 | 0.807 ± 0.016 |
| **FuseX** | v2 | 1.000 ± 0 | 0.493 ± 0.000 | **0.661 ± 0.000** | 0.743 ± 0.001 | 0.816 ± 0.000 |
| Payload-only | v1 | 1.000 | 0.393 ± 0.092 | 0.560 ± 0.098 | 0.744 ± 0.005 | 0.815 ± 0.006 |
| Payload-only | v2 | 0.999 | 0.493 ± 0.000 | 0.6605 ± 0.0002 | 0.748 ± 0.002 | 0.818 ± 0.002 |
| Image-only | v1 | 0.972 | 0.465 ± 0.012 | 0.629 ± 0.009 | 0.745 ± 0.001 | 0.813 ± 0.001 |
| Image-only | v2 | 0.974 | 0.497 ± 0.003 | 0.658 ± 0.002 | 0.748 ± 0.005 | 0.818 ± 0.002 |

FuseX neutralised URL-injection recall: 0.70 ± 0.26 → **1.00 ± 0** (every seed); redirection recall 0 → 0; benign false-positive rate 0 → 0.
Original test: FuseX F1 0.9998 → **1.0000**; payload-only 0.9998; image-only 0.985.

Per-seed neutralised F1 (FuseX / image / payload): v1 seed 42 0.534 / 0.626 / 0.448, seed 1 0.352 / 0.639 / 0.598, seed 2 0.634 / 0.622 / 0.633 → v2 0.6607 / 0.656–0.659 / 0.660–0.661 in every seed.

## 4. FuseX vs the single-modality models in v2 (paired by seed, neutralised test)
| Comparison | ΔF1 mean (min, max) | ΔAUC mean | ΔAP mean |
|---|---|---|---|
| FuseX − image-only | +0.0027 (+0.0018, +0.0046) | −0.0048 | −0.0017 |
| FuseX − payload-only | +0.0002 (0.0000, +0.0005) | −0.0045 | −0.0020 |
Group bootstrap vs the validation-chosen best unimodal model: ΔF1 95% CIs [+0.0018, +0.0076], [+0.0001, +0.0009], [0.0000, +0.0004]; ΔAP CIs all include 0.

## 5. Honest verdict
* **The FuseX F1 deficit is fixed.** F1 rose from 0.507 ± 0.143 to 0.661 ± 0.000, the seed-to-seed instability disappeared, and FuseX now catches every neutralised URL-injection code with zero false positives in all three seeds.
* **FuseX is now marginally ahead on F1 in every seed, but the margin is not practically meaningful** (+0.0002 vs payload-only, +0.003 vs image-only), and it is slightly *behind* on AUC/AP (≈ −0.005 / −0.002). All three v2 models sit at the F1 ceiling (0.661) imposed by undetectable redirections, so no QR-only model can beat another by much on this test set.
* **Most of the gain came from changes 1–2, which help every model.** The baselines rose by +0.10 (payload) and +0.03 (image) F1 as well. The fusion-specific change (3) did not change the gate (still ~97% joint, ~1% image), and its effect was not isolated by an ablation.
* What would be needed to show a real fusion benefit: a test condition where the views carry *different* information (e.g. image damage/occlusion where decoding fails, or physically tampered stickers), because here the image is an exact rendering of the payload.

## 6. Ablation: v2 data + selection with v1 loss weights (0.2/0.2/0.1), 3 seeds
Outputs: `outputs/QR_FuseX_v2_ablation_v1loss/` (run with `QRF_AUX=0.2,0.2,0.1`); tables `ablation_*.csv`.
| | Neutralised F1 (seeds 42 / 1 / 2) | AUC (mean) | URL-injection recall |
|---|---|---|---|
| Full v2 | 0.6607 / 0.6607 / 0.6607 | 0.743 | 1.000 |
| Ablation | 0.6607 / 0.6601 / 0.6603 | 0.743 | 1.000 |
Conclusion: the F1 recovery comes from changes 1–2 (neutralised training augmentation and neutralised validation for selection/thresholds); the equal loss weights (change 3) are not needed. Note that the unchanged char n-gram LR also rises from F1 0.000 to 0.658 once its threshold is chosen on neutralised validation, so threshold selection alone accounts for part of the gain (for FuseX v1 the best possible test threshold still gave only 0.617 / 0.490 in seeds 42 / 1, so the augmentation was also needed).
