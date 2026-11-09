# Work Log: Iteration 1

Dated record of decisions, findings and issues. Newest entries are at the bottom of each day.

## 2026-10-23

### Setup
- **Starting state:** the project folder contained only `dl_project_proposal.pdf`. A git repository was initialised, with `data/` and `.venv/` git-ignored.
- **Environment:**
  - Local Python 3.12 venv (created with `uv`). The system Python 3.9 could not install a `zxing-cpp` wheel.
  - Stack: torch 2.14 (MPS available on the M3 Pro), timm 1.0.30, zxing-cpp, OpenCV, scikit-learn and `qrcode`.
- **Decisions made with the user:**
  - Training runs in Colab and the report is IEEE-style LaTeX.
  - Keep the proposal's own novelty; add nothing new.
  - Deadline: first review within 3 days, so Colab runtime is capped at about 1.5 h with 1 seed.

### Literature review
- Four papers read in full: CIC-Trap4Phish, Trad & Chehab, QRïS and the BanglaQR-Quish descriptor. See [report/literature_review.tex](../report/literature_review.tex) (PDF alongside).
- MultiPhishNet (IJIC 2025) calls itself "multimodal" but fuses URL text with HTML. The proposal's novelty claim is therefore narrowed to "QR image + decoded payment payload".
- Benchmarks recorded: CIC image CNN F1 0.883 vs URL ModernBERT F1 0.993; Trad & Chehab AUC 0.913; QRïS AUC 0.912.

### Dataset audit: BanglaQR-Quish (Dataset 3)
- Downloaded from the Mendeley public API: 150 MB, CC BY 4.0, SHA-256 checksums verified.
- 25k benign and 25k malicious images, fixed QR Version 11, ECC M, 690 px.
- `source_benign_image_name` links each malicious image to a unique benign source, giving **25,000 twin pairs**.
  - → **Splits must be grouped by pair**, otherwise near-duplicate payloads leak across train and test.
- zxing-cpp decodes 100% of the sampled images. All payloads are EMVCo TLV with a valid CRC16.
- A TLV parser and re-builder (`src/qrfraud/payload.py`) round-trips 3000/3000 payloads with correct CRCs.
- Re-rendering a payload with `qrcode` (v11, M, box 10, border 4) reproduces the dataset PNG **pixel-for-pixel**. The image is therefore a deterministic function of the payload.
- **Twin-pair diff:**

  | Attack | Fields changed | Artifact |
  |---|---|---|
  | provider_gui_url_injection | `26.00` (provider GUI) | always `https://pay.example.test` or `https://wallet.example.test` |
  | payment_redirection | `26.03`, `62.0x`, provider-specific `02/04/15/44.xx/88` | new values start with `9999`, `7777`, `8888` or hex `DEAD` |

- **Saturation check** (3k-sample group split):
  - char 1–4-gram TF-IDF + logistic regression: acc 1.000, AUC 1.000;
  - the rule `"example.test" in s or "9999" in s`: acc 0.999.
  - → Payload-only is at ceiling, so fusion *cannot* show a gain on Dataset 3. The hypothesis "gap largest on Dataset 3" is untestable as framed.
- **User decision:** keep BanglaQR for the payment-specific evaluation, adding:
  - leave-one-attack-type-out splits;
  - leave-one-provider-out splits;
  - an **artifact-neutralised test set**: the sentinel values are replaced with values taken from other benign merchants of the same provider (redirection), or with real phishing URLs (GUI injection). The CRC is recomputed and the image re-rendered pixel-exactly. Labels are unchanged.

### Dataset audit: Kaggle *Benign and Malicious QR Codes* (Dataset 1)
- Downloaded anonymously through `kagglehub`, so no token is needed: 217 MB, 200k images (100k/100k), 1-bit PNGs of 370 or 410 px.
- The creator is **Samah Malibari** (Kaggle user `samahsadiq`). The proposal's citation "S. Sadiq" should be corrected.
- **Finding:** the payloads are not URLs. Each one is the printout of a pandas `Series`, for example
  `'55442    https://www.people.famouswhy.com/category/nhl_...\nName: url, dtype: object'`.

  | Artifact | Benign | Malicious |
  |---|---|---|
  | Row index embedded in payload | 0 – 99,959 | 316,263 – 416,209 |
  | URL prefix `https://www.` | 100% | 0.4% |
  | URL truncated with `...` | 54% | 50% |

  - → The labels leak through the index digit count and the prefix, in *both* image and payload. Image size alone is uninformative (52% accuracy).
- **User decision:** rebuild a clean version from the source URL list (`samahsadiq/benign-and-malicious-urls`, 632k URLs):
  - full URLs, with the scheme and `www.` stripped uniformly;
  - deduplicated after normalisation;
  - re-rendered with an automatically chosen QR version.
  - The raw set is kept only to reproduce prior-work-style numbers and to demonstrate the leakage.
- **Dataset roles in iteration 1:**
  - *Kaggle-clean* is the main test of hypothesis H (fusion vs single modality).
  - *BanglaQR* provides the payment-specific evaluation, zero-shot transfer and the hard and neutralised splits.
  - *CIC-Trap4Phish* is deferred to iteration 2: it needs a registration form and is about 1M images.

### Literature review format
- At the user's request, the review was converted to LaTeX and rewritten in a plain, single-column style: `report/literature_review.tex` and `.pdf`, with the shared bibliography in `report/refs.bib`.
- All five team members are listed as authors.
- The final report will use the same plain style.

### Implementation (src/qrfraud)
- **Data:** data is kept outside OneDrive at `~/qrfraud_data`, via the `QRF_DATA` setting.
  - Images are cached as uint8 224×224 memmaps.
  - Batches are sliced directly from the memmap. No DataLoader workers are used, which avoids Colab's 2-CPU bottleneck.
- **Kaggle-clean:**
  - 632,508 source URLs → 616,590 after removing scheme and `www.`, keeping printable ASCII of length 4–200, dropping strings that appear under both labels, and deduplicating.
  - 20k per class are sampled and rendered with ECC M, auto version, box 4 and border 4.
  - Sanity check (char 1–4-gram LR, 40k URLs): AUC 0.998 on raw URLs vs **0.975 after normalisation**. The clean task is realistic and not saturated.
- **BanglaQR-neutral:**
  - All 3,750 malicious test payloads were neutralised, with 0 skipped:
    - URL injection: real phishing URLs (12–25 characters) from the Kaggle URL list;
    - redirection: each changed field is copied from a random benign train merchant of the same provider.
  - The CRC is recomputed, the images re-rendered with v11/M/10/4, and each image decoded back to verify it.
  - The rule "example.test OR 9999/7777/8888/DEAD" falls from 100% to 51% accuracy, which is chance.
- **Models:**
  - M1 ResNet-18 (timm `resnet18.a1_in1k`);
  - M2 ViT-S/16 (`vit_small_patch16_224.augreg_in21k_ft_in1k`; ViT-B/16 was too heavy for the time budget);
  - M3 char-level Transformer (4 layers, d=128, 4 heads, max length 384, CLS pooling);
  - M4 late fusion: each encoder projected to 256 with LayerNorm, concatenated, then MLP(512→256→1).
  - M4 can zero either modality's embedding at test time, for the ablation.
- **Training:**
  - AdamW (wd 0.05), 5% warmup then cosine decay, gradient clipping at 1.0.
  - The weights with the best validation AUC are kept.
  - Light on-GPU augmentation: ±3° rotation, ±4% scale, ±3% shift, blur, contrast and noise.
- **Baselines:** char n-gram LR (payload); pixel LR on 96×96 images (Trad & Chehab-style); length+QR-version LR (structure proxy).
- **Smoke test:** the whole pipeline (E1–E6 plus plots) runs end-to-end on MPS in about 4 minutes.
- **Throughput on MPS (M3 Pro):** ResNet-18 about 150 img/s, ViT-S about 55 img/s while training.
- **Decision (user):** run the `fast` profile (full data, 1 seed) locally on the Mac. The Colab notebook is kept for reproducibility.

### Full data preparation (fast profile)
- BanglaQR: 50,000 rows, 0% decode failures. Pair-grouped split 35,000/7,500/7,500, with the leak assertion passing.
- BanglaQR-neutral: 7,500 test rows (3,750 pairs).
- Kaggle-raw: 40,000 rows (20k/20k), 0% decode failures, split 28k/6k/6k.
- Kaggle-clean: 40,000 rows, split 28k/6k/6k.

### Interrupted run and resume (23 Oct, 12:37 IST)
- **What happened:** the first full local run was interrupted. The Mac was on battery and went to sleep when the lid was closed. `pmset` shows lid sleep/wake, and `caffeinate -i` does not prevent lid-close sleep. The sleep time inflated the logged epoch times for E1-M4 (375 s → 6,731 s), and the process ended with the session.
- **Kept:** the 5 evaluations finished before the interruption (E1 baselines, M1 and M3).
- **Fix:**
  - `experiments.py` is now resumable. Finished (exp, model, test, seed) evaluations are skipped.
  - The Kaggle-clean M1/M3 encoders are checkpointed, so the pretrained BanglaQR runs (M3-pre, M4-pre) can reload them.
  - Re-recording an evaluation replaces its row instead of duplicating it.
  - Tested on the smoke results.
- **Payload batches:** these are now trimmed to the longest sequence, and image loading is skipped for M3. This is a compute-only change, because padding is masked.
- **User decision:** resume locally with ViT included, with the Mac on the charger and the lid open. The runner now uses `caffeinate -ims`.

### Moving to Colab (23 Oct, 14:18 IST)
- The Mac slept again (lid closed, battery 17%), so the local run was stopped after E1 M4 epoch 2. E1 baselines, M1 and M3 are saved.
- **User decision:** continue on Colab.
- The notebook now writes to `PROJECT/results` and resumes from the existing `metrics.csv`.
- Data prep is deterministic, so the splits match the Mac run.
- Upload bundle: `colab_upload.zip` (code, notebook, results so far; 0.6 MB).

## 2026-11-09

### Colab run completed
- The first Colab attempt used a TPU runtime. The code supports CUDA/MPS only, so it fell back to CPU, and data prep had not finished. Re-run on a **T4 GPU**: data prep took ~35 min, then all experiments resumed and finished (`=== run end`). Total: 65 evaluations.
- Results were pulled from Drive (`DL_Project/results/metrics.csv`, `per_attack.csv`).

### Key results (test ROC-AUC, seed 0)

| Model | Kaggle-raw | Kaggle-clean | BanglaQR | BanglaQR-neutral |
|---|---|---|---|---|
| Length+version LR | 0.387 | 0.564 | 0.545 | 0.546 |
| Pixel LR | 0.999 | 0.604 | 0.978 | 0.733 |
| Char n-gram LR | 1.000 | **0.975** | 1.000 | 0.757 |
| M1 CNN | 1.000 | 0.636 | 0.900 | 0.721 |
| M2 ViT | – | 0.600 | 0.646 | 0.617 |
| M3 payload | 1.000 | 0.920 | 1.000 | 0.721 |
| M4 fusion | 1.000 | 0.903 | 1.000 | **0.753** |
| M3-pre / M4-pre | – | – | 1.000 / 1.000 | 0.717 / 0.740 |

- **H is not supported on Kaggle-clean:** M4 0.903 [0.895, 0.910] vs M3 0.920 [0.913, 0.927].
- **M4 ablation:** zeroing the image gives 0.889 on clean and 0.752 on neutral, so the image adds little at test time.
- **BanglaQR-neutral:** URL-injection recall is M4 1.00 vs M3 0.46 (M3-pre 0.70). Redirection recall is ≈0 for every payload model, because a valid code pointing to a different real account is undetectable from the QR alone. This puts the AUC ceiling near 0.75, which M4 reaches.
- **E4 zero-shot (Kaggle-clean → BanglaQR):** AUC 0.36–0.60, and every model flags 100% of codes as malicious.
- **E5 (unseen attack type):** all models at chance (0.35–0.55).
- **E6 (unseen provider):** mean AUC M1 0.586, M3 0.936, M4 0.941.
- **Report:** results, discussion, limitations and the iteration-2 plan are written in `report/report.tex`. An unverified prior-work accuracy figure was removed from the comparison table.

### Final figures and report (9 Nov)
- The Drive `results` folder was copied in and promoted to `results/`. The 5 early Mac-only evaluations are superseded by the identical rows in the Drive copy.
- All figures were regenerated locally. Fixed overlapping legends and labels in the transfer, ablation and confusion-matrix charts.
- **Bug:** fusion embeddings were saved for the first 3,000 test rows. The test sets are stored benign-first, so the saved subset is all one class and the t-SNE plot is meaningless. The figure was dropped from the report and listed under Limitations. `experiments.py` now saves a random subset, and `plots.py` refuses single-class embeddings.
- The reference list is embedded in `report.tex`, so it compiles without BibTeX. `report/report.pdf` (17 pages) compiles cleanly.
