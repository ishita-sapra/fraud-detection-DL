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
