# Literature Review: QR-Code Fraud ("Quishing") Detection

*Iteration 1, compiled 2026-10-23. PDFs of the core papers are in [papers/](papers/).*

## 1. Scope and method

The proposal targets **payment-QR fraud detection by fusing image and decoded-payload signals**. Literature was gathered by:
1. following the proposal's 8 references;
2. forward and backward citation chasing from the three most cited quishing papers;
3. targeted searches for "multimodal QR phishing", "quishing dataset" and "payment QR fraud", run on arXiv, Google Scholar, Mendeley Data and Kaggle.

Four papers were read in full because they define the benchmarks and datasets this project builds on (§2). Others are summarised more briefly (§3).

---

## 2. Core papers (read in full)

### 2.1 Nejati et al., *CIC-Trap4Phish: A Unified Multi-Format Dataset for Phishing and Quishing Attachment Detection*, arXiv:2602.09015 (2026)

**Problem.** Phishing datasets are fragmented by file type. The paper releases a single benchmark covering Word, Excel, PDF, HTML and QR-code attachments.

**Data (QR part).**
- 1,005,000 QR images: 430k benign and 575k malicious, so the set is *not* balanced.
- The images were generated with a Python script from about 1.05M URLs.
- Benign URL sources: Chakraborty and PhiUSIIL.
- Malicious URL sources: Nazario, Phishing Pot, PhiUSIIL, the Cambridge Cybercrime Centre and an adversarial generator.
- Distribution: a CIC download form (registration required).

**Method.** Two *separate* pipelines:
- a "basic CNN" on the QR images (no architecture details given);
- lightweight language models on the decoded URL: BERT-Tiny, DeBERTa-v3, ModernBERT and DeepSeek-R1-Distill-Qwen.

**Results (Table XII, macro-averaged).**

| Modality | Model | Precision | Recall | F1 |
|---|---|---|---|---|
| Image | basic CNN | 0.930 | 0.840 | **0.883** |
| URL | BERT-Tiny | 0.986 | 0.986 | 0.986 |
| URL | DeBERTa-v3 | 0.992 | 0.992 | 0.992 |
| URL | ModernBERT | 0.994 | 0.992 | **0.993** |
| URL | DeepSeek-R1 | 0.961 | 0.961 | 0.961 |

**Key analysis.**
- Benign and malicious QR images are nearly inseparable visually: silhouette score 0.002, centre-to-intra-class ratio 0.067 and SSIM about 0.34–0.35 between the classes.
- In the decoded URLs, malicious samples have more digits (Cohen's d +0.68), more symbols (+0.80), more IPv4 patterns (+0.57) and longer paths.
- The authors conclude that "the discriminative data exists within text encoding", not in image content.

**Limitations.**
- The CNN is under-specified.
- No accuracy or AUC is reported for QR.
- The two modalities are **never combined**.
- The class imbalance is not discussed for the QR evaluation.

**Relevance.**
- It is the strongest published benchmark for both modalities.
- It is the reference point for our Model 1 (CNN) and Model 3 (payload).
- Its unfused, side-by-side evaluation is exactly the gap that proposal novelty #1 addresses.

### 2.2 Trad & Chehab, *Detecting Quishing Attacks with Machine Learning Techniques Through QR Code Analysis*, arXiv:2505.03451 (v2, Apr 2026)

**Problem.** Detect quishing *without decoding* the payload, so that no malicious content is ever resolved.

**Data.**
- 10,000 PhishStorm URLs (5k/5k), of which 9,987 fit in a QR code.
- All codes rendered at a fixed **Version 13**, ECC L, box size 1, border 0, giving 69×69 px images.
- 80/20 train/test split with 10-fold CV for tuning.
- Public on GitHub as pickles.

**Method.** Each 69×69 image is flattened into 4,761 pixel features and fed to LR, DT, RF, NB, LightGBM and XGBoost. Pixels are then pruned using feature importance.

**Results.** LightGBM is best:
- Accuracy 0.829, F1 0.821, AUC 0.911.
- AUC rises to 0.913 after pruning.
- Naïve Bayes improves most from pruning (AUC 0.653 → 0.801).

**Key insight.**
- The authors state explicitly that the models capture "statistical regularities in how different types of payloads are translated into QR structures through the encoding process". In other words, the image signal is a *re-encoding of the payload*, not visual evidence of malice.
- Fixing the version was deliberate, so that image size cannot act as a shortcut.

**Limitations.**
- Classical ML only.
- Small dataset.
- Controlled renders with no real-world capture.
- The authors list CNN/ViT models and robustness to print/capture as future work.

**Relevance.**
- Motivates our Models 1–2 (CNN/ViT on pixels).
- Its fixed-version design is the right control for our secondary research question: how much signal is in the image alone?

### 2.3 Akram, Sood & Hassan, *QRïS: A Preemptive Novel Method for Quishing Detection Through Structural Features of QR*, arXiv:2510.17175 (2025)

**Problem.** Interpretable, pre-scan quishing detection that never decodes the payload.

**Data.**
- 400k QR codes generated from the PhiUSIIL and Mendeley phishing-URL datasets, organised as two 200k balanced feature sets.
- The QR version and ECC level are left to the `qrcode` library to choose automatically.

**Method.**
- The image is binarised to a *module* grid, using the finder pattern to estimate module size.
- 24 features are extracted:
  - 5 protocol-level: version, ECC level, mask pattern, alignment-pattern count and remainder bits;
  - 19 statistical: densities, transitions, entropy, quadrant densities and asymmetry.
- Classifiers are XGBoost and Random Forest, tuned with Optuna.

**Results.**
- XGBoost on Feat-DataSet-1: test accuracy 83.18%, F1 83.75%, AUC 0.912.
- On Feat-DataSet-2: 80.05% accuracy, AUC 0.882.
- A mobile app achieved 18/20 correct scans.
- The authors' comparison table reports CNN accuracies of 96–98% on smaller QR sets.

**Key insight.**
- Because version and ECC are auto-selected, **version encodes payload length**. The paper's own case study shows the phishing example with a "higher version, low ECC".
- So the structural features are mostly proxies for URL length and character set.

**Limitations.**
- Works only on plain black-and-white codes.
- Lower accuracy than black-box models.
- Mislabels the Kaggle dataset author. The creator is S. Malibari, username `samahsadiq`.

**Relevance.**
- An interpretable baseline family.
- Supports the hypothesis that image-only accuracy on quishing sets is largely **length/density leakage**. This is our secondary research question.

### 2.4 Tahmid, Choudhury, Abedin, Shanto & Sultana, *BanglaQR-Quish* dataset, Mendeley Data V2, doi:10.17632/pz95pr8pyd.2 (Jul 2026)

**Problem.** The first public QR dataset in which fraud is defined at the **payment-payload** level rather than as generic malicious URLs.

**Data.**
- 50,000 PNGs: 25k benign and 25k malicious.
- 5 Bangladeshi provider templates: bKash, Nagad, TallyPay, MTB and DBBL/NexusPay.
- Payloads are EMVCo merchant-presented TLV with a recomputed CRC.
- All images rendered at a **fixed Version 11**, ECC M, 690×690 px.
- Two attacks:
  - *provider-GUI URL injection* (12.5k);
  - *payment redirection* (12.5k).
- `metadata.csv` links every malicious image to its benign source, giving exactly one malicious twin per benign image.

**Licence.** CC BY 4.0. No accompanying paper or benchmark exists yet.

**Our audit (see [worklog.md](worklog.md)).**
- Re-rendering a payload with the stated settings reproduces the PNG *pixel-for-pixel*.
- Diffing each twin pair shows exactly what each attack changes:
  - URL injection replaces field `26.00` (for example `com.bkash`) with `https://{pay|wallet}.example.test`.
  - Payment redirection rewrites account and reference fields with sentinel prefixes: `9999…`, `7777…`, `8888…` or the hex `DEAD…`.
- Two string rules ("contains `example.test`" OR "contains `9999`") classify **99.9%** of a 3k sample correctly.
- A char n-gram logistic regression reaches **AUC 1.000**.
- Conclusion: the payload task is saturated by generator artifacts.

**Relevance.**
- The only payment-specific resource, so it is required for proposal novelty #2.
- It cannot test the fusion hypothesis as-is.
- It needs group-aware splits, because twin pairs leak across splits.
- It needs artifact-neutralised evaluation.

---

## 3. Other related work (summarised)

| Work | Modality | Data | Result | Note |
|---|---|---|---|---|
| Alsuhibany, *Sensors* 25(13):3855 (2025) | Image (tamper-proof generation + NN verification) | 5k QR | — | Cryptographic and visual authentication; addresses problem (A), not phishing |
| Malibari ("samahsadiq"), Kaggle *Benign and Malicious QR Codes* (2022/23) | Image | 200k, "version 2" | — | **Our audit:** payloads encode a pandas `Series` printout (`"<row idx>    <url…>\nName: url, dtype: object"`). Benign row index ≤ 99,959 vs malicious ≥ 316,263, and 100% of benign URLs start with `https://www.`, so the labels leak trivially |
| CMES 2026, *Efficient malicious QR code detection…* | Image (CNN+LSTM/GRU) | Kaggle 200k | High accuracy reported | Results on a leaky benchmark; need re-validation |
| Khalifa & Shah, *MultiPhishNet*, IJIC (May 2025) | URL text + HTML (FastText, char embeddings, SBERT, multi-head attention) | Multilingual phishing set | Acc 97.76%, AUC 0.995 | "Multimodal", but fuses **text modalities**: no QR pixels, no payment payload |
| Chelouah & Nwaekwu, *Information* 17(1):39 (2026) | Tabular payment-card features | Card transactions | — | Payment fraud with DL, but no QR imagery |
| Alaca & Çelik, *Computers & Security* 126 (2023) | Image (MobileNetV2/ShuffleNet + HHO) | 6k QR of IDS2018 records | 95.9% | Not phishing; QR as a data carrier |
| Lourenço et al., ASIANCON (2023) | Image (custom CNN, ResNet50, VGG19) | 45.3k | 97.1% (custom CNN) | Imbalanced; no leakage analysis |
| Galadima, Mendeley (2025) | Image | 1k QR | — | Small; varied ECC and density |

---

## 4. Benchmark summary (numbers we compare against)

| Dataset | Modality | Best published | Source |
|---|---|---|---|
| CIC-Trap4Phish QR | Image CNN | F1 0.883 | Nejati et al. 2026 |
| CIC-Trap4Phish QR | Decoded URL (ModernBERT) | F1 0.993 | Nejati et al. 2026 |
| PhishStorm-QR (v13, 69 px) | Pixels → LightGBM | AUC 0.913, Acc 0.829 | Trad & Chehab 2026 |
| PhiUSIIL-QR (auto version) | 24 structural features → XGBoost | AUC 0.912, Acc 0.832 | Akram et al. 2025 |
| BanglaQR-Quish | — | none published | — |

---

## 5. Gap analysis and how this project positions itself

1. **No fusion of QR pixels with decoded payload.**
   - CIC-Trap4Phish evaluates image and URL side by side but never fuses them.
   - MultiPhishNet's "multimodal" means URL text plus HTML.
   - Trad & Chehab and QRïS deliberately avoid the payload.
   - So the proposal's novelty #1 stands, narrowed to: *joint image + decoded-payment-payload modelling for QR fraud*.
2. **No payment-payload QR fraud model.** Every model above labels a QR as malicious because its URL is malicious. BanglaQR-Quish is the only payment-payload resource, and no model has been published on it. Novelty #2 stands.
3. **No cross-dataset evaluation.** Every paper trains and tests on one generator. Novelty #3 (transfer from generic quishing to payment-QR) is untested in the literature.
4. **New gap found during this review: benchmark validity.**
   - Image-only "quishing detection" works because QR encoding re-expresses payload length and content (Trad & Chehab; QRïS's version feature).
   - The two most accessible datasets carry **label-leaking generator artifacts**:
     - Kaggle: row index and URL-prefix leak.
     - BanglaQR: sentinel values and placeholder URLs.
   - No paper controls for this.
   - Iteration 1 therefore evaluates on a leakage-controlled rebuild of the Kaggle set and on artifact-neutralised BanglaQR test sets. Both are evaluation protocols in service of the proposal's research questions, not new modelling claims.

## References

[1] S. A. Alsuhibany, "Innovative QR code system for tamper-proof generation and fraud-resistant verification," *Sensors* 25(13):3855, 2025.
[2] M. W. Akram, K. Sood, M. U. Hassan, "QRïS: A preemptive novel method for quishing detection through structural features of QR," arXiv:2510.17175, 2025.
[3] F. Trad, A. Chehab, "Detecting quishing attacks with machine learning techniques through QR code analysis," arXiv:2505.03451, 2025 (v2 2026).
[4] F. Nejati et al., "CIC-Trap4Phish: A unified multi-format dataset for phishing and quishing attachment detection," arXiv:2602.09015, 2026.
[5] S. Malibari, "Benign and malicious QR codes," Kaggle (samahsadiq/benign-and-malicious-qr-codes), 2022.
[6] "Efficient malicious QR code detection system using an advanced deep learning approach," *CMES*, 2026.
[7] R. Chelouah, P. Nwaekwu, "Using QR codes for payment card fraud detection," *Information* 17(1):39, 2026.
[8] L. Tahmid, M. M. B. Choudhury, I. Abedin, M. M. H. Shanto, B. Sultana, "BanglaQR-Quish," Mendeley Data V2, doi:10.17632/pz95pr8pyd.2, 2026.
[9] O. Y. I. Khalifa, M. Z. M. Z. Shah, "MultiPhishNet: A multimodal approach of QR code phishing detection using multi-head attention and multilingual embeddings," *Int. J. Innovative Computing*, 2025.
[10] Y. Alaca, Y. Çelik, "Cyber attack detection with QR code images using lightweight deep learning models," *Computers & Security* 126:103065, 2023.
[11] D. O. D. R. Lourenço et al., "Malicious URLs and QR code classification using machine learning and deep learning techniques," ASIANCON, 2023.
