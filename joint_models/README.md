# Joint URL + payment-string RNNs (R0–R6, C1)

One model that reads **either** a web URL (Kaggle-clean) **or** the decoded string of a payment QR code (BanglaQR, EMVCo format) and outputs P(malicious).

## Approach
- **Joint training, fixed splits.** Training uses the union of the two training splits. Each dataset keeps its own split:
  - Kaggle-clean: the iteration-1 split;
  - BanglaQR: exactly the FuseX v2 data and split.
- **Cross-dataset leakage removed from training only.** Validation and test sets are never changed, so results stay comparable with FuseX, payload-only and image-only.
- **Format-aware tokeniser** (`tok_fmt` in `jointrnn.py`):
  - an EMVCo payment string is parsed into its fields: a tag token such as `<26.00>`, followed by the value split like a URL;
  - a URL is split on its delimiters.
- **Protocol = FuseX v2, the same for every model:**
  - BanglaQR URL-injection rows are swapped for their neutralised variant with probability 0.5 each epoch;
  - AdamW (weight decay 1e-3) with a cosine schedule, batch 128, gradient clipping 1.0, up to 20 epochs, patience 5;
  - checkpoint = best mean AP over three validation sets: Kaggle val (unseen-website URLs only), BanglaQR val and BanglaQR neutralised val;
  - one threshold per input format;
  - seeds 42, 1, 2.

## The 8 models (`run_joint.py`, `MODELS`)
| Model | Definition |
|---|---|
| R0 | Baseline: tokens split on `/` and `?`, LSTM, last state |
| R1 | + BiLSTM, mean/max pooling |
| R2 | + finer URL tokens |
| R3 | + char-CNN per token |
| R4 | + attention pooling, dropout, weight decay |
| C1 | Character-level BiLSTM |
| R5 | R3 + format-aware tokeniser |
| R6 | R5 + locked dropout + 2-layer residual BiLSTM with LayerNorm |

After the baselines, Optuna (12 trials) tunes whichever of R0–R6 scores best on validation. The result is saved as `<model>_improved_joint`.

## Files
- `code/urlrnn.py`: tokenisers, the `URLRNN` model, batching, transformer embeddings.
- `code/build_joint_data.py`: builds the joint, de-duplicated dataset. It runs the FuseX v2 notebook's data cells (`fusex_v2/notebooks/QR_FuseX_v2_executed_seed42.ipynb`) verbatim.
- `code/jointrnn.py`: format-aware tokeniser, joint training loop, selection, thresholds, metrics, and `predict_strings()` for scoring new URLs or payment strings with saved weights.
- `code/run_joint.py`: stages `baselines`, `optuna`, `final`, `transformers`.

## Run (from the repository root)
1. **Inputs:**
   - the Kaggle-clean manifest: `python url_models/data_pipeline/run_url_pipeline.py`;
   - the BanglaQR raw files (`metadata.csv`, `benign.zip`, `malicious.zip`) in `QR_Fraud_Project/raw/`, or set `QRF_BASE`.
2. Build the joint data: `python joint_models/code/build_joint_data.py`
3. Train and evaluate, in order: `python joint_models/code/run_joint.py baselines`, then `optuna`, `final`, `transformers`.

Outputs, including weights per model and seed, go to `QR_Fraud_Project/outputs/joint/`.

## Final model: R5_improved (weights in `weights/R5_improved/`)
R5 trained with word dropout 0.1 (and a 30-epoch budget), chosen as the highest mean validation score over seeds 42, 1, 2 (0.9327 vs 0.9278 for R5). Leak-free test results (mean of 3 seeds): Kaggle-clean F1 0.928, ROC-AUC 0.979; neutralised BanglaQR F1 0.661 (the ceiling), ROC-AUC 0.761, PR-AUC 0.826, URL-injection recall 1.000. Reproduce with `python joint_models/code/improve_r5.py`; load with `jointrnn.predict_strings` (see `weights/R5_improved/USAGE.md`).
