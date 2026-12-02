# URL-only models (Week 6): baseline RNN, pretrained-transformer embeddings, RNN improvements

Every model here reads **only the URL text**. There are no QR images and no fusion.

## Data
- **Source:** the Kaggle *benign-and-malicious-urls* list (632,508 URLs).
- **Cleaning:** done by the repository's own `src/qrfraud/data.py::build_kaggle_clean`, run with `python url_models/data_pipeline/run_url_pipeline.py`.
  - Scheme and `www.` are stripped.
  - Only printable URLs of 4–200 characters are kept.
  - URLs that appear under both labels are dropped, and duplicates are removed.
- **Sample:** 20,000 URLs per class, split 70/15/15 with seed 0 (28,000 / 6,000 / 6,000). This is the same sample and split as iteration 1.

## Protocol
- The checkpoint and the decision threshold (max F1) are chosen on validation; the test split is scored once.
- Every model runs on 3 seeds (0, 1, 2).

## Layout
- `code/urlrnn.py`: tokenisers, the `URLRNN` model, training, metrics, transformer embeddings.
- `code/build_url_notebook.py`: builds `notebooks/URL_RNN_Transformer_Experiments.ipynb` (executed).
- `code/tune_r3.py`: the R3 improvement pipeline: technique ablation, greedy combination, random vs Optuna search, final test runs.
- `results/baseline_run/`: metrics for every model and seed, the summary table, and plots.
- `results/r3_tuning/`: the R3 improvement pipeline: ablation, combination, random vs Optuna search, final 3-seed test runs (`final_test.csv`, `final_config.json`, `final_runs/`), log and `r3_improvement.png`.

## Results (test set, 6,000 URLs, mean over 3 seeds)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| R0 baseline LSTM, tokens split on `/` `?` | 0.872 | 0.860 | 0.890 | 0.875 | 0.956 |
| R1 + BiLSTM, mean/max pooling | 0.875 | 0.862 | 0.893 | 0.877 | 0.957 |
| R2 + finer tokens (`. - _ = &` …) | 0.929 | 0.930 | 0.927 | 0.929 | 0.978 |
| **R3 + char-CNN per token** | **0.937** | **0.937** | **0.937** | **0.937** | **0.982** |
| **R3_improved** (locked dropout + 2-layer residual BiLSTM + Optuna tuning) | **0.942** | **0.940** | **0.944** | **0.942** | **0.985** |
| R4 + attention, dropout, weight decay | 0.932 | 0.931 | 0.935 | 0.933 | 0.981 |
| C1 character-level BiLSTM | 0.910 | 0.897 | 0.926 | 0.911 | 0.969 |
| DistilBERT frozen embeddings + MLP | 0.923 | 0.905 | 0.946 | 0.925 | 0.976 |
| CodeBERT frozen embeddings + MLP | 0.916 | 0.908 | 0.926 | 0.917 | 0.973 |
| Char n-gram LR (reference) | 0.926 | 0.915 | 0.938 | 0.927 | 0.978 |

## R3 improvement (finished)

All decisions use validation only, scored as **ROC-AUC on validation URLs whose host never occurs in training** (unseen-host val AUC; 2,988 of 6,000 val URLs). A change is kept only if it helps on sites the model could not have memorised. During tuning the test split is never loaded. No hand-crafted or dataset-derived features are used; all changes are to the RNN architecture, regularisation and training.

### 1. Technique ablation (each added to R3 alone, mean of seeds 0 and 1)

| Technique | Unseen-host val AUC | Gain | Seen − unseen gap |
|---|---|---|---|
| R3 | 0.9633 | — | 0.0316 |
| **locked (variational) dropout 0.3** | **0.9660** | **+0.0027** | **0.0303** |
| **2-layer residual BiLSTM + LayerNorm** | **0.9654** | **+0.0021** | **0.0303** |
| cosine LR + warm-up, 30 epochs | 0.9632 | −0.0001 | 0.0327 |
| label smoothing 0.1 | 0.9631 | −0.0002 | 0.0315 |
| weight drop 0.3 (AWD-LSTM) | 0.9631 | −0.0002 | 0.0316 |
| digit normalisation | 0.9630 | −0.0003 | 0.0325 |
| word dropout 0.2 | 0.9629 | −0.0004 | 0.0336 |
| URL-component tags | 0.9629 | −0.0005 | 0.0323 |
| highway layer | 0.9628 | −0.0006 | 0.0333 |

Greedy combination: locked dropout (0.9658) + residual 2-layer LN → **0.9671**; both kept.

### 2. Hyperparameter search: random vs Optuna (same 10-dim space, 10 trials each, seed 0, then winner re-checked on seeds 1, 2)

| | Random search | Optuna (TPE + median pruner) |
|---|---|---|
| Best trial, unseen-host val AUC | 0.9696 | **0.9721** |
| Top-3 mean | 0.9689 | **0.9703** |
| Winner confirmed on seeds 1, 2 | 0.9676 | **0.9692** |
| Full trainings / pruned | 10 / 0 | 5 / 5 |
| Wall time | 50.6 min | **37.4 min** |

**Optuna wins**: better configuration found in 26% less time, because the median pruner stopped 5 unpromising trials after a few epochs. Chosen settings: emb 64, hidden 192, char filters 128, char emb 32, emb dropout 0.2, dropout 0, lr 2e-3, weight decay 1e-3, batch 256, min_freq 2, up to 30 epochs with patience 5.

### 3. Final test (6,000 URLs, seeds 0, 1, 2, mean ± std)

| Metric | R3 (reference) | R3_improved |
|---|---|---|
| Accuracy | 0.9349 ± 0.0029 | **0.9418 ± 0.0026** |
| Precision | 0.9354 ± 0.0066 | **0.9402 ± 0.0050** |
| Recall | 0.9343 ± 0.0043 | **0.9436 ± 0.0022** |
| F1 | 0.9349 ± 0.0028 | **0.9419 ± 0.0024** |
| ROC-AUC | 0.9819 ± 0.0014 | **0.9854 ± 0.0009** |
| PR-AUC | 0.9822 ± 0.0017 | **0.9857 ± 0.0006** |
| ROC-AUC, unseen hosts (3,030 URLs) | 0.9577 ± 0.0021 | **0.9650 ± 0.0018** |
| F1, unseen hosts | 0.9083 ± 0.0035 | **0.9178 ± 0.0021** |
| ROC-AUC, seen hosts (2,970 URLs) | 0.9959 | 0.9968 |
| Parameters | 2.23 M | 2.79 M |
| Best epoch | 7.7 | 14.3 |

The largest gain is on URLs from hosts never seen in training (AUC +0.0073, F1 +0.0095), so the improvement is not memorisation. Every R3_improved seed beats every R3 seed on test F1 and AUC. The regularised model also trains for longer before overfitting (best epoch ~14 vs ~8).

![R3 improvement](results/r3_tuning/r3_improvement.png)

Reproduce: `python url_models/code/tune_r3.py all` (~2.5 h on an Apple M-series GPU).
