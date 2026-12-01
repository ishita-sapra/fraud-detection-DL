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
- `results/r3_tuning_in_progress/`: the R3 improvement runs finished so far.

## Results (test set, 6,000 URLs, mean over 3 seeds)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| R0 baseline LSTM, tokens split on `/` `?` | 0.872 | 0.860 | 0.890 | 0.875 | 0.956 |
| R1 + BiLSTM, mean/max pooling | 0.875 | 0.862 | 0.893 | 0.877 | 0.957 |
| R2 + finer tokens (`. - _ = &` …) | 0.929 | 0.930 | 0.927 | 0.929 | 0.978 |
| **R3 + char-CNN per token** | **0.937** | **0.937** | **0.937** | **0.937** | **0.982** |
| R4 + attention, dropout, weight decay | 0.932 | 0.931 | 0.935 | 0.933 | 0.981 |
| C1 character-level BiLSTM | 0.910 | 0.897 | 0.926 | 0.911 | 0.969 |
| DistilBERT frozen embeddings + MLP | 0.923 | 0.905 | 0.946 | 0.925 | 0.976 |
| CodeBERT frozen embeddings + MLP | 0.916 | 0.908 | 0.926 | 0.917 | 0.973 |
| Char n-gram LR (reference) | 0.926 | 0.915 | 0.938 | 0.927 | 0.978 |

## R3 improvement (in progress)
- **Selection metric:** ROC-AUC on validation URLs whose host never occurs in training (unseen-host val AUC). Changes that only help memorised sites are not kept.
- **Techniques tested:**
  - word dropout;
  - a highway layer;
  - locked (variational) dropout;
  - weight drop (AWD-LSTM);
  - a 2-layer residual BiLSTM with LayerNorm;
  - label smoothing;
  - a warm-up + cosine learning-rate schedule with 30 epochs;
  - URL-component tags;
  - digit normalisation.
- **Hyperparameter search:** random search vs Optuna (TPE sampler with a median pruner), each with the same space and budget.

**Status at upload:** the ablation is under way. Unseen-host val AUC, mean of 2 seeds:

| Variant | Unseen-host val AUC |
|---|---|
| R3 | 0.9633 |
| + word dropout | 0.9629 |
| + highway layer | 0.9628 |
| + locked dropout | 0.9660 |

The remaining techniques, the combination step, the search comparison and the final test numbers will be added when the run finishes.
