# Multimodal Deep Learning for Payment QR Code Fraud Detection

Deep Learning course project, Plaksha University.
Team: Twisha Agrawal, Anvita Ghosh, Sana Arora, Roshni Rai, Ishita Sapra.

**Question.** Does a model that sees both the QR image and the decoded payment payload detect fraudulent QR codes better than a model that sees only one of them?

## What's in the repo

| Path | Contents |
|---|---|
| `dl_project_proposal.pdf` | Original proposal |
| `report/literature_review.tex` / `.pdf` | Literature review |
| `report/report.tex` / `.pdf` | Iteration-1 report |
| `report/refs.bib` | Shared bibliography |
| `docs/worklog.md` | Dated log of every decision and finding |
| `docs/papers/` | PDFs of the core papers |
| `src/qrfraud/` | All code (see below) |
| `notebooks/colab_run.ipynb` | One-click Colab runner |
| `results/` | Metrics, predictions, training histories, figures, LaTeX tables |

### Code (`src/qrfraud/`)

| Module | Role |
|---|---|
| `payload.py` | Two parsers that map decoded strings onto one common schema: an EMVCo TLV parser/builder (with CRC16) and a URL parser. Also the character tokenizer. |
| `data.py` | Download, decode, rebuild the leak-free Kaggle set, build the neutralised BanglaQR test set, and cache images at 224 px. |
| `splits.py` | Group-aware stratified splits, leave-one-attack-out and leave-one-provider-out splits, all with leak assertions. |
| `models.py` | M1 ResNet-18, M2 ViT-S/16, M3 char-Transformer, M4 late-fusion model. |
| `train.py` | AdamW with cosine schedule, AMP on CUDA, best-validation-AUC checkpointing. |
| `evaluate.py` | Metrics with bootstrap 95% confidence intervals; recall per attack type. |
| `experiments.py` | Experiments E1–E6. Writes everything to `results/`. |
| `plots.py` | Every figure and table, generated from `results/` only. |

## Datasets

| Name | Source | Role |
|---|---|---|
| `kaggle_raw` | Kaggle `samahsadiq/benign-and-malicious-qr-codes` (40k subsample) | Reproduces prior-work numbers. **Leaks labels**: each payload contains a pandas row index and a URL prefix. |
| `kaggle_clean` | Rebuilt from `samahsadiq/benign-and-malicious-urls` (40k) | Primary test of the fusion hypothesis |
| `banglaqr` | BanglaQR-Quish, Mendeley `10.17632/pz95pr8pyd.2` (50k) | Payment-specific evaluation |
| `banglaqr_neutral` | BanglaQR test pairs with generator artifacts replaced and images re-rendered | Tests whether models learn the fraud or the artifacts |

All downloads are public, so no API keys are needed. Data is stored outside the repo, in `$QRF_DATA` (default `~/qrfraud_data` for local runs), so that OneDrive does not sync the roughly 7 GB of caches.

## How to run

**Locally (macOS/Linux):**
```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
./run_local.sh                       # data prep + all experiments (QRF_PROFILE=fast by default)
PYTHONPATH=src .venv/bin/python -m qrfraud.plots results
```
For a quick end-to-end check (about 5 minutes), use `QRF_PROFILE=smoke`.

**On Colab:** upload this folder to Google Drive, open `notebooks/colab_run.ipynb`, set `PROJECT`, and run all cells.

## Experiments

| ID | Train → test | Purpose |
|---|---|---|
| E1 | Kaggle-raw → Kaggle-raw | Shows how much the leak inflates results |
| E2 | Kaggle-clean → Kaggle-clean | **Hypothesis H:** does fusion (M4) beat the best single modality? |
| E3 | BanglaQR → BanglaQR (original and neutralised test) | Payment-QR fraud; scratch vs. staged pretraining |
| E4 | Kaggle-clean → BanglaQR, zero-shot | Cross-dataset transfer |
| E5 | BanglaQR, one attack type held out | Generalisation to unseen attacks |
| E6 | BanglaQR, one provider held out | Generalisation to unseen providers |
