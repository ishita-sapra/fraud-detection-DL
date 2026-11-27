# QR-FuseX v2 (cross-attention fusion) — Week 5

Cross-attention fusion of the QR **image** and the decoded **payload bytes** for payment-QR fraud detection on BanglaQR-Quish v2.

| Folder | Contents |
|---|---|
| `notebooks/` | `QR_FuseX_v1_executed_seed42.ipynb` (corrected v1, executed), `QR_FuseX_v2_executed_seed42.ipynb` (v2, executed, section 17 = v1 vs v2 write-up), `QR_FuseX_v2_ablation_v1loss.ipynb` (v2 with v1 loss weights) |
| `code/` | notebook builders (`build_nb_v1.py`, `build_nb_v2.py` via `make_v2.py`), checkpoint diagnostics (`diagnose.py`), seed aggregation/comparison scripts, `make_assets.py` (all report tables/figures) |
| `results/` | per-seed metrics, bootstrap CIs, training histories, configs and figures for `v1/`, `v2/`, `ablation/` (seeds 42, 1, 2); `v1_vs_v2_*.csv`, `ablation_*.csv`, `v1_vs_v2_report.md` |
| `report/` | `week5/Group41_Week5_Progress.pdf` (8-page progress report with screenshots), `full/FuseX_Progress_Report.pdf` (detailed version), figures/tables/screenshots |

## Headline (neutralised test, mean over 3 seeds)
| Model | v1 F1 | v2 F1 |
|---|---|---|
| FuseX | 0.507 ± 0.143 | 0.661 ± 0.000 |
| Image-only | 0.629 ± 0.009 | 0.658 ± 0.002 |
| Payload-only | 0.560 ± 0.098 | 0.661 ± 0.000 |

v2 changes: neutralised training augmentation (URL-injection rows), neutralised validation set for checkpoint/threshold selection, equal-weight auxiliary losses. The ablation shows the first two drive the improvement. FuseX now reaches the 0.661 ceiling set by undetectable redirection attacks, but is not meaningfully better than the single-modality models.

## Running
Dataset in `QR_Fraud_Project/raw/` (metadata.csv, benign.zip, malicious.zip). Seed and options via environment variables: `QRF_SEED`, `QRF_EPOCHS`, `QRF_AUG_P`, `QRF_AUX` (e.g. `0.2,0.2,0.1` for the ablation). Model checkpoints are not committed (kept locally).
