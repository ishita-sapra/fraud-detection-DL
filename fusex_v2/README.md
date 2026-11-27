# FuseX v2 on the finalised team dataset (Week 5)

Cross-attention fusion of the QR **image** and the decoded **payload bytes** (QR-FuseX v2), trained and evaluated on BanglaQR-Quish v2. The data is prepared by the repository's own pipeline in `src/qrfraud/data.py`: there is a single neutralisation pipeline, and FuseX contains no data-preparation code.

## Workflow
1. Clean, preprocess and neutralise: `python fusex_v2/data_pipeline/run_pipeline.py`. This calls `build_banglaqr` and `build_banglaqr_neutral` from `src/qrfraud/data.py`, and writes the intermediate outputs to `data/processed/`.
2. Validate and finalise: `python fusex_v2/data_pipeline/validate_and_finalise.py`. It runs 59 checks and writes `data/final/banglaqr_fusex_v2/` only if all of them pass.
3. Run FuseX v2: execute `notebooks/QR_FuseX_v2_RepoData_unexecuted.ipynb` from the repository root. It loads only `data/final/banglaqr_fusex_v2/` and refuses to run if validation failed.

   Options: `QRF_SEED`, `QRF_EPOCHS`, `QRF_AUG_P`, `QRF_AUX`.

`data_pipeline/README_WORKFLOW.md` documents every stage, the comparison with the earlier inline implementation, and the three changes to `src/qrfraud/`:
- `QRF_IMG_SIZE` image size, default 224, unchanged;
- split, attack-type and URL-host options for `build_banglaqr_neutral`; the defaults behave as before;
- a bug fix: a redirection result that equals a real payload now draws a new donor.

## Results (neutralised test, mean ± s.d. over seeds 42, 1, 2)

| Model | F1 | AUC | AP |
|---|---|---|---|
| FuseX v2 | 0.6667 ± 0.0002 | 0.757 ± 0.001 | 0.825 |
| Payload-only | 0.6669 ± 0.0002 | 0.753 ± 0.000 | 0.823 |
| Image-only | 0.6614 ± 0.0013 | 0.753 ± 0.001 | 0.822 |
| Char n-gram LR | 0.6663 | 0.756 | 0.825 |

- **F1 ceiling:** on this split it is 0.667, reached by catching all 1,875 URL-injection frauds with no false alarms. FuseX catches all of them in every seed.
- **Redirection frauds:** these cannot be detected from the QR alone.
- **FuseX vs single modalities:** FuseX's AUC is about 0.004–0.005 above both single-modality models in every seed. That is small, and the bootstrap confidence interval for ΔAP includes 0.

The full Week 5 progress report is in `report/Group41_Week5_Progress.pdf`. Model checkpoints and data files are not committed.
