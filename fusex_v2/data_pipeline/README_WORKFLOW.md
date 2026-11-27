# FuseX v2 data workflow: GitHub pipeline → final dataset → FuseX v2

Workflow, strictly in this order:

1. **Inspect and reuse the GitHub pipeline.** The source of truth is `src/qrfraud/data.py` and `payload.py` from `ishita-sapra/fraud-detection-DL` at commit `f31d538`. In this repository the extended code is the repo's own `src/qrfraud/` (diffs against `f31d538` in `data_py_changes.diff` and `config_py_changes.diff`), so there is a single pipeline.
2. **Clean and preprocess the data.** `run_pipeline.py` calls the repo's `build_banglaqr`.
3. **Neutralise.** `run_pipeline.py` calls the repo's `build_banglaqr_neutral`.
4. **Validate and finalise.** `validate_and_finalise.py` runs 59 checks and writes `data/final/banglaqr_fusex_v2/` only if all of them pass.
5. **Run FuseX v2.** `QR_FuseX_v2_RepoData_Fraud_Detection.ipynb` loads only `data/final/banglaqr_fusex_v2/`. It contains no data preparation and no neutralisation code, so the project has a single neutralisation pipeline.

## 1. What the GitHub pipeline does

### `build_banglaqr` (cleaning and preprocessing)
1. Reads `metadata.csv` (UTF-8 BOM).
2. Sets `label = (label == "malicious")`.
3. Sets `group` = the image name for benign codes, and the source benign image for malicious codes (the twin pair).
4. Decodes every PNG with zxing-cpp and drops codes that cannot be decoded (none could not: 0.0000%).
5. Splits pairs 70/15/15 with a stratified group split. Strata are attack type × provider; seed 0. The code asserts that no group spans two splits.
6. Caches each image as grey uint8 at `IMG_SIZE` with INTER_AREA.
7. Writes `manifest.parquet` and `images.npy`.

### `build_banglaqr_neutral` (neutralisation; test split only in the repo)
- **URL injection:** field `26.00` (the placeholder `*.example.test`) is replaced by a real malicious URL, 12–25 printable characters, from the Kaggle *benign-and-malicious-urls* list.
- **Payment redirection:** every field the attack changed (compared with the benign twin) is replaced by the same field of a random train-split benign merchant of the same provider.
- For both attack types:
  - the CRC (tag 63) is recomputed;
  - the QR is re-rendered with v11 / ECC M / box 10 / border 4;
  - the render is decoded back and kept only if the decode matches exactly.
- Benign twins are kept unchanged.

## 2. Comparison with the inline neutralisation in the earlier FuseX v1/v2 notebooks
The earlier notebooks re-implemented the procedure inside the notebook. That second implementation has been **removed**. The differences:

| Aspect | Earlier notebook | GitHub pipeline (now used) | Effect |
|---|---|---|---|
| Train/val/test split | GroupShuffleSplit, seed 42 (EDA split) | stratified group split by attack × provider, seed 0 | different split membership, so numbers are not directly comparable with earlier runs |
| URL injection | replaced every field that differed from the twin | replaces `26.00` only | identical in practice: we verified that URL injection changes only `26.00` in all 12,500 rows |
| URL pool filter | also dropped URLs containing "example" | no such filter | repo behaviour kept; validation confirms no neutralised row contains `example.test` |
| Image size | 138 px | 224 px by default | 138 px is set through an environment variable (see Modification A) |

## 3. Modifications to the GitHub code (all documented; diffs in `data_py_changes.diff` and `config_py_changes.diff`)
With default arguments, the repo code still behaves as originally written, apart from the bug fix in Modification C.

### A. `config.IMG_SIZE` is read from `QRF_IMG_SIZE` (default 224, unchanged)
- **Why:** FuseX needs 138 px, which is exactly 2 pixels per QR module.
- **Why not patch it at runtime:** the repo caches images in worker processes, and on macOS these are spawned fresh, so a value patched at runtime would not reach them.
- **What does not change:** the resize method.

### B. `build_banglaqr_neutral(seed, split="test", attack_types=None, exclude_hosts=None, name=None)`
- **What is added:** the split, the attack types and an excluded URL-host list can now be passed in. `_phishing_url_pool` gains `exclude_hosts`, and a helper `url_host()` is added.
- **Why:** FuseX v2 needs the same neutralisation applied to validation (for model and threshold selection) and to train URL-injection rows (for augmentation). Extending the repo function keeps one pipeline instead of a second implementation.
- **Leakage control:**
  - validation URLs exclude every host used in test;
  - train URLs exclude every host used in test or validation.
- **Default behaviour:** `build_banglaqr_neutral()` with no arguments behaves exactly as before.

### C. Bug fix: a redirection result that equals a real payload is redrawn
- **What was wrong:** for bKash, redirection changes only `26.03` and `62.02`. Copying those two fields from the random donor made one validation code (`BQR_MAL_003941`) byte-identical to a genuine train benign code (`BQR_BEN_024173`). The same QR string would then be labelled benign in train and malicious in validation: label noise and cross-split duplication.
- **Fix:** if the result equals any real BanglaQR payload, a new donor is drawn (up to 50 tries).
- **Why the methodology is preserved:** the random draws only change when a collision happens. The test and train outputs are byte-identical before and after the fix (SHA-1 checked); only that one validation row changed.

## 4. Outputs at each stage

| Stage | Path | Rows |
|---|---|---|
| Cleaned and preprocessed (intermediate) | `data/processed/banglaqr/` | 50,000 (35,000 / 7,500 / 7,500), 0 decode failures |
| Neutralised test (intermediate) | `data/processed/banglaqr_neutral/` | 7,500: 3,750 benign + 3,750 neutralised (1,875 URL injection + 1,875 redirection), 0 skipped |
| Neutralised validation (intermediate) | `data/processed/banglaqr_neutral_val/` | 7,500 (3,750 neutralised), 0 skipped |
| Neutralised train URL injection (intermediate) | `data/processed/banglaqr_neutral_train/` | 17,500 (8,750 neutralised), 0 skipped |
| **Final, validated** | `data/final/banglaqr_fusex_v2/` | `clean`, `neutral_test`, `neutral_val`, `neutral_train` (`.parquet` + `_images.npy`), plus `validation_report.json` |

Logs: `run_pipeline.log`, `validation.log`.

## 5. Validation (59 checks, all pass; `validation.log`)

### Cleaned set
- 50,000 rows, so no row was lost in cleaning.
- No missing values; dtypes as expected.
- Labels balanced 25,000 / 25,000.
- Every group is exactly 1 benign + 1 malicious code, and no group spans two splits.
- No payload string is shared across splits.
- Attack types are stratified evenly across splits.
- Every payload is valid EMVCo TLV with a correct CRC.
- Longest payload is 349 bytes, within FuseX's 384.
- Images are uint8 `[50000, 138, 138]`; a sample of 200 is byte-identical to a re-render of their decoded payloads.
- Every original malicious payload carries a generator marker, which confirms the shortcut exists.

### Each neutralised set (test, val, train)
- Every target malicious row is neutralised, none skipped.
- Benign twins and labels are unchanged.
- Valid TLV and CRC throughout.
- Every neutralised payload differs from its original, and none equals any real payload.
- No `example.test` remains, and URL injection changes only `26.00`.
- No redirection row keeps any attack-changed value.
- The sentinel rule no longer separates the classes. Malicious vs benign hit rate:

  | Split | Malicious | Benign |
  |---|---|---|
  | test | 1.17% | 1.28% |
  | val | 0.96% | 0.96% |
  | train | 1.29% | 1.29% |

- Images are byte-identical to re-renders (samples of 200).

### URL hosts
Test, validation and train URL hosts are pairwise disjoint.

## 6. FuseX v2 inputs (checked in the notebook's loader cell)
- **Image:** 138×138 uint8 → float in [0,1].
- **Payload:** UTF-8 bytes shifted by 2 (PAD 0, MISSING 1), maximum length 384, never truncated.
- **Label:** `y`. The split comes from the final dataset.
- **Neutralised data:**
  - test: evaluation only;
  - val: checkpoint and threshold selection;
  - train URL-injection variants: swapped in with probability `AUG_P = 0.5`.
- **Not model inputs:** `attack_type`, `provider_family` and IDs are used only for slicing results.
- **Refusal:** the loader stops if any validation check failed or if the cached image size differs from `IMG_SIZE`.
