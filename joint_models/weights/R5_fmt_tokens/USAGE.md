# R5_fmt_tokens

Scores web URLs and/or decoded payment-QR (EMVCo) strings; returns P(malicious) and a 0/1 flag.

```python
import sys; sys.path.insert(0, "joint_models/code")
import jointrnn as J
p, flag, fmt = J.predict_strings("joint_models/weights/R5_fmt_tokens/seed42.pt",
                                 ["secure-verify-account.cc/login", "000201010211..."])
```
* The best seed on validation is seed 42 (highest validation selection score S) (`seed42.pt`); `seed1.pt` and `seed2.pt` are the other runs.
* Each file holds the weights, the model config, the vocabulary and both thresholds (URL / payment string).
* `model_card.json`: configuration, thresholds, validation S per seed, test metrics (mean/std over seeds), SHA-256 checksums.
