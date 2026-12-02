# R5_improved

R5 (format-aware tokens -> word embedding + char-CNN -> BiLSTM -> mean||max -> sigmoid) trained with word dropout 0.1.
Scores web URLs and/or decoded payment-QR (EMVCo) strings; returns P(malicious) and a 0/1 flag (one threshold per format).

```python
import sys; sys.path.insert(0, "joint_models/code")
import jointrnn as J
p, flag, fmt = J.predict_strings("joint_models/weights/R5_improved/seed2.pt",
                                 ["secure-verify-account.cc/login", "000201010211..."])
```
* `seed2.pt` is the best seed on validation; the other two files are the other seeds (42, 1, 2).
* Each file holds the weights, model config, vocabulary and both thresholds.
* `model_card.json`: configuration, thresholds, validation score per seed, leak-free test metrics (mean/std over seeds), SHA-256 checksums.
