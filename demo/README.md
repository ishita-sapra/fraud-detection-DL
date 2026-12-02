# QR Fraud Checker (demo)

A local web page that decodes a QR code and scores it with the final joint RNN, **R5_improved**.
It accepts both kinds of QR content:

- **Web links:** scored with the URL threshold.
- **Payment QR strings (EMVCo):** scored with the payment threshold. The page also lists the payment fields (provider, merchant, city, …), checks the CRC and highlights a web link injected where the provider should be.

The model cannot detect payment redirection (a valid code that pays a different real merchant); no QR-only model can.

## Run

```bash
pip install torch pandas scikit-learn flask opencv-python-headless
python demo/app.py
```

Then open http://127.0.0.1:5050. Port 5000 is avoided because macOS uses it for AirPlay Receiver.

Upload or paste a QR image (or type its text) and press **Check**. QR images are decoded in the browser when it can; otherwise the server decodes them with OpenCV.

## Files

| Path | Contents |
|---|---|
| `app.py` | Flask server: `/predict` scores a string, `/decode` decodes a QR image |
| `index.html` | The page |
| `model/` | `jointrnn.py` and `urlrnn.py` plus `seed2.pt` and `model_card.json`, copied unchanged from `joint_models/` on the `joint-url-payment-rnn` branch. Seed 2 is the best seed on validation. |
| `samples/` | Test QRs: three payment codes from the BanglaQR-neutral test set (benign, URL injection, redirection) and three malicious URLs from the Kaggle-clean test set |

`samples/unsafe_*.png` encode real malicious URLs. Upload them to the demo, but do not scan them with a phone.
