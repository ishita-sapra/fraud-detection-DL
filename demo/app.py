"""Demo server for the final joint RNN (R5_improved, Group 41).

Scores either a web URL or a decoded payment-QR (EMVCo) string with one model, using the
per-format threshold chosen on validation. Model files in demo/model/ come from the
`joint-url-payment-rnn` branch (joint_models/code + weights/R5_improved/seed2.pt).

Run:  python demo/app.py   ->  http://127.0.0.1:5050   (5000 is taken by macOS AirPlay Receiver)
"""
import json, re, sys
from pathlib import Path
import numpy as np, pandas as pd
from flask import Flask, jsonify, request, send_from_directory

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE / "model"
sys.path.insert(0, str(MODEL_DIR))
import jointrnn as J
U = J.U

CARD = json.loads((MODEL_DIR / "model_card.json").read_text())
SEED_FILE = CARD.get("best_file", "seed2.pt").split()[0]          # "seed2.pt (highest validation S)"
model, cfg, vocab, THR = J.load_model(MODEL_DIR / SEED_FILE)
TEST = CARD["test_metrics_mean_std_over_seeds"]
MODEL_INFO = {
    "name": "R5_improved",
    "seed": SEED_FILE[len("seed"):-len(".pt")],
    "url": {"f1": TEST["Kaggle-clean test"]["f1"]["mean"], "roc_auc": TEST["Kaggle-clean test"]["roc_auc"]["mean"]},
    "payment": {"pr_auc": TEST["BanglaQR neutralised test"]["average_precision"]["mean"],
                "roc_auc": TEST["BanglaQR neutralised test"]["roc_auc"]["mean"]},
}

# EMVCo merchant-presented QR fields shown to the user
FIELD_NAMES = {"00": "Format version", "01": "Initiation method", "26.00": "Provider", "52": "Merchant category",
               "53": "Currency", "54": "Amount", "58": "Country", "59": "Merchant name", "60": "City",
               "62.01": "Bill number", "62.03": "Store label", "62.07": "Terminal", "62.08": "Purpose", "63": "CRC"}
CURRENCY = {"050": "BDT (Bangladeshi taka)", "356": "INR", "840": "USD"}
_URLISH = re.compile(r"^(?:[a-z][\w+.-]*://|www\.)|^[\w-]+(\.[\w-]+)+(/|$)", re.I)
# Genuine provider IDs are reverse-domain names (com.dutchbanglabank.nexuspay), which _URLISH alone also matches
_REVERSE_DNS = re.compile(r"^(?:com|org|net|gov|edu|bd|co|io)\.[a-z]", re.I)


def crc16(data: str) -> str:
    crc = 0xFFFF
    for b in data.encode("utf-8"):
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) if crc & 0x8000 else crc << 1
            crc &= 0xFFFF
    return f"{crc:04X}"


def payment_details(s: str):
    fields = J.parse_tlv(s) or []
    rows, injected = [], None
    for tag, val in fields:
        if tag == "26.00" and _URLISH.search(val) and not _REVERSE_DNS.match(val):
            injected = val
        if tag in FIELD_NAMES and tag not in ("00", "01", "63"):     # 63 (CRC) is shown as the checksum check instead
            shown = CURRENCY.get(val, val) if tag == "53" else val
            rows.append({"tag": tag, "name": FIELD_NAMES[tag], "value": shown, "flag": tag == "26.00" and injected is not None})
    crc_ok = None
    if len(s) >= 8 and s[-8:-4] == "6304":
        crc_ok = crc16(s[:-4]) == s[-4:].upper()
    return rows, injected, crc_ok


def score(text: str):
    fmt = "emv" if J.is_emv(text) else "url"
    norm = text if fmt == "emv" else J._PREFIX.sub("", text.strip())
    X, _, _ = U.build_tensors(cfg, {"new": pd.DataFrame({"url": [norm], "label": 0})}, vocab=vocab)
    p = float(U.predict(model, X["new"])[0])
    thr = float(THR["banglaqr" if fmt == "emv" else "kaggle"])
    return fmt, norm, p, thr, U.TOKENISERS[cfg.tokeniser](norm)


app = Flask(__name__)


@app.after_request
def cors(r):  # lets index.html work even when opened straight from Finder (file://)
    r.headers["Access-Control-Allow-Origin"] = "*"; r.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return r


@app.get("/")
def index():
    return send_from_directory(HERE, "index.html")


@app.route("/predict", methods=["OPTIONS"])
@app.route("/decode", methods=["OPTIONS"])
def preflight():
    return "", 204


@app.post("/decode")
def decode_qr():
    """Server-side QR decoding (OpenCV), used when the browser has no native detector and jsQR fails or can't load."""
    import cv2
    f = request.files.get("image")
    if f is None: return jsonify(error="no image"), 400
    img = cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_COLOR)
    if img is None: return jsonify(error="could not read that image"), 400
    det = cv2.QRCodeDetector()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    for g in (gray, 255 - gray):                              # normal and inverted (light-on-dark) codes
        for scale in (1.0, 0.5, 2.0, 0.25):
            s = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_NEAREST)
            pad = max(16, int(0.1 * max(s.shape)))            # add a quiet zone for tight crops
            s = cv2.copyMakeBorder(s, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
            text = det.detectAndDecode(s)[0]
            if text: return jsonify(payload=text)
    return jsonify(error="no QR code found"), 404


@app.post("/predict")
def predict():
    raw = (request.get_json(silent=True) or {}).get("payload", "")
    if not raw.strip(): return jsonify(error="empty payload"), 400
    fmt, norm, p, thr, toks = score(raw.strip())
    out = dict(payload=raw, format=fmt, probability=p, threshold=thr, label="malicious" if p >= thr else "benign",
               tokens=toks, model=MODEL_INFO)
    if fmt == "emv":
        out["fields"], out["injected_url"], out["crc_ok"] = payment_details(raw.strip())
    else:
        out["cleaned"] = norm
    return jsonify(out)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5050)
