"""Payload parsing: EMVCo merchant-presented QR (TLV) and URLs, plus a char tokenizer.

Every decoded QR string is mapped onto the common schema from the proposal (§6.1):
    {scheme, destination, payee_id, merchant_fields, raw}
"""
from __future__ import annotations

import re
from urllib.parse import urlsplit

import numpy as np

# EMVCo templates whose value is itself a TLV string.
_NESTED_TAGS = {f"{i:02d}" for i in range(26, 52)} | {"62", "64", "80"}


def parse_tlv(s: str, nested: bool = True) -> dict[str, object] | None:
    """Parse an EMVCo TLV string ("IDLLvalue..."). Returns None if malformed."""
    out: dict[str, object] = {}
    i = 0
    while i < len(s):
        if i + 4 > len(s) or not s[i:i + 4].isdigit():
            return None
        tag, ln = s[i:i + 2], int(s[i + 2:i + 4])
        val = s[i + 4:i + 4 + ln]
        if len(val) != ln:
            return None
        if nested and tag in _NESTED_TAGS:
            sub = parse_tlv(val, nested=False)
            out[tag] = sub if sub is not None else val
        else:
            out[tag] = val
        i += 4 + ln
    return out


def build_tlv(fields: dict[str, object], with_crc: bool = True) -> str:
    """Inverse of parse_tlv. Recomputes tag 63 (CRC) when with_crc is True."""
    parts = []
    for tag, val in fields.items():
        if tag == "63" and with_crc:
            continue
        v = build_tlv(val, with_crc=False) if isinstance(val, dict) else str(val)
        parts.append(f"{tag}{len(v):02d}{v}")
    s = "".join(parts)
    if with_crc:
        s += "6304"
        s += f"{crc16_ccitt(s):04X}"
    return s


def crc16_ccitt(data: str) -> int:
    """CRC-16/CCITT-FALSE as specified by EMVCo for tag 63."""
    crc = 0xFFFF
    for b in data.encode("utf-8"):
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) if crc & 0x8000 else crc << 1
            crc &= 0xFFFF
    return crc


def flatten_tlv(fields: dict[str, object]) -> dict[str, str]:
    """{'26': {'00': 'com.bkash'}} -> {'26.00': 'com.bkash'}."""
    flat = {}
    for k, v in fields.items():
        if isinstance(v, dict):
            for k2, v2 in v.items():
                flat[f"{k}.{k2}"] = v2
        else:
            flat[k] = v
    return flat


def to_schema(raw: str) -> dict[str, object]:
    """Map any decoded payload onto the proposal's common schema."""
    if raw.startswith("000201"):
        tlv = parse_tlv(raw)
        if tlv is not None:
            acct_tag = next((t for t in tlv if t in _NESTED_TAGS and t < "52"), None)
            acct = tlv.get(acct_tag, {}) if acct_tag else {}
            acct = acct if isinstance(acct, dict) else {}
            return {
                "scheme": "emvco",
                "destination": acct.get("00"),        # provider GUI / identifier
                "payee_id": acct.get("02") or acct.get("01"),
                "merchant_fields": {k: tlv.get(k) for k in ("52", "53", "58", "59", "60")},
                "raw": raw,
            }
    m = re.match(r"^\s*([a-zA-Z][\w+.-]*)://", raw)
    if m:
        parts = urlsplit(raw.strip())
        return {"scheme": parts.scheme.lower(), "destination": parts.netloc,
                "payee_id": None, "merchant_fields": None, "raw": raw}
    return {"scheme": "text", "destination": None, "payee_id": None,
            "merchant_fields": None, "raw": raw}


_URL_PREFIX = re.compile(r"^(?:[a-zA-Z][\w+.-]*://)?(?:www\.)?", re.I)


def normalize_url(url: str) -> str:
    """Strip scheme and leading 'www.' uniformly (removes the Kaggle source artifact)."""
    return _URL_PREFIX.sub("", url.strip())


class CharTokenizer:
    """Printable-ASCII character tokenizer. 0=PAD, 1=UNK, 2=CLS."""

    PAD, UNK, CLS = 0, 1, 2

    def __init__(self, max_len: int = 384):
        self.max_len = max_len
        self.vocab_size = 3 + 95

    def encode(self, s: str) -> np.ndarray:
        ids = np.zeros(self.max_len, dtype=np.int64)
        ids[0] = self.CLS
        codes = [(ord(c) - 32 + 3) if 32 <= ord(c) < 127 else self.UNK
                 for c in s[: self.max_len - 1]]
        ids[1:1 + len(codes)] = codes
        return ids

    def encode_batch(self, strings) -> np.ndarray:
        return np.stack([self.encode(s) for s in strings])
