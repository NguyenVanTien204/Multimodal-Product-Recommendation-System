"""Text normalisation shared by every intent parser.

`fold` is 1:1 with the NFC-normalised input (same length), so match spans found on the folded text can be cut out
of the original string to keep the user's diacritics for the multilingual encoder.
"""
from __future__ import annotations

import re
import unicodedata


def _base(ch: str) -> str:
    if ch in "đĐ":
        return "d"
    decomposed = unicodedata.normalize("NFD", ch)
    return decomposed[0] if decomposed else ch


def fold(text: str) -> str:
    return "".join(_base(c) for c in unicodedata.normalize("NFC", text).lower())


_VI_MARKS = re.compile(r"[ăâđêôơưàáạảãằắặẳẵầấậẩẫèéẹẻẽềếệểễìíịỉĩòóọỏõồốộổỗờớợởỡùúụủũừứựửữỳýỵỷỹ]", re.IGNORECASE)
_VI_WORDS = {"toi", "minh", "cho", "tim", "muon", "can", "giay", "ao", "quan", "vay", "tui", "duoi", "tren", "khoang", "gia", "re", "hon",
             "mau", "cai", "nay", "kia", "nao", "xin", "chao", "goi", "y", "san", "pham", "so", "sanh", "giup", "voi", "va", "khong", "co"}


def detect_lang(text: str, default: str = "vi") -> str:
    if _VI_MARKS.search(text):
        return "vi"
    words = set(re.findall(r"[a-z]+", fold(text)))
    if words & _VI_WORDS:
        return "vi"
    return "en" if words else default
