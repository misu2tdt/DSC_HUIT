"""Chuẩn hóa chuỗi + bảng ký tự dễ nhầm khi OCR."""
from __future__ import annotations

import re
import unicodedata

from rapidfuzz.distance import Levenshtein

# Ký tự chữ OCR hay đọc nhầm với số -> quy hết về số (áp dụng cho CẢ hai phía khi so sánh)
CONFUSABLE: dict[str, str] = {
    "O": "0", "D": "0",
    "I": "1", "L": "1", "|": "1",  # 'l' thường -> upper 'L' -> '1'
    "S": "5",
    "B": "8",
    "Z": "2",
    "G": "6",
}


def clean_lot(s: str | None) -> str:
    """Chuẩn hóa nhẹ (phương án B): bỏ khoảng trắng, viết hoa."""
    return re.sub(r"\s+", "", s or "").upper()


def normalize_lot(s: str | None) -> str:
    """Chuẩn hóa mạnh (phương án C): viết hoa, quy ký tự dễ nhầm về số, bỏ ký tự phân cách."""
    s = "".join(CONFUSABLE.get(ch, ch) for ch in clean_lot(s))
    return re.sub(r"[^A-Z0-9]", "", s)


def lot_distance(a: str, b: str) -> int:
    """Khoảng cách Levenshtein giữa 2 số lô sau chuẩn hóa mạnh."""
    return Levenshtein.distance(normalize_lot(a), normalize_lot(b))


def strip_accents(s: str) -> str:
    """Bỏ dấu tiếng Việt (giữ nguyên hoa/thường): 'Số lô' -> 'So lo'."""
    s = (s or "").replace("đ", "d").replace("Đ", "D")
    s = unicodedata.normalize("NFD", s)
    return "".join(ch for ch in s if unicodedata.category(ch) != "Mn")


def normalize_text(s: str | None) -> str:
    """Chuẩn hóa text để so tên: bỏ dấu, lowercase, chỉ giữ chữ-số, gộp khoảng trắng."""
    s = strip_accents(s or "").lower()
    return re.sub(r"[^a-z0-9]+", " ", s).strip()
