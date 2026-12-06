"""Tách tên sản phẩm, số lô, HSD từ kết quả OCR bằng regex + rapidfuzz."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import pandas as pd
from rapidfuzz import fuzz

from .normalize import normalize_lot, normalize_text, strip_accents

OcrItem = tuple[str, float, Any]


@dataclass
class LotCandidate:
    text: str
    conf: float = 1.0
    box_ids: tuple[int, ...] = ()
    source: str = "manual"  # label | fallback | manual


@dataclass
class Extraction:
    full_text: str
    lots: list[LotCandidate] = field(default_factory=list)
    hsd: str | None = None
    name: str = ""          # tên SP trong danh sách thu hồi khớp nhất (nếu đủ ngưỡng)
    name_score: float = 0.0


# --- Số lô ---------------------------------------------------------------
# Nhãn: LOT / L0T / Lot No / Batch (No) / Số lô / SL / L: / B:  (chạy trên text đã bỏ dấu)
LOT_LABEL_RE = re.compile(
    r"(?:\bl[o0]t(?:\s*no\.?|\s*number)?(?![a-z])"
    r"|\bbatch(?:\s*no\.?)?(?![a-z])"
    r"|\bso\s*lo(?![a-z])"
    r"|\bsl(?![a-z])"
    r"|\b[lb](?=\s*[:.]))"
    r"[\s:.#\-]*(?P<val>[a-z0-9|]+(?:[ \-][a-z0-9|]+)*)",
    re.IGNORECASE,
)
STOPWORDS = {"EXP", "HSD", "NSX", "SX", "MFG", "MFD", "BB", "BEST", "USE", "DATE", "NGAY", "HAN", "PROD"}
TRAILING_STOP_RE = re.compile(r"(EXP|HSD|NSX|MFG|MFD|BB)$", re.IGNORECASE)
FALLBACK_RE = re.compile(r"(?<![A-Za-z0-9|])[A-Za-z0-9|]{5,14}(?![A-Za-z0-9|])")
MAX_LOT_LEN = 14


def _take_lot(val: str) -> tuple[str, int]:
    """Ghép các token của giá trị sau nhãn thành số lô. Trả về (số lô, số ký tự đã dùng)."""
    out, used = "", 0
    for m in re.finditer(r"[A-Za-z0-9|]+", val):
        tok = m.group()
        if tok.upper() in STOPWORDS:
            break
        # token thứ 2 trở đi chỉ ghép nếu có chữ số và tổng độ dài hợp lý ("2210 269454")
        if out and (not any(c.isdigit() for c in tok) or len(out) + len(tok) > MAX_LOT_LEN):
            break
        out += tok
        used = m.end()
    out = TRAILING_STOP_RE.sub("", out) if len(out) > 5 else out
    return out, used


def _boxes_in(span: tuple[int, int], offsets: list[tuple[int, int]]) -> tuple[int, ...]:
    s, e = span
    return tuple(i for i, (bs, be) in enumerate(offsets) if bs < e and be > s)


def extract_lots(items: list[OcrItem]) -> list[LotCandidate]:
    texts = [strip_accents(t) for t, _, _ in items]
    confs = [c for _, c, _ in items]
    # ghép các box thành 1 chuỗi, nhớ vị trí từng box để biết số lô nằm ở box nào
    offsets: list[tuple[int, int]] = []
    pos = 0
    for t in texts:
        offsets.append((pos, pos + len(t)))
        pos += len(t) + 1
    joined = " ".join(texts)

    cands: list[LotCandidate] = []
    seen: set[str] = set()
    for m in LOT_LABEL_RE.finditer(joined):
        lot, used = _take_lot(m.group("val"))
        if len(lot) < 4 or not any(c.isdigit() for c in lot) or normalize_lot(lot) in seen:
            continue
        vs = m.start("val")
        val_boxes = _boxes_in((vs, vs + used), offsets)
        all_boxes = _boxes_in((m.start(), vs + used), offsets)
        conf = min((confs[i] for i in val_boxes), default=0.0)
        cands.append(LotCandidate(lot.upper(), conf, all_boxes, "label"))
        seen.add(normalize_lot(lot))

    if cands:
        return cands
    # Không có nhãn -> lấy các token chữ-số dài 5-14 ký tự (có >= 3 chữ số) làm ứng viên
    for i, t in enumerate(texts):
        for m in FALLBACK_RE.finditer(t):
            tok = m.group()
            if sum(c.isdigit() for c in tok) < 3 or normalize_lot(tok) in seen:
                continue
            cands.append(LotCandidate(tok.upper(), confs[i], (i,), "fallback"))
            seen.add(normalize_lot(tok))
    return cands


# --- HSD -----------------------------------------------------------------
DATE_PAT = r"(\d{4}[/.\-]\d{1,2}[/.\-]\d{1,2}|\d{1,2}[/.\-]\d{1,2}[/.\-]\d{2,4}|\d{1,2}[/.\-]\d{2,4})"
HSD_RE = re.compile(
    r"(?:\bexp(?:iry)?(?:\s*date)?|\bhsd|\bhan\s*su\s*dung|\bbb|\bbest\s*before(?:\s*end)?|\buse\s*by)"
    r"[\s:.]*" + DATE_PAT,
    re.IGNORECASE,
)
ANY_DATE_RE = re.compile(r"(?<!\d)" + DATE_PAT + r"(?!\d)")


def parse_date(s: str) -> str | None:
    """dd/mm/yyyy, yyyy-mm-dd, mm/yy -> 'YYYY-MM-DD' hoặc 'YYYY-MM'. Sai định dạng -> None."""
    parts = [int(p) for p in re.split(r"[/.\-]", s) if p]
    try:
        if len(parts) == 3:
            if parts[0] > 999:
                y, m, d = parts
            else:
                d, m, y = parts
                if m > 12 and d <= 12:  # kiểu Mỹ mm/dd/yyyy
                    d, m = m, d
            y = y + 2000 if y < 100 else y
            return date(y, m, d).isoformat()
        if len(parts) == 2:
            m, y = parts
            y = y + 2000 if y < 100 else y
            if 1 <= m <= 12 and 2000 <= y <= 2100:
                return f"{y:04d}-{m:02d}"
    except ValueError:
        return None
    return None


def extract_hsd(text: str) -> str | None:
    m = HSD_RE.search(text)
    if m:
        return parse_date(m.group(1)) or m.group(1)
    # không có nhãn: lấy ngày muộn nhất trong ảnh (thường HSD sau NSX)
    dates = [d for d in (parse_date(x) for x in ANY_DATE_RE.findall(text)) if d]
    return max(dates) if dates else None


# --- Tên sản phẩm --------------------------------------------------------
def name_score(name_text: str, row: pd.Series | dict) -> float:
    """Điểm khớp (0-100) giữa text OCR/nhập tay và tên SP / nhãn hiệu của 1 dòng thu hồi."""
    text = normalize_text(name_text)
    if not text:
        return 0.0
    best = 0.0
    for col in ("ten_san_pham", "nhan_hieu"):
        f = normalize_text(str(row.get(col, "") or ""))
        if len(f) < 3:
            continue
        # partial_ratio chỉ khi tên ngắn hơn text, tránh text OCR ngắn ("premium") khớp nhầm tên dài
        s = fuzz.partial_ratio(f, text) if len(f) <= len(text) else fuzz.ratio(f, text)
        best = max(best, s)
    return float(best)


def extract_fields(items: list[OcrItem], recalls: pd.DataFrame | None = None,
                   name_thr: float = 85.0) -> Extraction:
    full_text = " ".join(t for t, _, _ in items)
    ex = Extraction(full_text=full_text, lots=extract_lots(items),
                    hsd=extract_hsd(strip_accents(full_text)))
    if recalls is not None and len(recalls):
        scores = [(name_score(full_text, r), r["ten_san_pham"]) for _, r in recalls.iterrows()]
        s, n = max(scores, key=lambda x: x[0])
        ex.name_score = s
        if s >= name_thr:
            ex.name = n
    return ex
