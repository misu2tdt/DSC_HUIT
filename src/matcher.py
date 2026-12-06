"""3 phương án đối chiếu với danh sách thu hồi: A_name_only, B_exact, C_robust."""
from __future__ import annotations

from typing import Any

import pandas as pd
from rapidfuzz.distance import Levenshtein

from .extract import LotCandidate, name_score
from .normalize import clean_lot, normalize_lot

RECALLED = "THUỘC LÔ THU HỒI"
NOT_RECALLED = "KHÔNG THUỘC"
UNSURE = "CHƯA CHẮC"

METHODS: dict[str, str] = {"A": "A_name_only", "B": "B_exact", "C": "C_robust"}
NAME_THR = 85.0
CONF_THR = 0.6


def _result(decision: str, row: dict | None = None, lot_read: str = "",
            score: float = 0.0, reason: str = "") -> dict[str, Any]:
    return {"decision": decision, "matched_recall": row, "lot_read": lot_read,
            "score": round(float(score), 3), "reason": reason}


def _name_hits(name_text: str, recalls: pd.DataFrame, thr: float) -> list[tuple[dict, float]]:
    """Các dòng thu hồi có tên/nhãn hiệu khớp >= ngưỡng, điểm cao trước."""
    hits = [(r.to_dict(), name_score(name_text, r)) for _, r in recalls.iterrows()]
    return sorted([h for h in hits if h[1] >= thr], key=lambda h: -h[1])


def match_a(name_text: str, lots: list[LotCandidate], recalls: pd.DataFrame,
            name_thr: float = NAME_THR, **_: Any) -> dict[str, Any]:
    """Baseline: chỉ cần trùng tên là cảnh báo (không xét số lô)."""
    lot_read = lots[0].text if lots else ""
    hits = _name_hits(name_text, recalls, name_thr)
    if not hits:
        return _result(NOT_RECALLED, None, lot_read, 0, "Tên/nhãn hiệu không trùng sản phẩm nào trong danh sách")
    row, s = hits[0]
    return _result(RECALLED, row, lot_read, s / 100,
                   f"Trùng tên '{row['ten_san_pham']}' (điểm {s:.0f}) — KHÔNG kiểm tra số lô")


def match_b(name_text: str, lots: list[LotCandidate], recalls: pd.DataFrame,
            name_thr: float = NAME_THR, **_: Any) -> dict[str, Any]:
    """Khớp tên + số lô OCR trùng CHÍNH XÁC (chỉ bỏ khoảng trắng, upper)."""
    hits = _name_hits(name_text, recalls, name_thr)
    if not hits:
        return _result(NOT_RECALLED, None, lots[0].text if lots else "", 0,
                       "Tên/nhãn hiệu không trùng sản phẩm nào trong danh sách")
    if not lots:
        return _result(UNSURE, None, "", 0, "Khớp tên nhưng không đọc được số lô")
    for lot in lots:
        for row, _s in hits:
            if row.get("so_lo") and clean_lot(lot.text) == clean_lot(row["so_lo"]):
                return _result(RECALLED, row, lot.text, 1.0, f"Số lô {lot.text} trùng chính xác lô thu hồi")
    return _result(NOT_RECALLED, None, lots[0].text, 0,
                   f"Khớp tên nhưng số lô '{lots[0].text}' không trùng chính xác lô thu hồi nào")


def match_c(name_text: str, lots: list[LotCandidate], recalls: pd.DataFrame,
            name_thr: float = NAME_THR, conf_thr: float = CONF_THR, **_: Any) -> dict[str, Any]:
    """Khớp tên + số lô sau chuẩn hóa ký tự dễ nhầm, so khoảng cách Levenshtein."""
    hits = _name_hits(name_text, recalls, name_thr)
    if not hits:
        # tên không đọc được nhưng số lô trùng hệt 1 lô thu hồi -> không dám nói "không thuộc"
        for lot in lots:
            for _, r in recalls.iterrows():
                if r["so_lo"] and normalize_lot(lot.text) == normalize_lot(r["so_lo"]):
                    return _result(UNSURE, r.to_dict(), lot.text, 0.5,
                                   f"Số lô {lot.text} trùng lô thu hồi của '{r['ten_san_pham']}' nhưng không đọc được tên SP")
        return _result(NOT_RECALLED, None, lots[0].text if lots else "", 0,
                       "Tên/nhãn hiệu không trùng sản phẩm nào trong danh sách")
    if not lots:
        return _result(UNSURE, None, "", 0, "Khớp tên nhưng không đọc được số lô")

    # chọn cặp (ứng viên số lô, dòng thu hồi) gần nhau nhất; hòa thì ưu tiên confidence cao
    best: tuple[tuple[int, float], LotCandidate, dict] | None = None
    for lot in lots:
        nl = normalize_lot(lot.text)
        for row, _s in hits:
            if not row.get("so_lo"):
                continue
            d = Levenshtein.distance(nl, normalize_lot(row["so_lo"]))
            key = (d, -lot.conf)
            if best is None or key < best[0]:
                best = (key, lot, row)
    if best is None:
        return _result(UNSURE, None, lots[0].text, 0, "Khớp tên nhưng danh sách không có số lô để so")

    (d, _), lot, row = best
    n = max(len(normalize_lot(lot.text)), len(normalize_lot(row["so_lo"])), 1)
    sim = 1 - d / n
    low_conf = lot.conf < conf_thr
    if d == 0 and not low_conf:
        return _result(RECALLED, row, lot.text, sim,
                       f"Số lô {lot.text} khớp lô thu hồi {row['so_lo']} (sau chuẩn hóa, conf {lot.conf:.2f})")
    if d == 0:
        return _result(UNSURE, row, lot.text, sim,
                       f"Số lô khớp {row['so_lo']} nhưng độ tin cậy OCR thấp ({lot.conf:.2f} < {conf_thr})")
    if d == 1:
        return _result(UNSURE, row, lot.text, sim, f"Số lô '{lot.text}' lệch 1 ký tự so với lô thu hồi {row['so_lo']}")
    if low_conf:
        return _result(UNSURE, None, lot.text, sim,
                       f"Số lô '{lot.text}' khác lô thu hồi nhưng độ tin cậy OCR thấp ({lot.conf:.2f})")
    return _result(NOT_RECALLED, None, lot.text, sim,
                   f"Khớp tên nhưng số lô '{lot.text}' khác các lô thu hồi (lệch {d} ký tự)")


_FUNCS = {"A": match_a, "B": match_b, "C": match_c}


def match(method: str, name_text: str, lots: list[LotCandidate], recalls: pd.DataFrame,
          conf_thr: float = CONF_THR, name_thr: float = NAME_THR) -> dict[str, Any]:
    """Chạy 1 phương án ('A' | 'B' | 'C')."""
    res = _FUNCS[method](name_text, lots, recalls, name_thr=name_thr, conf_thr=conf_thr)
    res["method"] = METHODS[method]
    return res
