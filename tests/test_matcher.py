import pandas as pd
import pytest

from src.extract import LotCandidate, extract_fields, parse_date
from src.matcher import NOT_RECALLED, RECALLED, UNSURE, match

NAME = "a2 Platinum Premium Infant Formula LOT 221O269454"


@pytest.fixture
def recalls() -> pd.DataFrame:
    return pd.DataFrame([
        {"ma_van_ban": "", "ngay": "", "ten_san_pham": "Sữa công thức a2 Platinum Premium USA hộp 31.7oz",
         "nhan_hieu": "a2 Platinum", "so_lo": "2210269454", "hsd": "2026-07-15", "ly_do": "cereulide",
         "link_goc": "", "nguon": "that"},
        {"ma_van_ban": "", "ngay": "", "ten_san_pham": "Allernova AR", "nhan_hieu": "Novalac",
         "so_lo": "183403", "hsd": "", "ly_do": "", "link_goc": "", "nguon": "that"},
    ])


def test_confusable_lot_matches_in_C_not_in_B(recalls):
    lots = [LotCandidate("221O269454", 0.9)]
    assert match("C", NAME, lots, recalls)["decision"] == RECALLED
    assert match("B", NAME, lots, recalls)["decision"] == NOT_RECALLED


def test_same_name_different_lot(recalls):
    # 2 hộp cùng tên, khác lô: A báo nhầm, B/C không
    lots = [LotCandidate("2210999999", 0.95)]
    assert match("A", NAME, lots, recalls)["decision"] == RECALLED
    assert match("B", NAME, lots, recalls)["decision"] == NOT_RECALLED
    assert match("C", NAME, lots, recalls)["decision"] == NOT_RECALLED


def test_C_unsure_cases(recalls):
    # lệch 1 ký tự
    assert match("C", NAME, [LotCandidate("2210269455", 0.95)], recalls)["decision"] == UNSURE
    # khớp nhưng confidence thấp
    assert match("C", NAME, [LotCandidate("2210269454", 0.3)], recalls, conf_thr=0.6)["decision"] == UNSURE
    # khớp tên nhưng không đọc được số lô
    assert match("C", NAME, [], recalls)["decision"] == UNSURE


def test_unrelated_product_not_recalled(recalls):
    lots = [LotCandidate("SJ5566778", 0.99)]
    for m in "ABC":
        assert match(m, "SafeJuice Nuoc ep tao 250ml", lots, recalls)["decision"] == NOT_RECALLED


def test_extract_lot_and_hsd_from_ocr_boxes(recalls):
    items = [("a2 Platinum", 0.99, None), ("LOT:", 0.9, None), ("221O 269454", 0.8, None),
             ("EXP 15/07/2026", 0.95, None)]
    ex = extract_fields(items, recalls)
    assert ex.lots[0].text == "221O269454"
    assert ex.lots[0].box_ids == (1, 2)
    assert ex.hsd == "2026-07-15"
    assert ex.name.startswith("Sữa công thức a2")


def test_extract_vietnamese_label_and_fallback():
    ex = extract_fields([("Số lô: 183403 HSD 06/27", 0.9, None)])
    assert ex.lots[0].text == "183403" and ex.lots[0].source == "label"
    assert ex.hsd == "2027-06"
    ex2 = extract_fields([("Allernova AR", 0.9, None), ("183403", 0.7, None)])
    assert [c.text for c in ex2.lots] == ["183403"] and ex2.lots[0].source == "fallback"


def test_parse_date_formats():
    assert parse_date("2027-01-21") == "2027-01-21"
    assert parse_date("07/15/2026") == "2026-07-15"  # kiểu Mỹ
    assert parse_date("13/13/2026") is None
