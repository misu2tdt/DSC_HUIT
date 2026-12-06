"""Các dạng ghi số lô / HSD hay gặp trên bao bì tại Việt Nam."""
import pytest

from src.extract import extract_fields


def lots_of(text: str) -> list[str]:
    return [c.text for c in extract_fields([(text, 0.9, None)]).lots]


@pytest.mark.parametrize("text, lot", [
    ("LOT: 2210269454", "2210269454"),
    ("Lot No.:A123", "A123"),
    ("Lot No. A12345", "A12345"),
    ("Số lô: 24A01", "24A01"),
    ("SỐ LÔ 24A01", "24A01"),
    ("SL 123456", "123456"),
    ("L:2401B", "2401B"),
    ("Batch 9F21", "9F21"),
    ("Batch No: 9F21K", "9F21K"),
    ("L2401B 15/01/27", "L2401B"),
])
def test_lot_formats(text, lot):
    assert lots_of(text)[0] == lot


def test_lot_not_glued_to_date():
    # số lô in liền HSD: không được dính "EXP" hay ngày vào số lô
    assert lots_of("LOT 24A01 EXP 15/01/2027")[0] == "24A01"
    assert lots_of("Số lô: 24A01 HSD: 01/02/2027")[0] == "24A01"


@pytest.mark.parametrize("text, hsd", [
    ("NSX: 01/02/2026 HSD: 01/02/2027", "2027-02-01"),
    ("EXP 2027-01-15", "2027-01-15"),
    ("BB 15.01.27", "2027-01-15"),
    ("Best before 06/2027", "2027-06"),
    ("NSX 01/02/2026 01/02/2027", "2027-02-01"),  # không nhãn -> lấy ngày muộn nhất
])
def test_hsd_formats(text, hsd):
    assert extract_fields([(text, 0.9, None)]).hsd == hsd
