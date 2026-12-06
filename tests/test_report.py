from pathlib import Path

import pandas as pd

from src.report import make_report, metrics_by_condition

ROOT = Path(__file__).resolve().parent.parent


def test_report_from_demo_per_image(tmp_path):
    pi = pd.read_csv(ROOT / "results/demo/per_image.csv", dtype=str, keep_default_na=False,
                     encoding="utf-8-sig")
    m = metrics_by_condition(pi)
    tot = m[m["dieu_kien_anh"] == "tat_ca"].set_index("phuong_an")
    assert tot.loc["A_name_only", "FP"] == 4      # A báo nhầm hộp cùng tên khác lô
    assert tot.loc["B_exact", "FN"] == 1          # B bỏ sót ca OCR đọc D -> 0
    assert tot.loc["C_robust", "chua_chac"] == 1  # C đưa ca đó vào "chưa chắc"
    files = make_report(pi, tmp_path)
    assert all(p.exists() and p.stat().st_size > 0 for p in files)
    assert r"\multirow{5}{*}{C}" in (tmp_path / "ketqua_table.tex").read_text(encoding="utf-8")
