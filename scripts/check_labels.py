"""Kiểm tra file nhãn trước khi chạy đánh giá.

python scripts/check_labels.py                       # mặc định data/labels.csv
python scripts/check_labels.py data/labels_demo.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.normalize import clean_lot  # noqa: E402
from src.recalls import load_recalls  # noqa: E402

COLS = ["file_anh", "ten_sp", "so_lo_that", "dieu_kien_anh", "co_bi_thu_hoi"]
CONDITIONS = {"ro", "mo", "in_chim", "nghieng"}
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def check(path: Path) -> int:
    if not path.exists():
        print(f"Không thấy {path}")
        return 1
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    missing = [c for c in COLS if c not in df.columns]
    if missing:
        print(f"Thiếu cột: {missing}. Header đúng: {','.join(COLS)}")
        return 1
    if df.empty:
        print("File chưa có dòng nào (chỉ có header).")
        return 0

    recalled_lots = {clean_lot(x) for x in load_recalls("both")["so_lo"] if x}
    images_dir = ROOT / "data/images"
    errors: list[str] = []
    seen: set[str] = set()
    for i, r in enumerate(df.to_dict("records"), start=2):  # dòng 1 là header
        f = r["file_anh"].strip()
        p = images_dir / f
        if not f:
            errors.append(f"dòng {i}: thiếu file_anh")
        elif f in seen:
            errors.append(f"dòng {i}: file_anh '{f}' bị lặp")
        elif p.suffix.lower() == ".heic":
            errors.append(f"dòng {i}: '{f}' là HEIC (iPhone) — hãy đổi sang .jpg "
                          "(iPhone: Cài đặt > Camera > Định dạng > Tương thích nhất)")
        elif p.suffix.lower() not in IMG_EXT:
            errors.append(f"dòng {i}: '{f}' không phải ảnh hỗ trợ ({', '.join(sorted(IMG_EXT))})")
        elif not p.exists():
            errors.append(f"dòng {i}: không thấy ảnh data/images/{f}")
        seen.add(f)

        if r["dieu_kien_anh"] not in CONDITIONS:
            errors.append(f"dòng {i}: dieu_kien_anh '{r['dieu_kien_anh']}' phải là một trong {sorted(CONDITIONS)}")
        if not r["so_lo_that"].strip():
            errors.append(f"dòng {i}: thiếu so_lo_that")
        flag = r["co_bi_thu_hoi"].strip()
        if flag not in {"0", "1"}:
            errors.append(f"dòng {i}: co_bi_thu_hoi phải là 0 hoặc 1 (đang là '{flag}')")
        elif flag == "1" and clean_lot(r["so_lo_that"]) not in recalled_lots:
            errors.append(f"dòng {i}: co_bi_thu_hoi=1 nhưng số lô '{r['so_lo_that']}' "
                          "không có trong recalls.csv hoặc recalls_simulated.csv")
        elif flag == "0" and clean_lot(r["so_lo_that"]) in recalled_lots:
            errors.append(f"dòng {i}: co_bi_thu_hoi=0 nhưng số lô '{r['so_lo_that']}' CÓ trong danh sách thu hồi")

    # Thống kê nhanh
    print(f"{len(df)} ảnh | thu hồi: {(df['co_bi_thu_hoi'] == '1').sum()} | "
          f"không thu hồi: {(df['co_bi_thu_hoi'] == '0').sum()}")
    print(pd.crosstab(df["dieu_kien_anh"], df["co_bi_thu_hoi"]).to_string())
    names_per_lot = df.groupby("ten_sp")["so_lo_that"].nunique()
    if not (names_per_lot > 1).any():
        print("Lưu ý: chưa có cặp 'cùng tên sản phẩm, khác số lô' — đây là ca kiểm thử chính của đề.")

    if errors:
        print(f"\n{len(errors)} lỗi:")
        print("\n".join("  - " + e for e in errors))
        return 1
    print("\nOK, không có lỗi.")
    return 0


if __name__ == "__main__":
    sys.exit(check(ROOT / (sys.argv[1] if len(sys.argv) > 1 else "data/labels.csv")))
