"""Sinh bộ ảnh bao bì TỔNG HỢP (vẽ chữ bằng PIL) để chạy thử pipeline khi chưa có ảnh thật.

python make_demo_data.py  ->  data/images/demo/*.png + data/labels_demo.csv
Chỉ dùng kiểm thử; kết quả báo cáo nên dựa trên ảnh chụp thật (data/labels.csv).
"""
from __future__ import annotations

import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data/images/demo"

# (mã, tên lớn, dòng phụ, số lô, HSD, có bị thu hồi?, màu nền)
CASES = [
    ("a2_lo1", "a2 Platinum", "Premium Infant Formula - USA 31.7 oz", "2210269454", "15/07/2026", 1, (235, 225, 200)),
    ("a2_lo2", "a2 Platinum", "Premium Infant Formula - USA 31.7 oz", "2210324609", "21/01/2027", 1, (235, 225, 200)),
    ("a2_khac", "a2 Platinum", "Premium Infant Formula - USA 31.7 oz", "2210555123", "10/03/2027", 0, (235, 225, 200)),
    ("allernova", "Allernova AR", "Novalac - Sữa công thức 400g", "183403", "30/06/2027", 1, (220, 235, 245)),
    ("demomilk", "DemoMilk", "Sữa tươi tiệt trùng 180ml", "DM24A1057", "30/12/2026", 1, (225, 240, 225)),
    ("safejuice", "SafeJuice", "Nước ép táo 250ml", "SJ5566778", "01/05/2027", 0, (245, 230, 230)),
]
CONDITIONS = ["ro", "mo", "in_chim", "nghieng"]


def font(size: int) -> ImageFont.FreeTypeFont:
    for f in ("arial.ttf", "DejaVuSans.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def render(name: str, sub: str, lot: str, hsd: str, bg: tuple[int, int, int], cond: str) -> Image.Image:
    img = Image.new("RGB", (1000, 620), bg)
    d = ImageDraw.Draw(img)
    d.text((60, 60), name, fill=(30, 30, 90), font=font(86))
    d.text((60, 180), sub, fill=(60, 60, 60), font=font(38))
    lot_line, exp_line = f"LOT: {lot}", f"EXP: {hsd}"
    if cond == "in_chim":
        # chữ dập nổi: cùng màu nền, chỉ có viền sáng/tối
        base = (200, 200, 200)
        d.rectangle([40, 340, 960, 560], fill=base)
        for (x, y, t) in [(70, 360, lot_line), (70, 460, exp_line)]:
            d.text((x - 2, y - 2), t, fill=(232, 232, 232), font=font(56))
            d.text((x + 2, y + 2), t, fill=(150, 150, 150), font=font(56))
            d.text((x, y), t, fill=base, font=font(56))
    else:
        d.text((70, 360), lot_line, fill=(0, 0, 0), font=font(56))
        d.text((70, 460), exp_line, fill=(0, 0, 0), font=font(56))
    if cond == "mo":
        img = img.filter(ImageFilter.GaussianBlur(3.5))
    elif cond == "nghieng":
        img = img.rotate(14, expand=True, fillcolor=(120, 120, 120))
    return img


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for code, name, sub, lot, hsd, recalled, bg in CASES:
        for cond in CONDITIONS:
            fn = f"{code}_{cond}.png"
            render(name, sub, lot, hsd, bg, cond).save(OUT / fn)
            rows.append({"file_anh": f"demo/{fn}", "ten_sp": name, "so_lo_that": lot,
                         "dieu_kien_anh": cond, "co_bi_thu_hoi": recalled})
    with open(ROOT / "data/labels_demo.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Đã tạo {len(rows)} ảnh trong {OUT} và data/labels_demo.csv")


if __name__ == "__main__":
    main()
