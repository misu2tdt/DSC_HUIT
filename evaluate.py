"""Đánh giá 3 phương án A/B/C trên tập ảnh có nhãn.

python evaluate.py --labels data/labels.csv --recalls both
-> results/labels/: metrics.csv, per_image.csv, metrics_by_condition.csv,
   ketqua_fn_fp.png, thongke_dieukien.png, ketqua_table.tex, ca_loi.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from src.extract import extract_fields
from src.matcher import METHODS, match
from src.normalize import clean_lot, normalize_lot
from src.ocr import get_reader, load_image, run_ocr
from src.recalls import load_recalls
from src.report import make_report, metrics_by_condition

ROOT = Path(__file__).resolve().parent
LABEL_COLS = ["file_anh", "ten_sp", "so_lo_that", "dieu_kien_anh", "co_bi_thu_hoi"]


def load_labels(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    missing = set(LABEL_COLS) - set(df.columns)
    if missing:
        raise ValueError(f"labels thiếu cột: {missing}")
    df["co_bi_thu_hoi"] = df["co_bi_thu_hoi"].astype(int)
    return df


def evaluate(labels: pd.DataFrame, recalls: pd.DataFrame, images_dir: Path,
             conf_thr: float = 0.6, use_preprocess: bool = False, reader: Any = None,
             progress: Callable[[int, int, str], None] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """OCR mỗi ảnh 1 lần, chạy cả 3 phương án. Trả về (metrics, per_image)."""
    reader = reader or get_reader()
    rows: list[dict] = []
    n = len(labels)
    for i, lab in enumerate(labels.to_dict("records")):
        path = images_dir / lab["file_anh"]
        if progress:
            progress(i, n, lab["file_anh"])
        if not path.exists():
            print(f"[bỏ qua] không thấy ảnh {path}")
            continue
        items = run_ocr(load_image(path), use_preprocess, reader)
        ex = extract_fields(items, recalls)
        name_text = ex.name or ex.full_text
        truth = lab["so_lo_that"]
        for m in METHODS:
            r = match(m, name_text, ex.lots, recalls, conf_thr=conf_thr)
            rows.append({
                **lab,
                "phuong_an": METHODS[m],
                "ket_luan": r["decision"],
                "so_lo_doc": r["lot_read"],
                "cac_ung_vien_lo": "; ".join(c.text for c in ex.lots),
                "lo_ocr_chinh_xac": any(clean_lot(c.text) == clean_lot(truth) for c in ex.lots),
                "lo_ocr_sau_chuan_hoa": any(normalize_lot(c.text) == normalize_lot(truth) for c in ex.lots),
                "ten_khop": ex.name,
                "hsd_doc": ex.hsd or "",
                "ly_do": r["reason"],
            })
    if progress:
        progress(n, n, "xong")
    per_image = pd.DataFrame(rows)
    return compute_metrics(per_image), per_image


def compute_metrics(per_image: pd.DataFrame) -> pd.DataFrame:
    """Bảng phương án × điều kiện ảnh (+ dòng 'tat_ca'). "Chưa chắc" tính riêng, không vào TP/FP/FN/TN."""
    if per_image.empty:
        return pd.DataFrame()
    return metrics_by_condition(per_image)


def save_results(metrics: pd.DataFrame, per_image: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(out_dir / "metrics.csv", index=False, encoding="utf-8-sig")
    per_image.to_csv(out_dir / "per_image.csv", index=False, encoding="utf-8-sig")
    make_report(per_image, out_dir)  # hình + bảng LaTeX + ca lỗi cho báo cáo


def main() -> None:
    ap = argparse.ArgumentParser(description="Đánh giá 3 phương án đối chiếu lô thu hồi")
    ap.add_argument("--labels", default="data/labels.csv")
    ap.add_argument("--recalls", choices=["real", "sim", "both"], default="both")
    ap.add_argument("--images-dir", default="data/images")
    ap.add_argument("--conf", type=float, default=0.6, help="ngưỡng OCR confidence cho phương án C")
    ap.add_argument("--preprocess", action="store_true", help="bật grayscale + CLAHE + sharpen")
    ap.add_argument("--out", default=None, help="mặc định results/<tên file nhãn>")
    a = ap.parse_args()

    labels = load_labels(ROOT / a.labels)
    recalls = load_recalls(a.recalls)
    metrics, per_image = evaluate(labels, recalls, ROOT / a.images_dir, a.conf, a.preprocess,
                                  progress=lambda i, n, f: print(f"[{i}/{n}] {f}"))
    out = a.out or f"results/{Path(a.labels).stem}"
    save_results(metrics, per_image, ROOT / out)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(metrics.to_string(index=False))
    print(f"Đã lưu kết quả, hình và bảng LaTeX vào {out}/")


if __name__ == "__main__":
    main()
