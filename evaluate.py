"""Đánh giá 3 phương án A/B/C trên tập ảnh có nhãn.

python evaluate.py --labels data/labels.csv --recalls both
-> results/metrics.csv, results/per_image.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from src.extract import extract_fields
from src.matcher import METHODS, NOT_RECALLED, RECALLED, UNSURE, match
from src.normalize import clean_lot, normalize_lot
from src.ocr import get_reader, load_image, run_ocr
from src.recalls import load_recalls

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


def _agg(g: pd.DataFrame) -> dict[str, Any]:
    gt = g["co_bi_thu_hoi"] == 1
    dec = g["ket_luan"]
    tp = int(((dec == RECALLED) & gt).sum())
    fn = int(((dec == NOT_RECALLED) & gt).sum())
    fp = int(((dec == RECALLED) & ~gt).sum())
    tn = int(((dec == NOT_RECALLED) & ~gt).sum())
    return {
        "so_anh": len(g), "TP": tp, "FN": fn, "FP": fp, "TN": tn,
        "chua_chac": int((dec == UNSURE).sum()),
        "chua_chac_lo_thu_hoi": int(((dec == UNSURE) & gt).sum()),
        # "chưa chắc" không tính vào TP/FP/FN/TN
        "recall": round(tp / (tp + fn), 3) if tp + fn else float("nan"),
        "precision": round(tp / (tp + fp), 3) if tp + fp else float("nan"),
    }


def compute_metrics(per_image: pd.DataFrame) -> pd.DataFrame:
    """Bảng phương án × điều kiện ảnh (+ dòng 'tat_ca' cho mỗi phương án)."""
    if per_image.empty:
        return pd.DataFrame()
    recs = [{"phuong_an": m, "dieu_kien_anh": c, **_agg(g)}
            for (m, c), g in per_image.groupby(["phuong_an", "dieu_kien_anh"])]
    recs += [{"phuong_an": m, "dieu_kien_anh": "tat_ca", **_agg(g)}
             for m, g in per_image.groupby("phuong_an")]
    return pd.DataFrame(recs).sort_values(["phuong_an", "dieu_kien_anh"]).reset_index(drop=True)


def save_results(metrics: pd.DataFrame, per_image: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(out_dir / "metrics.csv", index=False, encoding="utf-8-sig")
    per_image.to_csv(out_dir / "per_image.csv", index=False, encoding="utf-8-sig")


def main() -> None:
    ap = argparse.ArgumentParser(description="Đánh giá 3 phương án đối chiếu lô thu hồi")
    ap.add_argument("--labels", default="data/labels.csv")
    ap.add_argument("--recalls", choices=["real", "sim", "both"], default="both")
    ap.add_argument("--images-dir", default="data/images")
    ap.add_argument("--conf", type=float, default=0.6, help="ngưỡng OCR confidence cho phương án C")
    ap.add_argument("--preprocess", action="store_true", help="bật grayscale + CLAHE + sharpen")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    labels = load_labels(ROOT / a.labels)
    recalls = load_recalls(a.recalls)
    metrics, per_image = evaluate(labels, recalls, ROOT / a.images_dir, a.conf, a.preprocess,
                                  progress=lambda i, n, f: print(f"[{i}/{n}] {f}"))
    save_results(metrics, per_image, ROOT / a.out)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(metrics.to_string(index=False))
    print(f"Đã lưu {a.out}/metrics.csv và {a.out}/per_image.csv")


if __name__ == "__main__":
    main()
