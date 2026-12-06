"""Wrapper EasyOCR: trả về list (text, confidence, bbox). Chạy offline, không gọi API ngoài."""
from __future__ import annotations

from functools import lru_cache
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

OcrItem = tuple[str, float, list[list[float]]]  # (text, conf, 4 điểm bbox)
MAX_SIDE = 1600  # ảnh điện thoại rất lớn -> thu nhỏ cho nhanh


@lru_cache(maxsize=1)
def get_reader(gpu: bool = False) -> Any:
    """Tạo EasyOCR reader (lần đầu sẽ tải model về ~/.EasyOCR)."""
    import easyocr

    return easyocr.Reader(["vi", "en"], gpu=gpu, verbose=False)


def load_image(src: Any) -> np.ndarray:
    """Đọc ảnh (path / file-like) -> mảng RGB, tự xoay theo EXIF của điện thoại."""
    img = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
    return np.array(img)


def resize_max(img: np.ndarray, max_side: int = MAX_SIDE) -> tuple[np.ndarray, float]:
    h, w = img.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return img, scale


def preprocess(img: np.ndarray) -> np.ndarray:
    """Grayscale + CLAHE (tăng tương phản cục bộ) + sharpen: giúp ảnh mờ / chữ in chìm."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    gray = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray)
    blur = cv2.GaussianBlur(gray, (0, 0), 3)
    sharp = cv2.addWeighted(gray, 1.6, blur, -0.6, 0)  # unsharp mask
    return cv2.cvtColor(sharp, cv2.COLOR_GRAY2RGB)


def run_ocr(img: np.ndarray, use_preprocess: bool = False, reader: Any = None) -> list[OcrItem]:
    """OCR ảnh RGB; bbox trả về theo toạ độ ảnh gốc."""
    reader = reader or get_reader()
    small, scale = resize_max(img)
    src = preprocess(small) if use_preprocess else small
    out: list[OcrItem] = []
    for bbox, text, conf in reader.readtext(src):
        pts = [[float(x) / scale, float(y) / scale] for x, y in bbox]
        out.append((str(text), float(conf), pts))
    return out


def draw_boxes(img: np.ndarray, items: list[OcrItem], highlight: set[int] | None = None) -> np.ndarray:
    """Vẽ bbox OCR: vùng số lô màu đỏ (tô nền), còn lại màu xanh lá."""
    highlight = highlight or set()
    canvas = img.copy()
    overlay = img.copy()
    thick = max(2, int(max(img.shape[:2]) / 400))
    for i, (_, _, pts) in enumerate(items):
        poly = np.array(pts, dtype=np.int32).reshape(-1, 1, 2)
        if i in highlight:
            cv2.fillPoly(overlay, [poly], (255, 0, 0))
            cv2.polylines(canvas, [poly], True, (255, 0, 0), thick + 1)
        else:
            cv2.polylines(canvas, [poly], True, (0, 200, 0), thick)
    return cv2.addWeighted(overlay, 0.25, canvas, 0.75, 0) if highlight else canvas
