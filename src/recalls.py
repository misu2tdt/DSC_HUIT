"""Đọc danh sách thu hồi (thật / giả lập / cả hai)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
REAL_CSV = DATA_DIR / "recalls.csv"
SIM_CSV = DATA_DIR / "recalls_simulated.csv"

COLUMNS = ["ma_van_ban", "ngay", "ten_san_pham", "nhan_hieu", "so_lo", "hsd", "ly_do", "link_goc"]


def _read(path: Path, default_source: str) -> pd.DataFrame:
    # dtype=str để giữ số 0 đầu của số lô
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if "nguon" not in df.columns:
        df["nguon"] = default_source
    return df


def load_recalls(source: str = "both") -> pd.DataFrame:
    """source: 'real' | 'sim' | 'both'."""
    frames: list[pd.DataFrame] = []
    if source in ("real", "both") and REAL_CSV.exists():
        frames.append(_read(REAL_CSV, "that"))
    if source in ("sim", "both") and SIM_CSV.exists():
        frames.append(_read(SIM_CSV, "gia_lap"))
    if not frames:
        return pd.DataFrame(columns=COLUMNS + ["nguon"])
    df = pd.concat(frames, ignore_index=True).fillna("")
    return df[COLUMNS + ["nguon"] + [c for c in df.columns if c not in COLUMNS + ["nguon"]]]
