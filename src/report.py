"""Xuất hình và bảng cho báo cáo từ per_image.csv (không cần chạy lại OCR).

python -m src.report results/demo     # đọc results/demo/per_image.csv, ghi file vào cùng thư mục
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

RECALLED, NOT_RECALLED, UNSURE = "THUỘC LÔ THU HỒI", "KHÔNG THUỘC", "CHƯA CHẮC"
METHOD_LABEL = {"A_name_only": "A (theo tên)", "B_exact": "B (OCR, khớp chính xác)",
                "C_robust": "C (OCR, xử lý lỗi ký tự)"}
METHOD_SHORT = {"A_name_only": "A", "B_exact": "B", "C_robust": "C"}
COND_LABEL = {"ro": "Rõ", "mo": "Mờ", "in_chim": "In chìm", "nghieng": "Nghiêng", "tat_ca": "Tất cả"}
COND_ORDER = ["ro", "mo", "in_chim", "nghieng", "tat_ca"]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False})


def _agg(g: pd.DataFrame) -> dict:
    gt = g["co_bi_thu_hoi"].astype(int) == 1
    dec = g["ket_luan"]
    tp = int(((dec == RECALLED) & gt).sum())
    fn = int(((dec == NOT_RECALLED) & gt).sum())
    fp = int(((dec == RECALLED) & ~gt).sum())
    tn = int(((dec == NOT_RECALLED) & ~gt).sum())
    return {"so_anh": len(g), "TP": tp, "FN": fn, "FP": fp, "TN": tn,
            "chua_chac": int((dec == UNSURE).sum()),
            "chua_chac_lo_thu_hoi": int(((dec == UNSURE) & gt).sum()),
            "recall": round(tp / (tp + fn), 3) if tp + fn else float("nan"),
            "precision": round(tp / (tp + fp), 3) if tp + fp else float("nan")}


def metrics_by_condition(per_image: pd.DataFrame) -> pd.DataFrame:
    recs = [{"phuong_an": m, "dieu_kien_anh": c, **_agg(g)}
            for (m, c), g in per_image.groupby(["phuong_an", "dieu_kien_anh"])]
    recs += [{"phuong_an": m, "dieu_kien_anh": "tat_ca", **_agg(g)}
             for m, g in per_image.groupby("phuong_an")]
    df = pd.DataFrame(recs)
    df["_o"] = df["dieu_kien_anh"].map({c: i for i, c in enumerate(COND_ORDER)}).fillna(99)
    return df.sort_values(["phuong_an", "_o"]).drop(columns="_o").reset_index(drop=True)


def plot_fn_fp(metrics: pd.DataFrame, out: Path) -> None:
    tot = metrics[metrics["dieu_kien_anh"] == "tat_ca"].set_index("phuong_an")
    tot = tot.reindex([m for m in METHOD_LABEL if m in tot.index])
    labels = [METHOD_LABEL[m] for m in tot.index]
    x = range(len(tot))
    w = 0.26
    fig, ax = plt.subplots(figsize=(8, 4.2))
    series = [("FN", "Lô thu hồi bị bỏ sót (FN)", "#c62828"),
              ("FP", "Lô bị gắn nhầm (FP)", "#ef8f00"),
              ("chua_chac", "Chưa chắc", "#9e9e9e")]
    for k, (col, name, color) in enumerate(series):
        vals = tot[col].tolist()
        bars = ax.bar([i + (k - 1) * w for i in x], vals, w, label=name, color=color)
        ax.bar_label(bars, padding=2, fontsize=10)
    ax.set_xticks(list(x), labels)
    ax.set_ylabel("Số ảnh")
    ax.set_title(f"Kết quả theo phương án ({int(tot['so_anh'].iloc[0])} ảnh)")
    ax.yaxis.get_major_locator().set_params(integer=True)
    ax.set_ylim(0, max(1, tot[["FN", "FP", "chua_chac"]].values.max()) * 1.25)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_conditions(per_image: pd.DataFrame, out: Path) -> None:
    imgs = per_image.drop_duplicates("file_anh")
    ct = pd.crosstab(imgs["dieu_kien_anh"], imgs["co_bi_thu_hoi"].astype(int))
    ct = ct.reindex([c for c in COND_ORDER if c in ct.index]).reindex(columns=[1, 0], fill_value=0)
    fig, ax = plt.subplots(figsize=(7, 4.4))
    left = [0] * len(ct)
    for col, name, color in [(1, "Thuộc lô thu hồi", "#c62828"), (0, "Không thu hồi", "#2e7d32")]:
        vals = ct[col].tolist()
        bars = ax.barh([COND_LABEL.get(c, c) for c in ct.index], vals, left=left, color=color, label=name)
        ax.bar_label(bars, label_type="center", color="white", fontsize=10,
                     labels=[str(v) if v else "" for v in vals])
        left = [a + b for a, b in zip(left, vals)]
    ax.invert_yaxis()
    ax.set_xlabel("Số ảnh")
    ax.set_title(f"Phân bố {len(imgs)} ảnh theo điều kiện chụp")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def _fmt(v: float) -> str:
    return "--" if pd.isna(v) else f"{v:.2f}"


def latex_table(metrics: pd.DataFrame) -> str:
    lines = [r"\begin{tabular}{|c|c|c|c|c|c|c|}", r"\hline",
             r"\textbf{Phương án} & \textbf{Điều kiện ảnh} & \textbf{FN} & \textbf{FP} & "
             r"\textbf{Chưa chắc} & \textbf{Recall} & \textbf{Precision}\\ \hline"]
    for m in [x for x in METHOD_LABEL if x in set(metrics["phuong_an"])]:
        g = metrics[metrics["phuong_an"] == m]
        for j, r in enumerate(g.to_dict("records")):
            first = rf"\multirow{{{len(g)}}}{{*}}{{{METHOD_SHORT[m]}}}" if j == 0 else ""
            cells = [COND_LABEL.get(r["dieu_kien_anh"], r["dieu_kien_anh"]), r["FN"], r["FP"],
                     r["chua_chac"], _fmt(r["recall"]), _fmt(r["precision"])]
            if r["dieu_kien_anh"] == "tat_ca":
                cells = [rf"\textbf{{{c}}}" for c in cells]
            end = r"\\ \hline" if j == len(g) - 1 else rf"\\ \cline{{2-7}}"
            lines.append(" & ".join([first] + [str(c) for c in cells]) + end)
    lines.append(r"\end{tabular}")
    return "\n".join(lines) + "\n"


def error_cases(per_image: pd.DataFrame) -> pd.DataFrame:
    """Ảnh mà ít nhất 1 phương án sai hoặc 'chưa chắc' (để chọn ví dụ phân tích lỗi)."""
    keep = ["file_anh", "ten_sp", "so_lo_that", "dieu_kien_anh", "co_bi_thu_hoi", "cac_ung_vien_lo",
            "lo_ocr_chinh_xac", "lo_ocr_sau_chuan_hoa", "ten_khop"]
    wide = per_image.pivot_table(index="file_anh", columns="phuong_an", values="ket_luan", aggfunc="first")
    wide.columns = [f"ket_luan_{METHOD_SHORT.get(c, c)}" for c in wide.columns]
    base = per_image.drop_duplicates("file_anh")[keep].set_index("file_anh")
    df = base.join(wide).reset_index()
    truth = df["co_bi_thu_hoi"].astype(int).map({1: RECALLED, 0: NOT_RECALLED})
    dec_cols = [c for c in df.columns if c.startswith("ket_luan_")]
    wrong = pd.concat([df[c] != truth for c in dec_cols], axis=1)
    df["phuong_an_sai"] = wrong.apply(
        lambda r: ",".join(c.replace("ket_luan_", "") for c, w in zip(dec_cols, r) if w), axis=1)
    return df[wrong.any(axis=1)].reset_index(drop=True)


def make_report(per_image: pd.DataFrame, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    if per_image.empty:
        return []
    m = metrics_by_condition(per_image)
    files = {
        "metrics_by_condition.csv": lambda p: m.to_csv(p, index=False, encoding="utf-8-sig"),
        "ketqua_fn_fp.png": lambda p: plot_fn_fp(m, p),
        "thongke_dieukien.png": lambda p: plot_conditions(per_image, p),
        "ketqua_table.tex": lambda p: p.write_text(latex_table(m), encoding="utf-8"),
        "ca_loi.csv": lambda p: error_cases(per_image).to_csv(p, index=False, encoding="utf-8-sig"),
    }
    paths = []
    for name, fn in files.items():
        fn(out_dir / name)
        paths.append(out_dir / name)
    return paths


if __name__ == "__main__":
    d = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
    pi = pd.read_csv(d / "per_image.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")
    for p in make_report(pi, d):
        print("Đã ghi", p)
