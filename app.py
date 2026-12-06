"""Streamlit app: chụp bao bì -> OCR -> đối chiếu danh sách thu hồi.  Chạy: streamlit run app.py"""
from __future__ import annotations

import hashlib
import html
import io
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

import evaluate as ev
from src.extract import LotCandidate, extract_fields
from src.matcher import METHODS, NOT_RECALLED, RECALLED, UNSURE, match
from src.normalize import normalize_text
from src.ocr import OcrItem, draw_boxes, get_reader, load_image, run_ocr
from src.recalls import load_recalls

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Kiểm tra lô thực phẩm bị thu hồi", page_icon="🔎", layout="wide")


@st.cache_resource(show_spinner="Đang tải mô hình EasyOCR (lần đầu có thể mất vài phút)...")
def cached_reader() -> Any:
    return get_reader()


@st.cache_data(show_spinner="Đang đọc chữ trên ảnh (OCR)...", max_entries=50)
def cached_ocr(img_bytes: bytes, use_pre: bool) -> list[OcrItem]:
    return run_ocr(load_image(io.BytesIO(img_bytes)), use_pre, reader=cached_reader())


CARD = {  # nền, viền, icon
    RECALLED: ("#fdecea", "#c62828", "⛔"),
    NOT_RECALLED: ("#e8f5e9", "#2e7d32", "✅"),
    UNSURE: ("#fff8e1", "#ef8f00", "⚠️"),
}


def render_card(res: dict[str, Any]) -> None:
    bg, border, icon = CARD[res["decision"]]
    st.markdown(
        f"""<div style="background:{bg};border-left:10px solid {border};padding:14px 18px;
        border-radius:8px;color:#222;margin:8px 0">
        <div style="font-size:1.6em;font-weight:700;color:{border}">{icon} {res['decision']}</div>
        <div><b>Phương án:</b> {res['method']} &nbsp;|&nbsp; <b>Số lô đọc được:</b>
        {html.escape(res['lot_read'] or '—')} &nbsp;|&nbsp; <b>Điểm:</b> {res['score']}</div>
        <div><b>Lý do:</b> {html.escape(res['reason'])}</div></div>""",
        unsafe_allow_html=True,
    )
    row = res["matched_recall"]
    if res["decision"] == RECALLED and row:
        st.error("Sản phẩm thuộc lô bị thu hồi — KHÔNG sử dụng, liên hệ nơi bán để được đổi trả.")
        if row.get("nguon") == "gia_lap":
            st.warning("Dòng này thuộc danh sách GIẢ LẬP (chỉ để kiểm thử), không phải thông báo thu hồi thật.")
        info = {k: row.get(k, "") for k in ["ma_van_ban", "ngay", "ten_san_pham", "nhan_hieu", "so_lo", "hsd", "ly_do"]}
        st.table(pd.DataFrame(info.items(), columns=["Thông tin", "Giá trị"]).set_index("Thông tin"))
        if row.get("link_goc"):
            st.markdown(f"📄 [Văn bản thu hồi gốc]({row['link_goc']})")
        else:
            st.caption("Chưa có link văn bản gốc cho dòng này.")
    elif res["decision"] == UNSURE:
        st.info("Chưa đủ chắc chắn. Hãy chụp lại (đủ sáng, chụp thẳng, cận vùng in số lô) "
                "hoặc nhập tay số lô ở ô bên trên rồi bấm **Kiểm tra lại**.")


# ---------------- Sidebar ----------------
SOURCES = {"Thật": "real", "Giả lập": "sim", "Cả hai": "both"}
DESC = {"A": "chỉ khớp tên (baseline)", "B": "tên + số lô chính xác", "C": "tên + số lô chuẩn hóa (khuyên dùng)"}
with st.sidebar:
    st.header("⚙️ Cấu hình")
    source = SOURCES[st.radio("Nguồn danh sách thu hồi", list(SOURCES), index=0)]
    method = st.selectbox("Phương án đối chiếu", list(METHODS), index=2,
                          format_func=lambda m: f"{METHODS[m]} — {DESC[m]}")
    conf_thr = st.slider("Ngưỡng OCR confidence (phương án C)", 0.0, 1.0, 0.6, 0.05)
    use_pre = st.checkbox("Tiền xử lý ảnh (xám + CLAHE + làm nét)", value=False,
                          help="Bật khi ảnh mờ hoặc số lô in chìm/dập nổi")
    compare = st.checkbox("So sánh cả 3 phương án", value=False)

recalls = load_recalls(source)
st.title("🔎 Kiểm tra thực phẩm có thuộc lô bị thu hồi")
tab_check, tab_list, tab_eval = st.tabs(["📷 Kiểm tra", "📋 Danh sách thu hồi", "📊 Đánh giá"])

# ---------------- Tab 1: Kiểm tra ----------------
with tab_check:
    up = st.file_uploader("Tải ảnh bao bì (nên thấy rõ tên sản phẩm và số lô)",
                          type=["jpg", "jpeg", "png", "webp", "bmp"])
    cam = st.camera_input("Chụp ảnh bao bì") if st.toggle("Dùng camera") else None
    file = cam or up
    if file is None:
        st.info("Tải lên hoặc chụp ảnh bao bì để bắt đầu.")
    else:
        data = file.getvalue()
        img = load_image(io.BytesIO(data))
        items = cached_ocr(data, use_pre)
        ex = extract_fields(items, recalls)
        top_lot = ex.lots[0] if ex.lots else None

        c1, c2 = st.columns(2)
        c1.image(img, caption="Ảnh gốc")
        c2.image(draw_boxes(img, items, set(top_lot.box_ids) if top_lot else set()),
                 caption="Vùng chữ OCR (đỏ = vùng số lô)")
        with st.expander(f"Text OCR thô ({len(items)} vùng)"):
            st.dataframe(pd.DataFrame([(t, round(c, 3)) for t, c, _ in items], columns=["text", "confidence"]),
                         hide_index=True)
            if ex.lots:
                st.write("Ứng viên số lô:", [f"{c.text} ({c.source}, conf {c.conf:.2f})" for c in ex.lots])

        # Cho phép sửa tay; key gắn với ảnh + cấu hình để reset khi đổi ảnh
        key = f"{hashlib.md5(data).hexdigest()[:10]}_{use_pre}_{source}"
        lot_default = top_lot.text if top_lot else ""
        with st.form(f"form_{key}"):
            st.markdown("**Thông tin trích xuất** (sửa tay nếu sai rồi bấm *Kiểm tra lại*)")
            f1, f2, f3 = st.columns(3)
            name_in = f1.text_input("Tên sản phẩm", ex.name, help="Để trống = dùng toàn bộ text OCR")
            lot_in = f2.text_input("Số lô", lot_default).strip()
            hsd_in = f3.text_input("HSD", ex.hsd or "")
            st.form_submit_button("🔁 Kiểm tra lại")

        # Số lô không sửa -> dùng mọi ứng viên OCR (kèm confidence); đã sửa -> tin tuyệt đối số nhập tay
        if lot_in == lot_default:
            lots = ex.lots
        else:
            lots = [LotCandidate(lot_in, 1.0, (), "manual")] if lot_in else []
        name_text = name_in.strip() or ex.full_text

        results = {m: match(m, name_text, lots, recalls, conf_thr=conf_thr) for m in METHODS}
        st.subheader("Kết quả")
        render_card(results[method])
        if compare:
            st.markdown("**So sánh 3 phương án trên cùng ảnh**")
            st.dataframe(pd.DataFrame({
                METHODS[m]: {"Kết luận": r["decision"], "Số lô đọc": r["lot_read"],
                             "Điểm": r["score"], "Lý do": r["reason"]}
                for m, r in results.items()
            }))

# ---------------- Tab 2: Danh sách ----------------
with tab_list:
    q = st.text_input("Tìm kiếm (tên, nhãn hiệu, số lô...)", placeholder="vd: a2, 2210269454")
    df = recalls
    if q.strip():
        nq = normalize_text(q)
        df = df[df.apply(lambda r: nq in normalize_text(" ".join(r.astype(str))), axis=1)]
    st.caption(f"{len(df)} / {len(recalls)} dòng")
    st.dataframe(df, hide_index=True, column_config={"link_goc": st.column_config.LinkColumn("link_goc")})

# ---------------- Tab 3: Đánh giá ----------------
with tab_eval:
    candidates = [p for p in ["data/labels.csv", "data/labels_demo.csv"] if (ROOT / p).exists()]
    if not (ROOT / "data/labels.csv").exists():
        st.warning("Chưa có **data/labels.csv**.")
        st.markdown("""
**Cách tạo bộ đánh giá:**
1. Chép ảnh vào `data/images/` (có thể chia thư mục con).
2. Tạo `data/labels.csv` với các cột:
   `file_anh,ten_sp,so_lo_that,dieu_kien_anh,co_bi_thu_hoi`
   - `file_anh`: đường dẫn tương đối trong `data/images/`, vd `a2_lo1_mo.jpg`
   - `dieu_kien_anh`: `ro` | `mo` | `in_chim` | `nghieng`
   - `co_bi_thu_hoi`: `1` nếu lô đó nằm trong danh sách thu hồi, ngược lại `0`
3. Quay lại tab này và bấm **Chạy đánh giá** (hoặc `python evaluate.py --labels data/labels.csv --recalls both`).

Muốn thử ngay: `python make_demo_data.py` để sinh bộ ảnh tổng hợp `data/labels_demo.csv`.
""")
    if candidates:
        labels_path = st.selectbox("Bộ nhãn", candidates)
        st.caption(f"Dùng nguồn danh sách '{source}', ngưỡng conf {conf_thr}, tiền xử lý = {use_pre} (đổi ở sidebar). "
                   "Bộ demo cần nguồn 'Cả hai'.")
        if st.button("▶️ Chạy đánh giá", type="primary"):
            labels = ev.load_labels(ROOT / labels_path)
            bar = st.progress(0.0)
            metrics, per_image = ev.evaluate(
                labels, recalls, ROOT / "data/images", conf_thr, use_pre, cached_reader(),
                progress=lambda i, n, f: bar.progress(i / max(n, 1), text=f"{i}/{n} {f}"))
            ev.save_results(metrics, per_image, ROOT / "results" / Path(labels_path).stem)
            st.session_state["eval"] = (metrics, per_image)
        if "eval" in st.session_state:
            metrics, per_image = st.session_state["eval"]
            if metrics.empty:
                st.error("Không có ảnh nào được đánh giá (kiểm tra đường dẫn file_anh).")
            else:
                st.markdown("**Kết quả theo phương án × điều kiện ảnh** (\"chưa chắc\" tính riêng)")
                st.dataframe(metrics, hide_index=True)
                overall = metrics[metrics["dieu_kien_anh"] == "tat_ca"].set_index("phuong_an")
                st.markdown("**FN (lô thu hồi bị bỏ sót) và FP (gắn nhầm) theo phương án**")
                st.bar_chart(overall[["FN", "FP"]], stack=False)
                with st.expander("Chi tiết từng ảnh"):
                    st.dataframe(per_image, hide_index=True)
                st.caption(f"Đã lưu kết quả, hình (ketqua_fn_fp.png, thongke_dieukien.png) và bảng LaTeX "
                           f"vào results/{Path(labels_path).stem}/")

st.divider()
st.caption("⚠️ Danh sách giả lập chỉ dùng kiểm thử, không phải thông báo thu hồi thật. "
           "Kết quả chỉ mang tính tham khảo — hãy đối chiếu với thông báo chính thức của Cục An toàn thực phẩm.")
