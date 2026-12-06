# Recall Checker — Chụp bao bì để kiểm tra thực phẩm có thuộc lô bị thu hồi

HUIT Data Science Challenge 2026. Người dùng tải lên hoặc chụp ảnh bao bì. App dùng EasyOCR (chạy offline) để đọc
tên sản phẩm, số lô và HSD, rồi đối chiếu với danh sách thu hồi và trả về một trong ba kết luận:
**THUỘC LÔ THU HỒI** / **KHÔNG THUỘC** / **CHƯA CHẮC**. Khi chưa chắc, app yêu cầu chụp lại hoặc nhập tay số lô.

## Cài đặt

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

Nên dùng **Python 3.11 hoặc 3.12**. Nếu `pip install` báo lỗi khi cài `torch`, hãy đổi sang một trong hai phiên bản này.

Lần chạy OCR đầu tiên, EasyOCR tải model (khoảng 100 MB) về `~/.EasyOCR/`, nên máy cần có mạng ở lần này.
Từ lần sau app chạy offline hoàn toàn và không gọi API ngoài nào.

## Chạy

```bash
streamlit run app.py                                   # mở http://localhost:8501
pytest                                                 # unit test
python scripts/check_labels.py                         # kiểm tra data/labels.csv trước khi đánh giá
python evaluate.py --labels data/labels.csv --recalls both
python make_demo_data.py                               # (tùy chọn) sinh 24 ảnh tổng hợp + data/labels_demo.csv
```

`evaluate.py` ghi kết quả vào `results/<tên file nhãn>/` (ví dụ `results/labels/`):

| File | Dùng cho báo cáo |
|---|---|
| `metrics.csv`, `metrics_by_condition.csv` | Bảng phương án × điều kiện ảnh (TP, FN, FP, TN, chưa chắc, recall, precision) |
| `ketqua_table.tex` | Bảng LaTeX, dán thẳng vào báo cáo (cần `\usepackage{multirow}`) |
| `ketqua_fn_fp.png` | Biểu đồ FN / FP / chưa chắc theo phương án |
| `thongke_dieukien.png` | Biểu đồ số ảnh theo điều kiện chụp |
| `ca_loi.csv` | Các ảnh có ít nhất 1 phương án sai, để chọn ví dụ phân tích lỗi |
| `per_image.csv` | Chi tiết từng ảnh × phương án |

Muốn vẽ lại hình mà không chạy lại OCR: `python -m src.report results/labels`.

Các tham số khác của `evaluate.py`: `--images-dir data/images`, `--conf 0.6`, `--preprocess`, `--out <thư mục>`.

## 3 phương án đối chiếu (`src/matcher.py`)

| Phương án | Cách làm | Ghi chú |
|---|---|---|
| A_name_only | Chỉ khớp tên hoặc nhãn hiệu (rapidfuzz `partial_ratio` ≥ 85) | Baseline. Cùng tên nhưng khác lô vẫn bị báo nhầm |
| B_exact | Khớp tên, và số lô OCR phải trùng **chính xác** (bỏ khoảng trắng, viết hoa) | OCR đọc sai 1 ký tự là bỏ sót |
| C_robust | Khớp tên, rồi chuẩn hóa các ký tự dễ nhầm (O/D→0, I/l/\|→1, S→5, B→8, Z→2, G→6) và tính khoảng cách Levenshtein | Khoảng cách 0 → thuộc; khoảng cách 1 hoặc conf < ngưỡng → chưa chắc; còn lại → không thuộc |

C có thêm một quy tắc: nếu không khớp được tên nhưng số lô trùng hoàn toàn với một lô thu hồi, kết luận là **CHƯA CHẮC**.

Trong `evaluate.py`, các ca "chưa chắc" được đếm riêng, không cộng vào TP, FP, FN hay TN.
Cột `chua_chac_lo_thu_hoi` cho biết có bao nhiêu lô thu hồi thật rơi vào nhóm "chưa chắc".

## Thêm dòng thu hồi

Thêm một dòng vào `data/recalls.csv` theo đúng các cột sau:

```
ma_van_ban,ngay,ten_san_pham,nhan_hieu,so_lo,hsd,ly_do,link_goc
```

- `so_lo` ghi đúng như in trên bao bì. Khi sản phẩm thu hồi nhiều lô, mỗi lô ghi một dòng.
- `nhan_hieu` nên là cụm từ ngắn, đặc trưng và có in trên bao bì (ví dụ `a2 Platinum`). App dùng cột này để khớp tên.
- `hsd` theo định dạng `YYYY-MM-DD`.
- Lưu file với mã hóa UTF-8.
- Dữ liệu giả lập để kiểm thử ghi vào `data/recalls_simulated.csv` (có thêm cột `nguon=gia_lap`), **không** ghi lẫn vào file thật.

## Thêm ảnh có nhãn để đánh giá

1. Chép ảnh chụp thật vào `data/images/real/` (định dạng .jpg/.png; ảnh HEIC của iPhone cần đổi sang .jpg).
2. Thêm một dòng cho mỗi ảnh vào `data/labels.csv`:

```
file_anh,ten_sp,so_lo_that,dieu_kien_anh,co_bi_thu_hoi
real/a2_lo1_mo.jpg,a2 Platinum,2210269454,mo,1
real/a2_lo_khac_ro.jpg,a2 Platinum,2210555123,ro,0
```

- `file_anh` là đường dẫn tương đối tính từ `data/images/`.
- `dieu_kien_anh` nhận một trong các giá trị `ro`, `mo`, `in_chim`, `nghieng`.
- `co_bi_thu_hoi` = 1 khi lô đó nằm trong danh sách thu hồi đang dùng để đánh giá.

3. Chạy `python scripts/check_labels.py` để bắt lỗi nhãn (thiếu ảnh, sai giá trị, `co_bi_thu_hoi=1` nhưng số lô không có trong danh sách thu hồi...).

Mỗi lô nên có ảnh ở cả 4 điều kiện. Cần có cả **hộp cùng tên nhưng khác lô** để thấy phương án A báo nhầm.

## Cấu trúc thư mục

```
app.py              Giao diện Streamlit (3 tab: Kiểm tra / Danh sách / Đánh giá)
evaluate.py         Đánh giá A/B/C, chạy được từ CLI
make_demo_data.py   Sinh ảnh tổng hợp để thử pipeline
src/ocr.py          EasyOCR + tiền xử lý (xám, CLAHE, làm nét) + vẽ bbox
src/extract.py      Regex tách số lô / HSD, khớp tên bằng rapidfuzz
src/normalize.py    Chuẩn hóa chuỗi, bảng ký tự dễ nhầm
src/matcher.py      3 phương án đối chiếu
src/recalls.py      Đọc danh sách thu hồi thật / giả lập
src/report.py       Xuất hình, bảng LaTeX, danh sách ca lỗi cho báo cáo
scripts/check_labels.py  Kiểm tra file nhãn
tests/              pytest
```

> ⚠️ Danh sách giả lập và ảnh trong `data/images/demo/` chỉ dùng để kiểm thử, không phải thông báo thu hồi thật.
