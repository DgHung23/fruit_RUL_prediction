# fruit-rul: dự đoán thời gian sống còn lại (RUL) của trái cây

Dự án dự đoán RUL (remaining useful life) của trái cây từ ảnh RGB chụp từ trên xuống, ảnh nhiệt và dữ liệu nhiệt độ, độ ẩm môi trường. Loại quả đầu tiên là xoài; cấu trúc dự án được làm sẵn để thêm cà chua và các loại khác chỉ bằng file cấu hình.

- Báo cáo dữ liệu và pipeline: [reports/01_bao_cao_du_lieu_va_pipeline.md](reports/01_bao_cao_du_lieu_va_pipeline.md)
- Kế hoạch nghiên cứu, cách gán nhãn EOL: [reports/02_ke_hoach_nghien_cuu.md](reports/02_ke_hoach_nghien_cuu.md)
- Tài liệu dẫn chứng cho từng bước tiền xử lý và bản nháp methodology (tiếng Anh): [reports/03_tai_lieu_va_methodology.md](reports/03_tai_lieu_va_methodology.md)

## Cấu trúc thư mục

```
fruit-rul/
├── configs/
│   ├── base.yaml                 # tham số chung (phân đoạn, chuẩn hóa màu, QC, ảnh nhiệt, môi trường, chia tập)
│   ├── fruits/<loại>.yaml        # ghi đè theo loại quả: số quả/khay, ngưỡng "vàng", tiêu chí EOL
│   └── sessions/<session>.yaml   # theo từng đợt: bố trí lưới, bảng ID quả, metadata còn thiếu
├── data/
│   ├── sessions.csv              # sổ đăng ký các phiên thu (loại quả, đợt, đường dẫn, trạng thái)
│   ├── raw/<loại>/<session>/     # dữ liệu gốc, giữ nguyên cấu trúc phần mềm chụp, KHÔNG sửa
│   ├── raw/<loại>/firmness/      # độ cứng đo tay: ảnh tờ giấy gốc + CSV số hóa (dạng dài), KHÔNG sửa
│   ├── interim/<loại>/<session>/ # QC từng frame, ảnh overlay, căn chỉnh ảnh nhiệt, môi trường 5 phút
│   ├── processed/<loại>/<session>/ # features.csv (1 dòng / quả / thời điểm) + crops/<ID quả>/*.png
│   │                             # + firmness_long/by_measurement/trends/mapping_check.csv
│   ├── processed/dataset.csv     # gộp mọi phiên + RUL + fold (do build_dataset.py tạo)
│   └── labels/eol.csv            # nhãn EOL do người gán (đang trống)
├── src/fruit_rul/
│   ├── config.py                 # nạp cấu hình 3 tầng base -> fruit -> session
│   ├── io/session.py             # đọc session.json, manifest, env, ảnh nhiệt
│   ├── preprocess/
│   │   ├── segmentation.py       # tách quả: Lab chroma + Otsu + morphology
│   │   ├── identity.py           # gán ID theo lưới, phát hiện sự kiện cầm/xoay quả
│   │   ├── color.py              # chuẩn hóa màu bằng giấy trắng (cả phiên hoặc từng frame)
│   │   ├── quality.py            # độ nét, phơi sáng, đếm quả, diện tích bất thường
│   │   ├── crop.py               # cắt quả 256x256, xoay trục chính, xóa nền
│   │   └── thermal.py            # tách quả trên ảnh nhiệt, căn RGB->nhiệt, thống kê ROI
│   ├── features/
│   │   ├── image_features.py     # màu (L*a*b*, hue, tỉ lệ vàng), vết đốm, hình dạng, texture GLCM
│   │   └── env_features.py       # làm sạch, resample, VPD, trung bình trượt, độ-giờ tích lũy
│   ├── labels/eol.py             # EOL -> RUL, xử lý quả chưa tới EOL (bị kiểm duyệt)
│   ├── measurements/firmness.py  # độ cứng đo tay: kiểm tra, đổi mã giấy -> ID ảnh, ghép frame/môi trường, xu hướng
│   ├── data/split.py             # chia tập theo quả / theo đợt, kiểm tra rò rỉ
│   └── pipeline.py               # ghép các bước cho một phiên
├── scripts/
│   ├── run_preprocess.py         # chạy pipeline cho một phiên (--workers N để chạy song song)
│   ├── qc_handling.py            # rà mọi ảnh RGB: frame bị tác động lúc đo độ cứng, quả chạm/ra khỏi khung
│   ├── process_firmness.py       # xử lý độ cứng của một phiên + hình 06, 07
│   ├── build_dataset.py          # gộp đặc trưng + nhãn (+ độ cứng gần nhất trước mỗi frame) -> dataset.csv có fold
│   └── make_report_figures.py    # vẽ hình cho báo cáo
├── notebooks/01_kham_pha_phien.ipynb
├── tests/test_pipeline.py        # 13 test trên ảnh tổng hợp
├── tests/test_firmness.py        # 9 test cho bước độ cứng (dữ liệu tổng hợp + kiểm tra file thật)
├── reports/                      # báo cáo + hình
├── models/, experiments/         # để dành cho giai đoạn huấn luyện
└── pyproject.toml
```

## Cài đặt và chạy

```bash
pip install -e ".[dev]"          # numpy, pandas, opencv-python-headless, scikit-image, scikit-learn, pyyaml, matplotlib
python scripts/run_preprocess.py --session 20261208_181219_MANGO_01 --workers 4
python scripts/qc_handling.py --session 20261208_181219_MANGO_01 --workers 4
python scripts/process_firmness.py --session 20261208_181219_MANGO_01
python scripts/build_dataset.py
python scripts/make_report_figures.py --session 20261208_181219_MANGO_01
pytest
```

Đã chạy trên toàn bộ phiên ngày 15/12: 1957 lần chụp (08/12 18:15 đến 15/12 13:15, +07), 11 742 dòng đặc trưng. Gói zip **không kèm ảnh gốc** (`rgb/`, `thermal/`, khoảng 480 MB, vẫn trên Google Drive), crop 256×256 (450 MB) và ảnh overlay (270 MB) vì quá nặng; crop và overlay tạo lại được bằng `run_preprocess.py`; để chạy lại, tải thư mục phiên về `data/raw/mango/20261208_181219_MANGO_01/` (giữ nguyên `rgb/<ngày>/`, `thermal/<ngày>/`) rồi chạy các lệnh trên. Pipeline tự bỏ qua frame chưa có file.

`dataset.csv` có thêm `qc_handling` (ok / border / moved / transient, từ `qc_handling.py`) và `qc_exclude_suggest` = 1 ở frame quả vừa bị cầm, xoay hoặc dịch chỗ. Pipeline **không xóa** frame nào; bộ huấn luyện tự quyết dựa vào hai cột này.

## Thêm một loại quả mới

1. Thêm `configs/fruits/<loại>.yaml` (số quả mỗi khay, ngưỡng hue "chín", tiêu chí EOL).
2. Thêm `configs/sessions/<session>.yaml` (bố trí lưới và bảng ID quả).
3. Đặt dữ liệu vào `data/raw/<loại>/<session>/` và thêm một dòng vào `data/sessions.csv`.
4. Chạy `run_preprocess.py`, xem `data/interim/.../overlays/` để kiểm tra phân đoạn.
5. Nếu có đo độ cứng: khai báo `firmness.sides/regions` trong file loại quả, ghi số đo vào `data/raw/<loại>/firmness/*.csv` (cùng cột như file xoài), thêm `firmness.files`, `sheet_grid`, `id_map` vào file phiên, rồi chạy `process_firmness.py`.

Quả đỏ, cam hay tím đều có chroma cao hơn nhiều so với giấy trắng, nên cách tách bằng Lab chroma vẫn dùng được; chỉ cần chỉnh `features.yellow_hue_max_deg` hoặc thêm đặc trưng màu riêng cho loại quả đó.

## Gán nhãn EOL (khi quay xong)

Điền `data/labels/eol.csv`, mỗi quả một dòng:

```
session_id,fruit_id,eol_time,criterion,annotator,confidence,notes
20261208_181219_MANGO_01,M5,2026-12-16T09:00:00+07:00,visual_decay_10pct,dghung,high,"vết thối lan từ vết xước"
```

Quả chưa tới EOL khi dừng quay thì để trống (không ghi dòng): `build_dataset.py` đánh dấu là bị kiểm duyệt (`event_observed=False`) và lưu `rul_lower_bound`, không gán RUL = 0. Cột `rul_pw` = min(rul, `labels.rul_cap_h`) là nhãn tuyến tính từng khúc (mặc định không chặn). Đặc trưng thêm ngày 14/12: `spot_count`, `spot_density_per_10kpx`, `glcm_entropy`, `env_mkt_c`; chuẩn hóa theo fold train dùng `fruit_rul.data.split.standardize_by_fold`.

### Nhiều phiên bản nhãn EOL

Có thể giữ nhiều bộ nhãn trong `data/labels/` (cùng cột như `eol.csv`, thêm `window_start`, `window_end`, `censor_time`) và chạy benchmark với bộ nào cũng được, không cần dựng lại dataset: đặt biến môi trường `RUL_ALT_LABELS=<đường dẫn csv>` (cho `run_benchmark.py`, `run_cnn.py`, ...) hoặc `RUL_LABELS=<đường dẫn csv>` (cho `run_avo.py`). Công cụ rà ảnh để tìm thời điểm vết thối đầu tiên nằm trong `scripts/eol_review/`.

Khi một quả bị kiểm duyệt sống lâu hơn hẳn mọi quả đã hỏng, cận dưới của nó có thể kéo mọi dự đoán lên. Đặt `RUL_LB_CAP=1` để mỗi fold chỉ dùng cận dưới đó tới tuổi thọ dài nhất của các quả train đã hỏng (`cap_censored_lb` trong `fruit_rul/benchmark/features.py`; áp dụng cho `run_benchmark.py` và `run_cnn.py`).

## Mô hình chuỗi theo kiểu ResNet18 + Mamba/GRU

`scripts/build_hourly_resnet.py` chọn một ảnh mỗi giờ cho mỗi quả và trích embedding ResNet18 ImageNet đóng băng (cần file trọng số `resnet18-f37072fd.pth` của torchvision). `scripts/run_avo.py` dựng cửa sổ 96 giờ, ghép embedding ảnh với nhiệt độ, độ ẩm và độ cứng gần nhất, rồi huấn luyện GRU hoặc Mamba (selective state-space, viết bằng PyTorch thuần, không cần `mamba-ssm`) với early, late hoặc bottleneck fusion, đánh giá leave-one-fruit-out. Kết quả hiện còn sơ bộ (6 quả, một đợt).
