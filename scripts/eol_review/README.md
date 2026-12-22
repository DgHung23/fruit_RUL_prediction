# Công cụ rà ảnh để gán EOL

Dùng để tìm thời điểm EOL theo tiêu chí "vết thối đen ≥ 3 mm đầu tiên thấy được, lớn dần ở các ảnh sau" trên ảnh RGB gốc.
Đặt `RAW_SESSION` trỏ tới thư mục phiên gốc (có `manifest.csv`, `rgb/`). Toạ độ khung `BOX` trong `sheet.py` là của phiên MANGO_01 (ảnh 1920x1080, M1 trái trên ... M6 phải dưới).

- `sheet.py FRUIT T0 T1 STEP_H OUT [W] [COLS]`: lưới ảnh một quả theo thời gian, có thước 3 mm.
- `zoom.py X0,Y0,X1,Y1 T0 T1 STEP_H OUT [SCALE]`: phóng to một vùng (vết thối) theo thời gian.
- `lesion.py`: đo diện tích vùng tối lớn nhất trên mỗi quả mỗi 30 phút (gợi ý, cần xác nhận bằng mắt).
- `evidence.py`: ghép ảnh căn cứ (trước EOL, EOL đề xuất, +24 h) cho từng quả.
