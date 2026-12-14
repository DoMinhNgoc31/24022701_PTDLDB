# 00 – Pipeline ban đầu

**Báo cáo:** mục 5.4, dòng “Thử nghiệm ban đầu” (xác nhận quy trình kỹ thuật, không thay thế kết quả giao thức cuối).

## Cách hoạt động
- `run_experiments.py` (594 dòng): Persistence (E1), XGBoost chỉ dùng lag (E2), XGBoost toàn bộ đặc trưng (E3); tìm siêu tham số ngẫu nhiên + `TimeSeriesSplit`; SHAP ổn định theo seed; khoảng dự báo conformal.
- Đây là phiên bản **đầu tiên**, trước khi chuyển sang dự báo ΔP và sửa ranh giới forecast origin (xem 01).

## Chạy
```powershell
python experiments\00_initial_pipeline\run_experiments.py --horizons 1 --n-iter 1 --cv-splits 2 --skip-shap
```
Không truyền `--input` thì script dùng `data/raw/dataset.xlsx` (đã vá; bản gốc tìm `dataused.xlsx`).

## Lưu ý quan trọng
- `data/raw/dataused.xlsx` (dữ liệu chuẩn hóa của bài báo gốc) **không có cột ngày** → script không ghép theo ngày được. Lần chạy hỏng được giữ ở `results_archive/failed_quick_run_dataused/` (audit: `Sheet1`, 2 dòng, ngày 1970-01-01).
- `smoke_test/` chạy trên `smoke_test/smoke_data.xlsx`, dữ liệu **giả lập** – không phải kết quả nghiên cứu.
- Gói này không có kết quả trên dữ liệu thật; kết quả thật bắt đầu từ 01.
