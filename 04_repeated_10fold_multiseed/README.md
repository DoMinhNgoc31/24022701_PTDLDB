# 04 – Độ ổn định: 10 khối thời gian × 5 seed

**Báo cáo:** mục 5.7 (Bảng 5.8 – 5.11, Hình 5.4).
**Script:** `run_repeated_10fold_multiseed.py` (import lõi từ `src/core`), `verify_run.py`, `finalize_report.py`.

## Cách hoạt động
- Vùng phát triển = toàn bộ giai đoạn **trước 16/03/2020**; nửa đầu làm cửa sổ train ban đầu, nửa sau chia **10 khối validation liên tiếp**, cửa sổ train mở rộng dần. Không xáo trộn.
- Nhãn train phải “trưởng thành” trước forecast origin đầu của khối validation (gap 1 / 5 / 20 phiên) → không rò rỉ nhãn.
- 5 seed (7, 21, 42, 73, 101) × 3 horizon × 10 fold × 6 mô hình = 900 dòng fold; 150.480 dự báo OOF. Siêu tham số **cố định trước**, không tuning trên fold.
- DM-HAC (Bartlett + hiệu chỉnh HLN; lag 7 / 7 / 19) trên loss đã lấy trung bình qua seed, Holm trên 90 phép. 10 fold **không** độc lập → không dùng t-test.
- Là kiểm tra bổ sung trên vùng phát triển; **không thay thế** holdout cuối và không gộp số học với 03.

## Chạy (cần torch)
```powershell
.\experiments\04_repeated_10fold_multiseed\run_smoke_test.ps1
.\experiments\04_repeated_10fold_multiseed\run_full_experiment.ps1
python experiments\04_repeated_10fold_multiseed\verify_run.py            # kiểm tra cấu trúc results/
```
Hai file `.ps1` đã viết lại cho bố cục mới và ghi vào `results_rerun/` (đầy đủ) và `results_smoke_rerun/` (thử nhanh), không ghi đè `results/`.

## Kết quả chính
Bảng 5.9 nằm ở `results/repeated_10fold_multiseed_summary.csv`: XGBoost all-features thấp nhất ở h = 1, 5 nhưng không vượt Persistence có ý nghĩa sau Holm; Persistence tốt nhất ở h = 20. Còn `dm_hac_*.csv` (kiểm định), `seed_stability_summary.csv`, `fold_dispersion_summary.csv`, `REPORT_VI.md`.

`HUONG_DAN_VAN_DAP.md` là tài liệu giải thích để vấn đáp.
