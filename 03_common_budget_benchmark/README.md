# 03 – So sánh 6 mô hình với ngân sách thử nghiệm thống nhất

**Báo cáo:** mục 5.6, Bảng 5.6 (kết quả holdout); DM-HAC + Holm: 18/90 phép còn ý nghĩa (đã kiểm: `p_holm_global < 0,05` ở 18 dòng). Bảng 5.7 (lát sự kiện) do **06** tính từ dự báo của bước này.
**Script:** `run_fair_benchmark.py` (import lõi từ `src/core`).

## Cách hoạt động
- 6 mô hình: Persistence, XGBoost WTI-only, XGBoost full, NARX, ANN, LSTM.
- Mỗi mô hình học được: **đúng 3 cấu hình ứng viên × 2 expanding fold** mỗi horizon, cùng ranh giới fold, tiêu chí chọn = RMSE validation trung bình của ΔP; holdout không tham gia tuning (ghi trong `run_manifest.json`).
- “Công bằng theo số lượt thử và số fold”, không công bằng tuyệt đối theo thời gian tính toán hay số tham số.
- DM-HAC với hiệu chỉnh Holm trên 90 phép (15 cặp × 2 loss × 3 horizon); khoảng dự báo conformal.

## Kết quả chính (Bảng 5.6, h = 1 / 5 / 20, RMSE)
Persistence 3,2437 / 5,2668 / 8,4899 · **ANN 3,2316 / 5,2352 / 8,2123** (RMSE thấp nhất cả 3 horizon) · LSTM có MAE thấp nhất ở h = 1, 5.

## Chạy (cần torch)
```powershell
python experiments\03_common_budget_benchmark\run_fair_benchmark.py --quick-test --horizon 1 --output experiments\03_common_budget_benchmark\smoke_new
python experiments\03_common_budget_benchmark\run_fair_benchmark.py
```

## ⚠ Bản nào là bản chuẩn
- `results/` = lần chạy **rerun** → khớp báo cáo, và là đầu vào của 06 (`all_models_test_predictions.csv`).
- `results_archive/full_run_1/` = lần chạy trước. Hàng XGBoost khác (vd. WTI-only h=1: MAE 1,6210 thay vì 1,6179); NARX/ANN/LSTM giống hệt. `summary_results_VI.md` **mô tả lần chạy này**, không phải bản chuẩn.
