# 02 – So sánh mô hình nơ-ron (NARX, ANN, LSTM)

**Báo cáo:** không có mục riêng; là bước tiền thân của so sánh ngân sách thống nhất (5.6 → xem 03). Số liệu Persistence/XGBoost ở đây là của 01.

## Cách hoạt động
- Chạy thêm 3 mô hình trên **đúng** forecast origin, tập calibration, holdout và bộ chỉ số của 01, cùng mục tiêu ΔP:
  - `NARX_MLP_exogenous`: 4 giá WTI gần nhất + 34 biến ngoại sinh as-of.
  - `ANN_WTI_4lags`: MLP chỉ 4 lag WTI.
  - `LSTM_WTI_20step`: LSTM đơn biến, chuỗi 20 phiên.
- Median-imputer, scaler, chuẩn hóa LSTM đều fit **chỉ trên tập train của từng fold**.
- Đọc `metrics_all_experiments.csv` và `test_predictions_all_horizons.csv` của `01/results` làm tham chiếu.

## Giới hạn (do chính gói này ghi nhận)
Neural dùng 2 expanding fold × 2 cấu hình, còn XGBoost của 01 dùng 10 fold × 8 cấu hình → **ngân sách tuning không đồng nhất**. Đó là lý do có 03. Ví dụ NARX h=5 có RMSE 16,67 ở đây.

## Chạy (cần torch)
```powershell
python experiments\02_neural_comparison\run_neural_comparison.py --horizon 1
python experiments\02_neural_comparison\run_neural_comparison.py --horizon 5
python experiments\02_neural_comparison\run_neural_comparison.py --horizon 20
```

## Kết quả
- `results/`: bản gốc (có `summary_results_vi.md`). `results_archive/rerun/`: lần chạy lại, **cùng số liệu**, chỉ khác thứ tự dòng.
- `metrics_all_models.csv` (ghép 01 + neural), `all_models_diebold_mariano.csv`, `neural_conformal_results.csv`, `neural_tuning_cv.csv`.
