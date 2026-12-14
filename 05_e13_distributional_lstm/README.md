# 05 – E13: LSTM phân phối Student-t

**Báo cáo:** mục 5.9 – 5.10 (Bảng 5.12 CRPS/NLL/DA, 5.13 CRPS + pinball, 5.14 coverage).
**Script:** `run_e13_distributional_lstm.py`. Giao thức chung của E13/E14: `docs/original_docs/05_06_e13_e14/PROTOCOL_E13_E14.md`.

## Cách hoạt động
- LSTM xuất 3 tham số Student-t (μ, σ, ν), tối ưu bằng **negative log-likelihood**; mục tiêu ΔP; h = 1, 5, 20; holdout 16/03/2020; chuỗi đầu vào 30 phiên.
- Hai cấu hình: **WTI-State** (15 đặc trưng) và **Multifactor** (38 = 15 WTI + 23 ngoại sinh).
- Chỉ số: MAE/RMSE/R² trên giá khôi phục, NLL, **CRPS xấp xỉ** (tích phân pinball lưới 0,005–0,995), pinball q05/q50/q95, Directional Accuracy.
- Khoảng 90%: thô, split-conformal, và **rolling-prequential conformal** (cửa sổ 126; residual chỉ vào hàng đợi khi target đã trưởng thành).
- Là bản thích nghi của Sendi và cs. (2026), không phải tái lập đầy đủ (thiếu chuỗi ETS/AI/SPKS).

## Chạy (cần torch)
```powershell
python experiments\05_e13_distributional_lstm\run_e13_distributional_lstm.py --quick-test --output experiments\05_e13_distributional_lstm\smoke_new
python experiments\05_e13_distributional_lstm\run_e13_distributional_lstm.py --horizons 1,5,20 --epochs 250 --hidden 64 --seed 42
```

## Kết quả
- `results/` = v4.1 full (khớp Bảng 5.12, vd. WTI-State h=1: MAE 1,6478, NLL 2,0605). Gồm `e13_distributional_metrics.csv`, `e13_distributional_predictions.csv`, `e13_training_history.csv`, `e13_forecast_h*.png`, `e13_run_manifest.json`.
- `results_archive/v4_reference/` = lần chạy V4 trước khi thêm CRPS/pinball/rolling-conformal (đọc, không dùng).
