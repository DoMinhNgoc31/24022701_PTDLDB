# 06 – E14: chế độ thị trường, quá trình ngẫu nhiên, GARCH, VaR

**Báo cáo:** mục 5.6.1 (Bảng 5.7) và 5.11 (Bảng 5.15 – 5.20, Hình 5.8 – 5.11).
**Script:** `run_e14_regime_stochastic.py` – không cần torch, cần `arch` và `statsmodels`.

## Cách hoạt động
- **4 cửa sổ sự kiện:** Financial Crisis, Oil Price Collapse 2014–16, COVID-19, Nga–Ukraine. Ở h = 20 chỉ có 7–20 forecast origin mỗi sự kiện → kết quả dài hạn chỉ mang tính khám phá.
- **Persistence vs GBM vs FBM:** GBM chỉ dùng miền giá dương; FBM cộng tính xử lý được giá âm; **Brownian Bridge chỉ hồi cứu** (điều kiện theo endpoint tương lai) nên không xếp vào dự báo thời gian thực.
- **Moving Block Bootstrap** cho chênh lệch MAE/MSE/RMSE (block 5, 10, 20; 300 lần). 
- **Long-memory:** Hurst R/S, DFA, GPH; kiểm định **Lo modified R/S** với bootstrap tham số dưới null AR(1) (500 lần).
- **Rolling AR(1)-GARCH(1,1)-Student-t** một bước, refit mỗi 10 origin; QLIKE, MSE proxy; **VaR** 1%/5% đuôi trái + kiểm định nhị thức.
- Đọc `03/results/all_models_test_predictions.csv`, cắt theo cửa sổ COVID-19 / Nga–Ukraine → `e14_common_budget_event_metrics.csv` = **Bảng 5.7** của báo cáo (vd. COVID-19 h=1: ANN RMSE 6,331).

## Chạy
```powershell
python experiments\06_e14_regime_stochastic\run_e14_regime_stochastic.py --quick-test --output experiments\06_e14_regime_stochastic\smoke_new
python experiments\06_e14_regime_stochastic\run_e14_regime_stochastic.py --n-sims 1000 --bootstrap-reps 300 --lo-null-reps 500 --garch-refit-step 10 --seed 42
```
Nếu GARCH lỗi, xem `e14_garch_rolling_status.csv`; chỉ khẳng định GARCH đã chạy khi `status = ok`.

## Kết quả
- `results/` = v4.1 full “fixed” (có rolling GARCH, MBB, Lo bootstrap): `e14_event_metrics.csv`, `e14_mbb_pairwise_model_differences.csv`, `e14_hurst_garch_diagnostics.csv`, `e14_garch_rolling_*.csv`, `e14_brownian_bridge_retrospective.csv`, `e14_*_h1.png`.
- `results_archive/v4_reference/` = V4 cũ, chưa có các phần mới.
