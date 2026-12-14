# 01 – Dự báo điểm V3.1 (ΔP), nested CV, tầm quan trọng của biến, SHAP, conformal

**Báo cáo:** mục 5.5 (Bảng 5.5: Persistence và XGBoost trên holdout đã hiệu chỉnh ranh giới) và mục 5.8 (SHAP).
**Script:** [`../../src/core/run_experiments.py`](../../src/core/run_experiments.py) – cũng là lõi dùng chung cho 02, 03, 04.

## Cách hoạt động
1. Đọc workbook 22 sheet, chuẩn hóa ngày, **căn chỉnh as-of** (mỗi biến ngoại sinh chỉ dùng giá trị đã có tại thời điểm dự báo) → 34 biến ngoại sinh.
2. Đặc trưng: 15 lịch sử WTI + 4 lịch + 34 ngoại sinh = **53**. Mục tiêu: ΔP(t,h) = P(t+h) − P(t); Persistence ⇔ ΔP̂ = 0.
3. **Nested expanding-window CV**: 4 fold ngoài đánh giá quy trình chọn mô hình, 3 fold trong chọn siêu tham số.
4. **Holdout từ 16/03/2020** (842 / 838 / 823 mẫu cho h = 1 / 5 / 20). Đây là bản đã sửa lỗi forecast origin ở đầu holdout.
5. So sánh Persistence, XGBoost WTI-only, XGBoost toàn bộ; kiểm định Diebold–Mariano (+ độ nhạy HAC); conformal 90%.
6. **Tầm quan trọng của biến theo hoán vị** (mới, chạy ngay trước SHAP) – xem mục dưới.
7. SHAP (toàn cục, theo nhóm, tương tác, các sai số lớn nhất) – chỉ cho h = 1.

## Tầm quan trọng của biến đầu vào theo hoán vị (trước SHAP)
Áp dụng phương pháp ở mục IV.C của Hamouda, Arfaoui & Naeem (2025), *The Energy Journal*.

- **Công thức (22)–(23) của bài báo:** `FI = MAE sau khi hoán vị / MAE gốc`, MAE tính trên ΔP của tập holdout.
  FI > 1: mô hình dựa vào biến đó; FI ≈ 1: không dựa; FI < 1: hoán vị tình cờ làm sai số giảm (nhiễu).
- **Từng biến:** hoán vị riêng từng biến. **Từng nhóm:** hoán vị đồng thời mọi cột của nhóm bằng *một* phép hoán vị hàng, để giữ tương quan trong nhóm.
  8 nhóm lấy từ `family_for_feature` (cùng nhóm với SHAP): Macroeconomic, Political_policy, Renewable_technology_patents (= “Technological” của bài báo),
  Renewable_energy, Environmental, cộng thêm WTI_history, Calendar, Other_energy_prices.
- **Lặp lại:** 100 lần hoán vị (`--perm-repeats`, tối đa 10 khi `--quick-test`); báo trung vị và khoảng 5–95% như Hình 5 của bài báo. Seed cố định.
- **Mô hình:** XGBoost toàn bộ 53 biến, cả 3 horizon (SHAP chỉ có h = 1). Tắt bằng `--skip-perm`.
- **Khác bài báo:** mô hình là XGBoost (không phải NARX); mục tiêu là ΔP (không phải mức giá chuẩn hóa); đánh giá trên holdout từ 16/03/2020;
  không có bước PCA. **Phương pháp trọng số Gevrey** (Hình 6 bài báo) chưa áp dụng vì cần trọng số của mạng nơ-ron, XGBoost không có.

| File mới (ghi vào thư mục kết quả) | Nội dung |
|---|---|
| `permutation_importance_groups.csv` | FI theo nhóm: trung vị, trung bình, q05, q95, độ lệch chuẩn, hạng |
| `permutation_importance_features.csv` | FI theo từng biến (53 × 3 horizon) |
| `permutation_importance_h1.png`, `_h5.png`, `_h20.png` | Hình kiểu Hình 5: nhóm (trái), 10 biến mạnh nhất (phải); đường đỏ FI = 1 |

### Kết quả mẫu
Lấy từ `results_archive/rerun_with_permutation_importance/` (⚠ mô hình chạy lại, **khác** mô hình của `results/`; xem `NOTE_VI.md`). FI trung vị theo nhóm:

| Nhóm | h = 1 | h = 5 | h = 20 |
|---|---:|---:|---:|
| Macroeconomic (10 biến) | **1,0190** | **1,0457** | 0,9960 |
| WTI_history (15) | 1,0092 | 1,0345 | 1,0041 |
| Other_energy_prices (`GP`, `coal`) | 1,0074 | 1,0155 | **1,1052** |
| Calendar (4) | 1,0010 | 1,0002 | 1,0001 |
| Political_policy (`GR`, `EPI`) | 1,0002 | 1,0001 | 1,0027 |
| Environmental (`TEMP`, `co2_per_capita`) | 1,0000 | 1,0000 | 0,9994 |
| Renewable_energy (10) | 1,0000 | 1,0000 | 1,0000 |
| Renewable_technology_patents (8) | 0,9999 | 0,9948 | 0,9987 |

FI dưới 1 (nhóm bằng sáng chế ở h = 5) nghĩa là hoán vị tình cờ làm sai số giảm, tức nhóm này chỉ đóng góp nhiễu.

- **Ảnh hưởng nhỏ:** ở h = 1, nhóm lớn nhất là 1,0190 (hoán vị cả nhóm vĩ mô làm MAE tăng ~1,9%) và biến đơn lớn nhất là 1,0214 (`GIPIO`); lớn nhất cả 3 horizon là 1,1069 (`coal` ở h = 20). Bài báo gốc có FI lên tới 2,25.
- **24/53 biến không được dùng** (FI = 1,0000 chính xác; danh sách dưới đây là của h = 1, số lượng cũng là 24 ở h = 5 và h = 20): toàn bộ 10 biến Renewable_energy (7 LCOE + 3 `AC_*`), 7 trong 8 biến bằng sáng chế (trừ `hydropower`), `TEMP`, `co2_per_capita`, `GR`, và `I`, `GOP`, `M2`, `EEPH`.
- **Biến đơn nổi bật:** `GIPIO` (1,0214) và `coal` (1,0078) ở h = 1; hai biến này cũng đứng top 2 của SHAP trên cùng mô hình. Hạng Spearman giữa FI và SHAP của 53 biến: ρ = 0,40; 6/10 biến trùng trong top 10.
- **Lịch sử WTI bị đánh giá thấp nếu chỉ xét từng biến:** cả nhóm 15 biến có FI = 1,0092, nhưng tổng (FI − 1) của từng biến đơn xấp xỉ −0,0007. Các biến WTI thay thế nhau, nên hoán vị một biến không đủ làm hỏng dự báo. Hãy đọc FI theo nhóm.
- **Không suy ra quan hệ nhân quả.** FI đo mức mô hình đã học dựa vào biến, không đo tác động thật của biến lên giá; hoán vị phá cấu trúc chuỗi thời gian và tạo tổ hợp phi thực tế với các biến tương quan.

## Chạy
```powershell
python src\core\run_experiments.py --check-only
python src\core\run_experiments.py --quick-test --skip-shap --output experiments\01_point_forecast_v31\smoke_new
python src\core\run_experiments.py                       # đầy đủ: hoán vị 100 lần + SHAP, ~2–3 phút CPU
python src\core\run_experiments.py --skip-perm            # bỏ hoán vị;  --perm-repeats 200 để lặp nhiều hơn
```

## File chính trong `results/`
| File | Nội dung |
|---|---|
| `metrics_all_experiments.csv` | MAE/RMSE/R² trên holdout (Bảng 5.5) |
| `nested_cv_*.csv` | Kết quả nested CV (tóm tắt, từng fold, tìm kiếm trong) |
| `diebold_mariano_tests.csv`, `dm_hac_sensitivity.csv` | Kiểm định DM và độ nhạy HAC |
| `conformal_90_results.csv`, `conformal_rolling_predictions.csv` | Khoảng dự báo 90% |
| `shap_grouped.csv`, `shap_global.csv`, `shap_*.png` | SHAP (mục 5.8: nhóm WTI history 38,91%, Macro 25,54%, năng lượng khác 23,50%…) |
| `test_predictions_all_horizons.csv` | Dự báo từng forecast origin – **là tham chiếu cho 02 và 03** |
| `methods_and_results_vi.md` | Mô tả phương pháp và giới hạn (tiếng Việt) |

`results/` là kết quả chuẩn do tác giả chạy, **chưa có** các file `permutation_importance_*` (bước này thêm sau). Để có chúng khớp với mô hình của bạn, chạy lệnh đầy đủ ở trên rồi so với `results/`.
`original_dataset_daily_asof.csv` do bước này sinh ra nay nằm ở `data/processed/` (bản trùng được gộp).
