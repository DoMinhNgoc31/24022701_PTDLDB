# Lần chạy lại đầy đủ có phân tích hoán vị

Chạy `python src/core/run_experiments.py` (mặc định: hoán vị 100 lần + SHAP) trong môi trường kiểm chứng khi gộp dự án:
Python 3.12.3, xgboost 3.4.1, numpy 2.5.4, Linux x86_64, 1 CPU. Thời gian: 2 phút 23 giây.

**Đây KHÔNG phải bản chuẩn.** XGBoost ở đây cho kết quả khác `../../results/` (Persistence thì giống hệt):

| h | Mô hình | RMSE `results/` (chuẩn) | RMSE lần chạy này |
|---|---|---:|---:|
| 1 | XGBoost full | 3,2745 | 3,2547 |
| 5 | XGBoost full | 5,4756 | 5,3902 |
| 20 | XGBoost full | 12,6444 | 11,9272 |

Mọi file `permutation_importance_*` và `shap_*` trong thư mục này đánh giá **cùng một mô hình** (của lần chạy này), nên so sánh được với nhau,
nhưng không đem ghép với `shap_*` của `results/`. Muốn có bảng hoán vị khớp với `results/` của bạn, chạy lại trên máy bạn (xem `../../README.md`).
