# So sánh NARX, ANN, LSTM với Persistence và XGBoost trên holdout V3.1

## 1. Thiết kế đối chiếu

Tất cả mô hình dùng cùng workbook gốc, cùng cách căn chỉnh biến ngoại sinh của V3.1, cùng mục tiêu trực tiếp `delta = WTI[t+h] - WTI[t]`, cùng mốc phát triển/holdout theo forecast origin và cùng các chỉ số tính trên giá WTI sau khi khôi phục.

- WTI: 4.215 quan sát, 16/10/2006–24/07/2023.
- Ngày bắt đầu holdout origin: 16/03/2020.
- Số test: 842 (h=1), 838 (h=5), 823 (h=20).
- Trong development, 15% cuối được dành cho calibration; phần còn lại là core.
- Tất cả mô hình được tune bằng 2 expanding-window folds, có gap bằng horizon. Hai cấu hình MLP và hai cấu hình LSTM được so sánh; final point models refit trên toàn development.
- Lưu ý: ngân sách tuning của các mạng nơ-ron nhỏ hơn XGBoost V3.1 (10 folds, 8 cấu hình). Holdout, forecast origins và chỉ số vẫn giống hệt.

## 2. Định nghĩa mô hình

- **NARX_MLP_exogenous**: mạng MLP phi tuyến dạng NARX trực tiếp, đầu vào gồm 4 giá WTI gần nhất (`wti_lag_0..3`) và 34 biến ngoại sinh as-of. Median imputation và StandardScaler fit riêng trên từng tập train/fold. Dự báo trực tiếp mức thay đổi giá.
- **ANN_WTI_4lags**: MLP truyền thẳng dùng 4 giá WTI gần nhất, không có biến ngoại sinh.
- **LSTM_WTI_20step**: LSTM đơn biến dùng chuỗi 20 giá WTI gần nhất để dự báo trực tiếp mức thay đổi giá.

Đây là các lần triển khai mô hình theo tinh thần phương pháp của bài báo trong điều kiện đánh giá V3.1; không phải tái lập từng dòng mã R/hyperparameter gốc. Mã R cung cấp dùng chuẩn hóa trước khi chia dữ liệu và CV ngẫu nhiên ở một số đoạn; hai lựa chọn đó không được lặp lại để bảo đảm đánh giá theo thời gian. NARX được triển khai ở dạng direct/open-loop với các giá WTI trễ và biến ngoại sinh, không hồi tiếp dự báo đệ quy giữa các horizon.

## 3. Kết quả holdout

Đơn vị MAE và RMSE: USD/thùng.

| Horizon | Mô hình | MAE | RMSE | R² |
|---:|---|---:|---:|---:|
| 1 | Persistence | 1.5855 | 3.2437 | 0.9811 |
| 1 | XGBoost WTI-only | 1.6110 | 3.2794 | 0.9807 |
| 1 | XGBoost all features | 1.6430 | 3.2745 | 0.9807 |
| 1 | NARX | 1.7814 | 3.3697 | 0.9796 |
| 1 | ANN | **1.5837** | **3.2404** | **0.9811** |
| 1 | LSTM | 1.5852 | 3.2425 | 0.9811 |
| 5 | Persistence | 3.3392 | 5.2668 | 0.9495 |
| 5 | XGBoost WTI-only | 3.3905 | 5.4843 | 0.9452 |
| 5 | XGBoost all features | 3.5442 | 5.4756 | 0.9454 |
| 5 | NARX | 7.8546 | 16.6659 | 0.4939 |
| 5 | ANN | **3.2978** | **5.2227** | **0.9503** |
| 5 | LSTM | 3.3088 | 5.2428 | 0.9499 |
| 20 | Persistence | 6.2864 | 8.4899 | 0.8602 |
| 20 | XGBoost WTI-only | 6.4204 | 9.2646 | 0.8335 |
| 20 | XGBoost all features | 9.3788 | 12.6444 | 0.6899 |
| 20 | NARX | 14.9184 | 22.2216 | 0.0424 |
| 20 | ANN | 6.0893 | **8.2138** | **0.8692** |
| 20 | LSTM | **6.0538** | 8.2856 | 0.8669 |

## 4. Diễn giải

1. ANN và LSTM có MAE/RMSE thấp hơn Persistence một lượng nhỏ ở h=5 và h=20. Ở h=1, các sai khác gần như không đáng kể.
2. Không có so sánh Persistence–ANN hoặc Persistence–LSTM nào còn có ý nghĩa thống kê sau Holm toàn cục trên nhóm DM đang xét. Vì vậy chỉ nên nói các điểm ước lượng tốt hơn, chưa khẳng định mức cải thiện có ý nghĩa thống kê.
3. NARX-MPL-exogenous hoạt động kém rõ rệt ở h=5 và h=20. Một số dự báo ngoại suy rất xa: dự báo h=5 cho 27/04/2020 khoảng -125.61 USD/thùng trong khi thực tế 12.17; dự báo h=20 cho 18/05/2020 khoảng -92.81 trong khi thực tế 31.83. Đây là hạn chế cần nêu, không xóa các trường hợp này khỏi đánh giá.
4. XGBoost all-features cũng suy giảm ở h=20. Kết quả gợi ý nhiều biến ngoại sinh không tự động giúp dự báo tốt hơn; hiệu năng có thể nhạy với chế độ thị trường và ngoại suy ngoài miền huấn luyện.
5. Directional Accuracy của LSTM cao hơn ANN ở h=5/h=20 theo định nghĩa `sign(forecast - origin price) == sign(actual - origin price)`. Chỉ số Directional Accuracy của Persistence rất thấp vì dự báo không đổi giá, không có nghĩa nó kém ở dự báo mức giá.

## 5. Conformal prediction

Coverage adaptive của các mô hình mới:

| Horizon | NARX | ANN | LSTM |
|---:|---:|---:|---:|
| 1 | 87.05% | 86.10% | 85.87% |
| 5 | 81.62% | 86.04% | 86.63% |
| 20 | 71.57% | 82.99% | 84.93% |

Không mô hình nào đạt coverage danh định 90% ở cả ba horizon. NARX có coverage đặc biệt thấp ở h=20 và khoảng dự báo rất rộng. ANN/LSTM ổn định hơn nhưng vẫn không đạt 90%; phải báo cáo cả coverage lẫn độ rộng khoảng.

## 6. Giới hạn so sánh

- Hyperparameter tuning cho NARX/ANN/LSTM dùng 2 expanding folds và 2 cấu hình để giữ thời gian huấn luyện khả thi; XGBoost V3.1 dùng 10 folds và 8 cấu hình. Do đó so sánh holdout là cùng ngày và cùng chỉ số, nhưng chưa cân bằng hoàn toàn ngân sách tìm kiếm siêu tham số.
- NARX là dạng direct/open-loop MLP với input autoregressive và exogenous; chưa phải closed-loop recursive NARX theo từng bước một.
- ANN là univariate 4-lag MLP; LSTM là univariate sequence 20 phiên. Vì tập thông tin đầu vào khác nhau, đây là so sánh mô hình theo cấu hình đã định nghĩa, không phải phép thử cô lập duy nhất ảnh hưởng kiến trúc.
- Các kết quả này không nên được gọi là tái lập nguyên bản bài báo. Chúng là benchmark bổ sung trên cùng protocol V3.1.
- MAPE chỉ là chỉ số chẩn đoán vì WTI có giá âm/gần 0; MAE, RMSE, MASE và WAPE nên được ưu tiên.

## 7. Kết luận ngắn

ANN và LSTM cho kết quả điểm tốt nhất hoặc gần tốt nhất ở các chân trời dự báo, nhưng mức cải thiện so với Persistence chưa có ý nghĩa thống kê sau hiệu chỉnh Holm. NARX dạng MLP với ngoại sinh có hiện tượng ngoại suy không ổn định và không tổng quát hóa tốt trong cấu hình này. Kết quả không ủng hộ kết luận NARX luôn tốt hơn; nó cho thấy hiệu suất phụ thuộc vào cách triển khai, căn chỉnh dữ liệu, mục tiêu dự báo, tuning và chế độ thị trường.
