# Kết quả benchmark WTI với ngân sách tuning đồng nhất

## Thiết kế

So sánh 6 mô hình: Persistence, XGBoost WTI-only, XGBoost toàn bộ đặc trưng,
NARX, ANN và LSTM. Cùng giữ protocol V3.1, mục tiêu trực tiếp là
`Delta P(t,h) = P(t+h) - P(t)`, sau đó khôi phục dự báo giá bằng cách cộng giá
ở forecast origin.

Mỗi mô hình học được dùng đúng 3 cấu hình ứng viên và 2 expanding-window folds
ở mỗi horizon (6 candidate-fold evaluations). Các mô hình dùng cùng fold
boundaries, cùng tiêu chí chọn là mean validation RMSE của delta-price. Tập
holdout không tham gia tuning. Đây là common-budget rolling CV + holdout,
không phải nested outer CV.

## Holdout metrics

Đơn vị MAE/RMSE: USD/thùng.

| Horizon | Mô hình | MAE | RMSE | R² |
|---|---|---:|---:|---:|
| 1 | Persistence | 1.5855 | 3.2437 | 0.9811 |
| 1 | XGBoost WTI-only | 1.6210 | 3.2790 | 0.9807 |
| 1 | XGBoost đầy đủ | 1.6360 | 3.2501 | 0.9810 |
| 1 | NARX | 1.6199 | 3.2568 | 0.9809 |
| 1 | ANN | 1.5831 | **3.2316** | 0.9812 |
| 1 | LSTM | **1.5807** | 3.2516 | 0.9810 |
| 5 | Persistence | 3.3392 | 5.2668 | 0.9495 |
| 5 | XGBoost WTI-only | 3.4348 | 5.5442 | 0.9440 |
| 5 | XGBoost đầy đủ | 3.4885 | 5.3201 | 0.9484 |
| 5 | NARX | 3.5546 | 5.5961 | 0.9429 |
| 5 | ANN | 3.3081 | **5.2352** | 0.9501 |
| 5 | LSTM | **3.2927** | 5.2384 | 0.9500 |
| 20 | Persistence | 6.2864 | 8.4899 | 0.8602 |
| 20 | XGBoost WTI-only | 6.3872 | 9.0603 | 0.8408 |
| 20 | XGBoost đầy đủ | 9.8744 | 13.1319 | 0.6656 |
| 20 | NARX | 15.4115 | 18.6665 | 0.3243 |
| 20 | ANN | **6.0290** | **8.2123** | 0.8692 |
| 20 | LSTM | 6.0598 | 8.2822 | 0.8669 |

Số forecast origins: 842 (h=1), 838 (h=5), 823 (h=20). Tổng 2.503 dòng
forecast. Không có forecast origin trước ranh giới holdout.

## Diễn giải DM test

Có 90 phép so sánh cặp (15 cặp mô hình × 2 loss × 3 horizons), hiệu chỉnh Holm
toàn cục:
- Horizon 1: không có so sánh nào còn ý nghĩa ở p<0.05.
- Horizon 5: chỉ có Persistence so với LSTM theo MAE đạt Holm p=0.0437;
  LSTM có MAE thấp hơn một lượng nhỏ.
- Horizon 20: 17/30 so sánh đạt p<0.05. Khác biệt đáng kể chủ yếu liên quan
  sự suy giảm của NARX và XGBoost toàn bộ biến. Không có bằng chứng DM sau Holm
  rằng ANN hoặc LSTM vượt Persistence ở horizon 20.

## Conformal Prediction

Adaptive coverage vẫn thấp hơn mức danh định 90%. Trong nhóm mô hình tốt hơn,
coverage adaptive dao động xấp xỉ 84–87% ở horizon 1 và 5; ở horizon 20 khoảng
83–84% với Persistence, XGBoost WTI-only, ANN và LSTM. NARX thấp hơn đáng kể.

## Kết luận

ANN/LSTM có điểm số holdout tốt và thường gần hoặc nhỉnh hơn Persistence ở
một số chỉ số, nhưng DM chưa xác nhận ưu thế thống kê trước Persistence ở
horizon 1 hoặc 20. Ở horizon 5, LSTM chỉ tốt hơn Persistence theo MAE với mức
chênh nhỏ và p Holm sát 0.05. NARX và XGBoost toàn bộ biến suy giảm rõ ở horizon
20. Vì thế không nên kết luận một mô hình thắng tuyệt đối; cần báo cáo kết quả
theo từng horizon, từng loss và kiểm định thống kê.

## Hạn chế

Ngân sách đồng nhất là 3 cấu hình × 2 folds, nhỏ hơn search riêng của XGBoost
ở V3.1. Do đó đây là so sánh công bằng hơn về số lượt candidate-fold nhưng
không đại diện cho mức tối ưu mạnh nhất có thể của mỗi kiến trúc. Số cấu hình
và folds bằng nhau cũng không đồng nghĩa cùng số phép tính hoặc cùng độ phức
tạp. MAPE chỉ mang tính chẩn đoán vì WTI có giá trị âm/gần 0; Directional
Accuracy 3-class của Persistence thấp do dự báo không đổi.
