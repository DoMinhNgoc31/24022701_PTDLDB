# Hướng dẫn hiểu và vấn đáp code 10-fold × nhiều seed

## 1. Mục tiêu của thực nghiệm là gì?

Mục tiêu không phải tìm một seed cho kết quả đẹp nhất. Mục tiêu là xem kết quả so sánh mô hình có thay đổi nhiều khi thay đổi khởi tạo ngẫu nhiên và khi kiểm tra ở các giai đoạn thời gian khác nhau hay không.

Có hai nguồn biến thiên được kiểm tra:

- **Thời gian/fold:** 10 khối validation liên tiếp. Tập huấn luyện mở rộng dần theo thời gian.
- **Random seed:** chạy lại quá trình huấn luyện với các seed khác nhau để kiểm tra độ nhạy với khởi tạo ngẫu nhiên.

## 2. Vì sao không dùng KFold ngẫu nhiên?

Dữ liệu giá dầu có thứ tự thời gian. Nếu trộn ngẫu nhiên, mô hình có thể được huấn luyện bằng dữ liệu ở thời điểm tương lai rồi đem đi dự báo một thời điểm quá khứ. Điều này không phản ánh kịch bản dự báo thật và có thể gây rò rỉ thông tin.

Vì vậy dùng expanding-window:

1. Lấy 50% đầu của vùng development-CV làm tập huấn luyện ban đầu.
2. Chia 50% tiếp theo thành 10 đoạn thời gian liên tiếp.
3. Fold 1: huấn luyện trên quá khứ, kiểm tra ở đoạn validation đầu tiên.
4. Fold 2: mở rộng tập huấn luyện bằng dữ liệu trước đó đã trưởng thành, kiểm tra ở đoạn kế tiếp.
5. Lặp lại đến fold 10.

Mỗi quan sát validation chỉ được dự báo ở khối thời gian tương ứng, không bị shuffle.

## 3. Horizon gap là gì? Vì sao cần?

Target là `Delta P[t,h] = P[t+h] - P[t]`. Ví dụ horizon 5 nghĩa là nhãn của một forecast origin hôm nay chỉ được biết sau 5 phiên.

Nếu validation bắt đầu tại origin `t`, không thể lấy hàng train có target còn nằm tại hoặc sau `t`, vì khi đó tại thời điểm dự báo, nhãn train ấy chưa thể biết. Code chỉ giữ hàng train khi:

```python
 target_index < first_validation_origin_index
```

Đây là label-maturity gap, không phải xóa dữ liệu thực tế.

## 4. Vì sao thử nhiều seed?

ANN, LSTM và XGBoost có thể cho kết quả khác nhau do khởi tạo trọng số, sampling hoặc thuật toán tối ưu. Nếu một mô hình chỉ tốt ở một seed nhưng kém ở seed khác thì kết quả có thể nhạy với khởi tạo.

Ở đây mỗi seed dùng cùng một bộ ngày/fold. Như vậy ta tập trung đo ảnh hưởng của seed, không trộn lẫn với việc thay đổi ngẫu nhiên các fold.

Năm seed mặc định là 7, 21, 42, 73 và 101. Có thể tăng lên 10 seed để kiểm tra sâu hơn.

## 5. Vì sao cần MAE, RMSE và R²?

- **MAE:** sai số tuyệt đối trung bình; dễ diễn giải theo USD/thùng; thấp hơn là tốt hơn.
- **RMSE:** phạt sai số lớn mạnh hơn MAE; thấp hơn là tốt hơn.
- **R²:** tỷ lệ biến thiên của giá mục tiêu được mô hình giải thích so với trung bình; cao hơn thường tốt hơn, nhưng có thể âm nếu dự báo rất kém.

Tất cả metric giá được tính sau khi khôi phục dự báo giá: `predicted_price = origin_price + predicted_delta`.

## 6. Persistence là mô hình gì?

Persistence giả định giá ở tương lai bằng giá tại thời điểm hiện tại. Vì target là mức thay đổi giá, nó dự báo:

```python
predicted_delta = 0
predicted_price = origin_price
```

Đây là baseline rất quan trọng. Các mô hình phức tạp phải chứng minh chúng tốt hơn dự báo đơn giản này.

Directional Accuracy của Persistence là `N/A` vì mô hình không dự đoán hướng tăng/giảm; nó chỉ dự đoán không đổi.

## 7. Sáu mô hình dùng input nào?

| Mô hình | Input | Cách hiểu đơn giản |
|---|---|---|
| Persistence | Không cần đặc trưng | Giá tương lai bằng giá hiện tại |
| XGBoost WTI-only | 15 đặc trưng WTI | Cây boosting chỉ nhìn lịch sử dầu |
| XGBoost all-features | 53 đặc trưng | Lịch sử dầu + lịch + kinh tế/năng lượng |
| NARX-MLP | 4 lag WTI + biến ngoại sinh | Mạng MLP có đầu vào trễ và biến ngoài |
| ANN-MLP | 4 lag WTI | Mạng nơ-ron feed-forward chỉ nhìn WTI |
| LSTM | 20 phiên WTI | Mạng tuần tự học mẫu theo chuỗi giá gần nhất |

Lưu ý: NARX trong gói này là cấu hình MLP với đầu vào trễ và biến ngoại sinh, không phải triển khai NARX cổ điển dùng cấu trúc hồi quy đầu ra đệ quy.

## 8. DM-HAC và p-value trả lời câu hỏi gì?

Với hai mô hình A và B, code tính chênh lệch loss tại mỗi thời điểm:

`d_t = loss_A,t - loss_B,t`

- `mean_loss_diff_A_minus_B > 0`: trung bình model B có loss thấp hơn A.
- `mean_loss_diff_A_minus_B < 0`: trung bình model A có loss thấp hơn B.
- Giả thuyết không của DM: hai mô hình có predictive loss trung bình bằng nhau.
- p-value nhỏ (ví dụ < 0,05 trước hiệu chỉnh) là bằng chứng có khác biệt về loss theo kiểm định.

HAC dùng ma trận phương sai Newey–West với trọng số Bartlett để xử lý tự tương quan của loss difference; lag ít nhất `h-1` vì dự báo nhiều bước có thể có lỗi chồng lấn. HLN là hiệu chỉnh mẫu hữu hạn cho thống kê DM.

Holm được áp dụng vì kiểm tra nhiều cặp mô hình, nhiều horizon và hai loss. `dm_hac_seed_averaged_losses.csv` là bảng p-value chính sau hiệu chỉnh Holm trên 90 kiểm định (15 cặp × 3 horizon × 2 loss).

## 9. P-value có chứng minh độ ổn định không?

Không hoàn toàn. P-value DM cho biết khác biệt predictive loss có đáng kể hay không. Độ ổn định theo seed được đánh giá bằng:

- mean và SD MAE/RMSE qua seed;
- min/max qua seed;
- chiều chênh lệch loss so với Persistence có nhất quán giữa các seed không;
- bao nhiêu seed có p-value < 0,05;
- p-value của chuỗi loss đã lấy trung bình qua seed có còn ý nghĩa sau Holm không.

Seed chỉ là các lần khởi tạo mô hình trên cùng dữ liệu, không phải năm bộ dữ liệu độc lập. Không được nói “n=5 bộ dữ liệu độc lập”.

## 10. Tại sao giữ holdout riêng?

Cutoff theo thời gian là 16/03/2020. Giai đoạn trước cutoff được dùng làm development và CV; 20% cuối là holdout. Không dùng holdout để lựa chọn hyperparameter, quyết định seed hay điều chỉnh phương pháp trong bài kiểm tra ổn định. Vì vậy kết quả CV và holdout cần trình bày thành hai phần riêng.

## 11. Cấu trúc code nên biết khi vấn đáp

- `read_original_workbook`: đọc các sheet có ngày trong workbook.
- `build_daily_frame`: sắp xếp WTI, as-of align biến ngoại sinh, tạo lag/rolling/calendar features.
- `supervised_for_horizon`: tạo X tại forecast origin và target tại t+h.
- `make_outer_folds`: tạo 10 block validation liên tiếp, expanding training và kiểm tra maturity gap.
- `fit_predict_xgb`, `fit_predict_mlp`, `fit_lstm_predict`: huấn luyện từng mô hình.
- `metric_values`: tính MAE/RMSE/R²/Directional Accuracy.
- `dm_hac`: tính DM với Newey–West HAC và HLN correction.
- `holm_adjust`: điều chỉnh p-value nhiều kiểm định.
- Phần `main`: chạy seed × horizon × fold, lưu OOF predictions và tổng hợp kết quả.

## 12. Mẫu trả lời ngắn khi thầy hỏi “em đã kiểm tra ổn định như thế nào?”

“Em dùng 10 khối validation liên tiếp theo thời gian với expanding-window, không shuffle dữ liệu. Quy trình được lặp lại với 5 random seed để đo độ nhạy khi khởi tạo mô hình. Em tổng hợp MAE và RMSE qua các seed, xem độ lệch chuẩn và sự nhất quán của chênh lệch so với Persistence. Để so sánh độ chính xác dự báo, em dùng kiểm định Diebold–Mariano với Newey–West HAC và hiệu chỉnh HLN; do có nhiều cặp mô hình, horizon và loại loss nên em điều chỉnh p-value bằng Holm. Em không coi các seed là bộ dữ liệu độc lập và vẫn giữ holdout 2020–2023 riêng biệt.”
