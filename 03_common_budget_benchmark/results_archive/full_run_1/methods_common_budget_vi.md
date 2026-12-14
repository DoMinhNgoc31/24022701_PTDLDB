# WTI common-budget benchmark

## Mục tiêu
So sánh Persistence, XGBoost WTI-only, XGBoost toàn bộ biến, NARX, ANN và LSTM trong cùng protocol chia tập V3.1. Các mô hình học được dự báo trực tiếp mức thay đổi giá WTI `WTI[t+h] - WTI[t]` cho h=1, 5, 20; sau đó cộng giá tại forecast origin để thu được dự báo mức giá.

## Ngân sách tuning đồng nhất
Mỗi mô hình có tham số cần học (hai biến thể XGBoost, NARX, ANN, LSTM) dùng đúng 3 cấu hình ứng viên và 2 expanding-window folds cho từng horizon. Như vậy mỗi mô hình có 6 candidate-fold evaluations/horizon. Các mô hình dùng cùng ranh giới fold trong từng horizon và cùng tiêu chí chọn: RMSE trung bình của delta-price trên validation. Persistence là baseline cố định nên không có tuning.

Việc đồng nhất ở đây là số cấu hình và số folds, không phải số phép tính dấu phẩy động hay độ phức tạp kiến trúc. Không có outer nested CV riêng trong benchmark này: các folds nội bộ dùng để chọn cấu hình; holdout cuối cùng, chưa tham gia tuning, là căn cứ đánh giá ngoài mẫu. Đây là thay đổi có chủ đích để các họ mô hình dùng cùng ngân sách tìm kiếm.

## Cấu trúc mô hình
- XGBoost WTI-only: 15 đặc trưng lịch sử/biến đổi WTI theo V3.1.
- XGBoost toàn bộ: 53 đặc trưng bao gồm WTI, calendar và 34 biến ngoại sinh.
- NARX-MLP: 4 giá WTI gần nhất và 34 biến ngoại sinh; dự báo direct h-step delta.
- ANN: 4 giá WTI gần nhất; dự báo direct h-step delta.
- LSTM: chuỗi 20 giá WTI gần nhất; dự báo direct h-step delta.

## Tiền xử lý và kiểm soát rò rỉ
- MLP: median imputation và StandardScaler được fit riêng trên tập train của từng fold.
- LSTM: chuẩn hóa đầu vào và target bằng thống kê của fold train; huấn luyện full-batch trên các sequence của fold train để giảm overhead CPU.
- XGBoost: nhận missing values gốc và dùng cơ chế missing-value của cây.
- Cùng split theo forecast origin V3.1: 842, 838, 823 dự báo test tương ứng h=1,5,20. Mẫu train có target kết thúc trước forecast origin holdout đầu tiên.
- Tuning chỉ dùng core; calibration là giai đoạn thời gian kế tiếp; holdout không dùng để chọn siêu tham số.

## Lưu ý diễn giải
Số cấu hình/folds bằng nhau làm cân bằng số lượt đánh giá candidate-fold, nhưng không đảm bảo bằng nhau về thời gian huấn luyện, số tham số hoặc độ khó không gian tìm kiếm của từng kiến trúc. Ngân sách 3 x 2 nhỏ hơn search XGBoost riêng ở V3.1 (8 cấu hình và 10 folds); vì vậy kết quả ở đây là benchmark có ngân sách đồng nhất chứ không phải phiên bản tuning mạnh nhất của từng mô hình.

MAPE chỉ là chỉ số tham khảo vì giá WTI có thể âm hoặc gần 0. Directional Accuracy dùng định nghĩa ba trạng thái của V3.1; Persistence dự báo không đổi nên rất ít trường hợp đúng hướng theo định nghĩa này. NARX hiện là mạng MLP feed-forward với biến trễ và biến ngoại sinh, không nhất thiết tương đương mọi biến thể recursive NARX trong tài liệu gốc.

## Các file đầu ra
- `metrics_all_models.csv`: MAE, RMSE, R2, MAPE chẩn đoán, WAPE, MASE, Directional Accuracy cho 6 mô hình.
- `all_models_test_predictions.csv`: dự báo của tất cả mô hình trên cùng forecast origins.
- `tuning_cv_all_candidates.csv`: kết quả từng candidate/fold.
- `tuning_selected_configurations.csv`: cấu hình được chọn.
- `tuning_budget_audit.csv`, `run_manifest.json`: kiểm toán ngân sách và phiên bản.
- `conformal_results_all_models.csv`, `conformal_predictions_all_models.csv`: split/adaptive conformal 90%.
- `diebold_mariano_all_pairs.csv`: 90 kiểm định cặp (15 cặp x 2 loss x 3 horizon) với Holm toàn cục.
- `fair_comparison_h*.png`: biểu đồ thực tế và dự báo của 6 mô hình.
