# Báo cáo thực nghiệm: Repeated 10-fold Expanding-window CV với nhiều random seed

## 1. Thiết kế thực nghiệm

- Seeds: 7, 21, 42, 73, 101 (5 seeds).
- Số fold: 10 fold theo thứ tự thời gian cho mỗi horizon và seed.
- Horizons: 1, 5, 20 phiên.
- Mô hình: Persistence, XGB_WTI_only, XGB_all_features, NARX_MLP_exogenous, ANN_WTI_4lags, LSTM_WTI_20step.
- Ngày cutoff development/holdout: 2020-03-16.
- Holdout cuối được loại khỏi CV: True.
- Tỷ lệ vùng development dùng làm CV core: 1.0
- Mỗi fold chỉ dùng nhãn huấn luyện đã trưởng thành trước origin validation đầu tiên: `target_index < first_validation_origin_index`.
- Siêu tham số được cố định trước lượt kiểm tra độ ổn định; không tuning trên validation fold.
- P-value chính: DM-HAC trên chuỗi loss OOF trung bình qua các seed tại từng thời điểm; sau đó hiệu chỉnh Holm trên toàn bộ các phép kiểm định chính.

## 2. Kiểm tra tính đầy đủ của lần chạy

- Số dòng fold–seed–model: 900.
- Số ranh giới fold phân biệt: 30.
- Số dự báo OOF: 150,480.
- Số dòng seed-level metric: 90.
- Số kiểm định DM-HAC chính: 90.
- Số kiểm định DM-HAC theo từng seed: 450.

## 3. Hiệu năng trung bình qua các seed

MAE/RMSE thấp hơn là tốt hơn. Các số liệu là trung bình và độ lệch chuẩn giữa các seed, tính trên các dự báo out-of-fold trong giai đoạn development; không phải holdout cuối.

| horizon | model | MAE_mean_seeds | MAE_sd_seeds | RMSE_mean_seeds | RMSE_sd_seeds | R2_mean_seeds | R2_sd_seeds | n_oof |
|---|---|---|---|---|---|---|---|---|
| 1 | Persistence | 0.9114 | 0 | 1.2498 | 0 | 0.9963 | 0 | 1676 |
| 1 | XGB_WTI_only | 0.9185 | 0.0013 | 1.2575 | 0.0016 | 0.9963 | 0.0000 | 1676 |
| 1 | XGB_all_features | 0.9109 | 0.0015 | 1.2463 | 0.0018 | 0.9963 | 0.0000 | 1676 |
| 1 | NARX_MLP_exogenous | 0.9894 | 0.0320 | 1.3332 | 0.0364 | 0.9958 | 0.0002 | 1676 |
| 1 | ANN_WTI_4lags | 0.9144 | 0.0022 | 1.2526 | 0.0012 | 0.9963 | 0.0000 | 1676 |
| 1 | LSTM_WTI_20step | 0.9220 | 0.0051 | 1.2610 | 0.0051 | 0.9962 | 0.0000 | 1676 |
| 5 | Persistence | 2.0370 | 0 | 2.6707 | 0 | 0.9830 | 0.0000 | 1674 |
| 5 | XGB_WTI_only | 2.0769 | 0.0047 | 2.7258 | 0.0089 | 0.9823 | 0.0001 | 1674 |
| 5 | XGB_all_features | 2.0096 | 0.0128 | 2.6478 | 0.0195 | 0.9833 | 0.0002 | 1674 |
| 5 | NARX_MLP_exogenous | 2.1594 | 0.1325 | 2.8848 | 0.2690 | 0.9801 | 0.0039 | 1674 |
| 5 | ANN_WTI_4lags | 2.0575 | 0.0070 | 2.7057 | 0.0078 | 0.9826 | 0.0001 | 1674 |
| 5 | LSTM_WTI_20step | 2.0604 | 0.0183 | 2.6990 | 0.0199 | 0.9827 | 0.0003 | 1674 |
| 20 | Persistence | 4.4350 | 0 | 5.5699 | 0 | 0.9248 | 0 | 1666 |
| 20 | XGB_WTI_only | 4.5236 | 0.0062 | 5.8310 | 0.0089 | 0.9176 | 0.0003 | 1666 |
| 20 | XGB_all_features | 4.4717 | 0.0164 | 5.6633 | 0.0278 | 0.9223 | 0.0008 | 1666 |
| 20 | NARX_MLP_exogenous | 4.7972 | 0.0459 | 6.0295 | 0.0382 | 0.9119 | 0.0011 | 1666 |
| 20 | ANN_WTI_4lags | 4.4663 | 0.0287 | 5.7439 | 0.0520 | 0.9201 | 0.0014 | 1666 |
| 20 | LSTM_WTI_20step | 4.4931 | 0.1234 | 5.7142 | 0.1458 | 0.9209 | 0.0040 | 1666 |

## 4. Độ ổn định qua seed

Độ lệch chuẩn thấp hơn thể hiện kết quả ít thay đổi hơn giữa các lần khởi tạo. Cần xem đồng thời trung bình, độ lệch chuẩn, min/max và tính nhất quán của chênh lệch loss.

| horizon | model | n_seeds | MAE_mean_over_seeds | MAE_sd_over_seeds | MAE_min_over_seeds | MAE_max_over_seeds | RMSE_mean_over_seeds | RMSE_sd_over_seeds | RMSE_min_over_seeds | RMSE_max_over_seeds | R2_mean_over_seeds | R2_sd_over_seeds | R2_min_over_seeds | R2_max_over_seeds | Directional_Accuracy_3class_pct_mean_over_seeds | Directional_Accuracy_3class_pct_sd_over_seeds | Directional_Accuracy_3class_pct_min_over_seeds | Directional_Accuracy_3class_pct_max_over_seeds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | ANN_WTI_4lags | 5 | 0.9144 | 0.0022 | 0.9123 | 0.9174 | 1.2526 | 0.0012 | 1.2509 | 1.2535 | 0.9963 | 0.0000 | 0.9963 | 0.9963 | 50.0358 | 0.7229 | 49.0453 | 50.7160 |
| 1 | LSTM_WTI_20step | 5 | 0.9220 | 0.0051 | 0.9165 | 0.9303 | 1.2610 | 0.0051 | 1.2569 | 1.2692 | 0.9962 | 0.0000 | 0.9962 | 0.9963 | 50.5131 | 1.1818 | 48.6277 | 51.3126 |
| 1 | NARX_MLP_exogenous | 5 | 0.9894 | 0.0320 | 0.9577 | 1.0328 | 1.3332 | 0.0364 | 1.2897 | 1.3734 | 0.9958 | 0.0002 | 0.9955 | 0.9961 | 49.3437 | 1.1123 | 47.8520 | 50.7757 |
| 1 | Persistence | 5 | 0.9114 | 0 | 0.9114 | 0.9114 | 1.2498 | 0 | 1.2498 | 1.2498 | 0.9963 | 0 | 0.9963 | 0.9963 | NA | NA | NA | NA |
| 1 | XGB_WTI_only | 5 | 0.9185 | 0.0013 | 0.9168 | 0.9203 | 1.2575 | 0.0016 | 1.2554 | 1.2596 | 0.9963 | 0.0000 | 0.9962 | 0.9963 | 49.2243 | 0.4485 | 48.4487 | 49.5227 |
| 1 | XGB_all_features | 5 | 0.9109 | 0.0015 | 0.9085 | 0.9126 | 1.2463 | 0.0018 | 1.2434 | 1.2483 | 0.9963 | 0.0000 | 0.9963 | 0.9963 | 53.4368 | 0.8856 | 52.0883 | 54.4153 |
| 5 | ANN_WTI_4lags | 5 | 2.0575 | 0.0070 | 2.0497 | 2.0650 | 2.7057 | 0.0078 | 2.6975 | 2.7149 | 0.9826 | 0.0001 | 0.9825 | 0.9827 | 50.5974 | 0.9752 | 49.2832 | 51.6129 |
| 5 | LSTM_WTI_20step | 5 | 2.0604 | 0.0183 | 2.0366 | 2.0815 | 2.6990 | 0.0199 | 2.6753 | 2.7200 | 0.9827 | 0.0003 | 0.9824 | 0.9830 | 49.9642 | 2.7624 | 46.8339 | 53.5245 |
| 5 | NARX_MLP_exogenous | 5 | 2.1594 | 0.1325 | 2.0419 | 2.3796 | 2.8848 | 0.2690 | 2.7047 | 3.3514 | 0.9801 | 0.0039 | 0.9733 | 0.9826 | 50.8124 | 0.9803 | 49.6416 | 51.7921 |
| 5 | Persistence | 5 | 2.0370 | 0 | 2.0370 | 2.0370 | 2.6707 | 0 | 2.6707 | 2.6707 | 0.9830 | 0.0000 | 0.9830 | 0.9830 | NA | NA | NA | NA |
| 5 | XGB_WTI_only | 5 | 2.0769 | 0.0047 | 2.0707 | 2.0823 | 2.7258 | 0.0089 | 2.7170 | 2.7357 | 0.9823 | 0.0001 | 0.9822 | 0.9824 | 47.2521 | 0.1742 | 47.0131 | 47.4313 |
| 5 | XGB_all_features | 5 | 2.0096 | 0.0128 | 1.9965 | 2.0305 | 2.6478 | 0.0195 | 2.6272 | 2.6801 | 0.9833 | 0.0002 | 0.9829 | 0.9836 | 56.6547 | 0.5613 | 55.9140 | 57.4671 |
| 20 | ANN_WTI_4lags | 5 | 4.4663 | 0.0287 | 4.4295 | 4.5045 | 5.7439 | 0.0520 | 5.6591 | 5.7908 | 0.9201 | 0.0014 | 0.9188 | 0.9224 | 54.3938 | 0.9097 | 53.8415 | 56.0024 |
| 20 | LSTM_WTI_20step | 5 | 4.4931 | 0.1234 | 4.3430 | 4.6531 | 5.7142 | 0.1458 | 5.5248 | 5.8827 | 0.9209 | 0.0040 | 0.9162 | 0.9260 | 49.2317 | 7.7200 | 40.8764 | 59.7239 |
| 20 | NARX_MLP_exogenous | 5 | 4.7972 | 0.0459 | 4.7312 | 4.8536 | 6.0295 | 0.0382 | 5.9847 | 6.0747 | 0.9119 | 0.0011 | 0.9106 | 0.9132 | 44.2137 | 3.0755 | 39.5558 | 47.1188 |
| 20 | Persistence | 5 | 4.4350 | 0 | 4.4350 | 4.4350 | 5.5699 | 0 | 5.5699 | 5.5699 | 0.9248 | 0 | 0.9248 | 0.9248 | NA | NA | NA | NA |
| 20 | XGB_WTI_only | 5 | 4.5236 | 0.0062 | 4.5132 | 4.5296 | 5.8310 | 0.0089 | 5.8159 | 5.8373 | 0.9176 | 0.0003 | 0.9174 | 0.9181 | 50.0720 | 0.4232 | 49.5798 | 50.7203 |
| 20 | XGB_all_features | 5 | 4.4717 | 0.0164 | 4.4548 | 4.4950 | 5.6633 | 0.0278 | 5.6252 | 5.6919 | 0.9223 | 0.0008 | 0.9215 | 0.9233 | 47.7671 | 1.7732 | 45.6783 | 50.0600 |

## 5. Kiểm định DM-HAC và hiệu chỉnh Holm

Với `mean_loss_diff_A_minus_B > 0`, mô hình B có loss trung bình thấp hơn mô hình A. P-value Holm nhỏ hơn 0,05 được xem là có ý nghĩa ở mức 5% sau điều chỉnh đa kiểm định.

### 5.1. Các phép kiểm định seed-averaged có ý nghĩa sau Holm

| horizon | loss | model_A | model_B | n | mean_loss_diff_A_minus_B | DM_stat | p_value | p_holm_global_90_tests | significant_5pct_holm_global |
|---|---|---|---|---|---|---|---|---|---|
| 1 | absolute | Persistence | NARX_MLP_exogenous | 1676 | -0.0780 | -7.3995 | 0.0000 | 0.0000 | 1 |
| 1 | absolute | Persistence | LSTM_WTI_20step | 1676 | -0.0106 | -4.9147 | 0.0000 | 0.0001 | 1 |
| 1 | absolute | XGB_WTI_only | NARX_MLP_exogenous | 1676 | -0.0709 | -6.3035 | 0.0000 | 0.0000 | 1 |
| 1 | absolute | XGB_all_features | NARX_MLP_exogenous | 1676 | -0.0784 | -6.9465 | 0.0000 | 0.0000 | 1 |
| 1 | absolute | NARX_MLP_exogenous | ANN_WTI_4lags | 1676 | 0.0750 | 7.1193 | 0.0000 | 0.0000 | 1 |
| 1 | absolute | NARX_MLP_exogenous | LSTM_WTI_20step | 1676 | 0.0674 | 6.2323 | 0.0000 | 0.0000 | 1 |
| 1 | squared | Persistence | NARX_MLP_exogenous | 1676 | -0.2164 | -6.6225 | 0.0000 | 0.0000 | 1 |
| 1 | squared | Persistence | LSTM_WTI_20step | 1676 | -0.0282 | -5.9766 | 0.0000 | 0.0000 | 1 |
| 1 | squared | XGB_WTI_only | NARX_MLP_exogenous | 1676 | -0.1972 | -5.6855 | 0.0000 | 0.0000 | 1 |
| 1 | squared | XGB_all_features | NARX_MLP_exogenous | 1676 | -0.2252 | -6.3947 | 0.0000 | 0.0000 | 1 |
| 1 | squared | NARX_MLP_exogenous | ANN_WTI_4lags | 1676 | 0.2095 | 6.4225 | 0.0000 | 0.0000 | 1 |
| 1 | squared | NARX_MLP_exogenous | LSTM_WTI_20step | 1676 | 0.1882 | 5.6758 | 0.0000 | 0.0000 | 1 |
| 5 | absolute | Persistence | NARX_MLP_exogenous | 1674 | -0.1224 | -3.4338 | 0.0006 | 0.0469 | 1 |
| 20 | squared | Persistence | NARX_MLP_exogenous | 1666 | -5.3328 | -3.9440 | 0.0001 | 0.0065 | 1 |

### 5.2. Toàn bộ 90 phép kiểm định chính

| horizon | loss | model_A | model_B | n | mean_loss_diff_A_minus_B | DM_stat | p_value | p_holm_global_90_tests | significant_5pct_holm_global |
|---|---|---|---|---|---|---|---|---|---|
| 1 | absolute | Persistence | XGB_WTI_only | 1676 | -0.0071 | -1.9320 | 0.0535 | 1 | 0 |
| 1 | absolute | Persistence | XGB_all_features | 1676 | 0.0005 | 0.1156 | 0.9080 | 1 | 0 |
| 1 | absolute | Persistence | NARX_MLP_exogenous | 1676 | -0.0780 | -7.3995 | 0.0000 | 0.0000 | 1 |
| 1 | absolute | Persistence | ANN_WTI_4lags | 1676 | -0.0030 | -1.7024 | 0.0889 | 1 | 0 |
| 1 | absolute | Persistence | LSTM_WTI_20step | 1676 | -0.0106 | -4.9147 | 0.0000 | 0.0001 | 1 |
| 1 | absolute | XGB_WTI_only | XGB_all_features | 1676 | 0.0076 | 2.7968 | 0.0052 | 0.3602 | 0 |
| 1 | absolute | XGB_WTI_only | NARX_MLP_exogenous | 1676 | -0.0709 | -6.3035 | 0.0000 | 0.0000 | 1 |
| 1 | absolute | XGB_WTI_only | ANN_WTI_4lags | 1676 | 0.0042 | 1.3392 | 0.1807 | 1 | 0 |
| 1 | absolute | XGB_WTI_only | LSTM_WTI_20step | 1676 | -0.0035 | -0.7666 | 0.4434 | 1 | 0 |
| 1 | absolute | XGB_all_features | NARX_MLP_exogenous | 1676 | -0.0784 | -6.9465 | 0.0000 | 0.0000 | 1 |
| 1 | absolute | XGB_all_features | ANN_WTI_4lags | 1676 | -0.0034 | -0.8594 | 0.3903 | 1 | 0 |
| 1 | absolute | XGB_all_features | LSTM_WTI_20step | 1676 | -0.0111 | -2.3003 | 0.0216 | 1 | 0 |
| 1 | absolute | NARX_MLP_exogenous | ANN_WTI_4lags | 1676 | 0.0750 | 7.1193 | 0.0000 | 0.0000 | 1 |
| 1 | absolute | NARX_MLP_exogenous | LSTM_WTI_20step | 1676 | 0.0674 | 6.2323 | 0.0000 | 0.0000 | 1 |
| 1 | absolute | ANN_WTI_4lags | LSTM_WTI_20step | 1676 | -0.0076 | -2.7056 | 0.0069 | 0.4477 | 0 |
| 1 | squared | Persistence | XGB_WTI_only | 1676 | -0.0192 | -1.8307 | 0.0673 | 1 | 0 |
| 1 | squared | Persistence | XGB_all_features | 1676 | 0.0088 | 0.6988 | 0.4848 | 1 | 0 |
| 1 | squared | Persistence | NARX_MLP_exogenous | 1676 | -0.2164 | -6.6225 | 0.0000 | 0.0000 | 1 |
| 1 | squared | Persistence | ANN_WTI_4lags | 1676 | -0.0069 | -1.5643 | 0.1179 | 1 | 0 |
| 1 | squared | Persistence | LSTM_WTI_20step | 1676 | -0.0282 | -5.9766 | 0.0000 | 0.0000 | 1 |
| 1 | squared | XGB_WTI_only | XGB_all_features | 1676 | 0.0280 | 2.7242 | 0.0065 | 0.4299 | 0 |
| 1 | squared | XGB_WTI_only | NARX_MLP_exogenous | 1676 | -0.1972 | -5.6855 | 0.0000 | 0.0000 | 1 |
| 1 | squared | XGB_WTI_only | ANN_WTI_4lags | 1676 | 0.0123 | 1.3483 | 0.1778 | 1 | 0 |
| 1 | squared | XGB_WTI_only | LSTM_WTI_20step | 1676 | -0.0090 | -0.7579 | 0.4486 | 1 | 0 |
| 1 | squared | XGB_all_features | NARX_MLP_exogenous | 1676 | -0.2252 | -6.3947 | 0.0000 | 0.0000 | 1 |
| 1 | squared | XGB_all_features | ANN_WTI_4lags | 1676 | -0.0157 | -1.1980 | 0.2311 | 1 | 0 |
| 1 | squared | XGB_all_features | LSTM_WTI_20step | 1676 | -0.0370 | -2.5656 | 0.0104 | 0.6232 | 0 |
| 1 | squared | NARX_MLP_exogenous | ANN_WTI_4lags | 1676 | 0.2095 | 6.4225 | 0.0000 | 0.0000 | 1 |
| 1 | squared | NARX_MLP_exogenous | LSTM_WTI_20step | 1676 | 0.1882 | 5.6758 | 0.0000 | 0.0000 | 1 |
| 1 | squared | ANN_WTI_4lags | LSTM_WTI_20step | 1676 | -0.0213 | -3.2420 | 0.0012 | 0.0920 | 0 |
| 5 | absolute | Persistence | XGB_WTI_only | 1674 | -0.0399 | -1.8041 | 0.0714 | 1 | 0 |
| 5 | absolute | Persistence | XGB_all_features | 1674 | 0.0274 | 0.8840 | 0.3768 | 1 | 0 |
| 5 | absolute | Persistence | NARX_MLP_exogenous | 1674 | -0.1224 | -3.4338 | 0.0006 | 0.0469 | 1 |
| 5 | absolute | Persistence | ANN_WTI_4lags | 1674 | -0.0205 | -1.4322 | 0.1523 | 1 | 0 |
| 5 | absolute | Persistence | LSTM_WTI_20step | 1674 | -0.0235 | -2.5519 | 0.0108 | 0.6373 | 0 |
| 5 | absolute | XGB_WTI_only | XGB_all_features | 1674 | 0.0673 | 2.8162 | 0.0049 | 0.3442 | 0 |
| 5 | absolute | XGB_WTI_only | NARX_MLP_exogenous | 1674 | -0.0825 | -1.9593 | 0.0502 | 1 | 0 |
| 5 | absolute | XGB_WTI_only | ANN_WTI_4lags | 1674 | 0.0194 | 1.0879 | 0.2768 | 1 | 0 |
| 5 | absolute | XGB_WTI_only | LSTM_WTI_20step | 1674 | 0.0164 | 0.8037 | 0.4217 | 1 | 0 |
| 5 | absolute | XGB_all_features | NARX_MLP_exogenous | 1674 | -0.1498 | -3.1988 | 0.0014 | 0.1040 | 0 |
| 5 | absolute | XGB_all_features | ANN_WTI_4lags | 1674 | -0.0479 | -1.4924 | 0.1358 | 1 | 0 |
| 5 | absolute | XGB_all_features | LSTM_WTI_20step | 1674 | -0.0509 | -1.6827 | 0.0926 | 1 | 0 |
| 5 | absolute | NARX_MLP_exogenous | ANN_WTI_4lags | 1674 | 0.1019 | 2.6962 | 0.0071 | 0.4533 | 0 |
| 5 | absolute | NARX_MLP_exogenous | LSTM_WTI_20step | 1674 | 0.0989 | 2.5966 | 0.0095 | 0.5889 | 0 |
| 5 | absolute | ANN_WTI_4lags | LSTM_WTI_20step | 1674 | -0.0030 | -0.2482 | 0.8040 | 1 | 0 |
| 5 | squared | Persistence | XGB_WTI_only | 1674 | -0.2974 | -1.9339 | 0.0533 | 1 | 0 |
| 5 | squared | Persistence | XGB_all_features | 1674 | 0.1214 | 0.5015 | 0.6161 | 1 | 0 |
| 5 | squared | Persistence | NARX_MLP_exogenous | 1674 | -1.2475 | -3.1957 | 0.0014 | 0.1040 | 0 |
| 5 | squared | Persistence | ANN_WTI_4lags | 1674 | -0.1882 | -1.9334 | 0.0534 | 1 | 0 |
| 5 | squared | Persistence | LSTM_WTI_20step | 1674 | -0.1522 | -2.8663 | 0.0042 | 0.2986 | 0 |
| 5 | squared | XGB_WTI_only | XGB_all_features | 1674 | 0.4187 | 2.0608 | 0.0395 | 1 | 0 |
| 5 | squared | XGB_WTI_only | NARX_MLP_exogenous | 1674 | -0.9502 | -2.2392 | 0.0253 | 1 | 0 |
| 5 | squared | XGB_WTI_only | ANN_WTI_4lags | 1674 | 0.1092 | 0.9243 | 0.3555 | 1 | 0 |
| 5 | squared | XGB_WTI_only | LSTM_WTI_20step | 1674 | 0.1452 | 1.0210 | 0.3074 | 1 | 0 |
| 5 | squared | XGB_all_features | NARX_MLP_exogenous | 1674 | -1.3689 | -2.9615 | 0.0031 | 0.2235 | 0 |
| 5 | squared | XGB_all_features | ANN_WTI_4lags | 1674 | -0.3096 | -1.1910 | 0.2338 | 1 | 0 |
| 5 | squared | XGB_all_features | LSTM_WTI_20step | 1674 | -0.2736 | -1.1643 | 0.2445 | 1 | 0 |
| 5 | squared | NARX_MLP_exogenous | ANN_WTI_4lags | 1674 | 1.0593 | 2.6445 | 0.0083 | 0.5202 | 0 |
| 5 | squared | NARX_MLP_exogenous | LSTM_WTI_20step | 1674 | 1.0953 | 2.7321 | 0.0064 | 0.4261 | 0 |
| 5 | squared | ANN_WTI_4lags | LSTM_WTI_20step | 1674 | 0.0360 | 0.3962 | 0.6920 | 1 | 0 |
| 20 | absolute | Persistence | XGB_WTI_only | 1666 | -0.0886 | -0.6634 | 0.5072 | 1 | 0 |
| 20 | absolute | Persistence | XGB_all_features | 1666 | -0.0367 | -0.3147 | 0.7530 | 1 | 0 |
| 20 | absolute | Persistence | NARX_MLP_exogenous | 1666 | -0.3622 | -3.2242 | 0.0013 | 0.0966 | 0 |
| 20 | absolute | Persistence | ANN_WTI_4lags | 1666 | -0.0313 | -0.3144 | 0.7533 | 1 | 0 |
| 20 | absolute | Persistence | LSTM_WTI_20step | 1666 | -0.0581 | -1.1576 | 0.2472 | 1 | 0 |
| 20 | absolute | XGB_WTI_only | XGB_all_features | 1666 | 0.0519 | 0.4259 | 0.6702 | 1 | 0 |
| 20 | absolute | XGB_WTI_only | NARX_MLP_exogenous | 1666 | -0.2736 | -1.8016 | 0.0718 | 1 | 0 |
| 20 | absolute | XGB_WTI_only | ANN_WTI_4lags | 1666 | 0.0573 | 0.7712 | 0.4407 | 1 | 0 |
| 20 | absolute | XGB_WTI_only | LSTM_WTI_20step | 1666 | 0.0305 | 0.2270 | 0.8205 | 1 | 0 |
| 20 | absolute | XGB_all_features | NARX_MLP_exogenous | 1666 | -0.3256 | -2.4027 | 0.0164 | 0.9502 | 0 |
| 20 | absolute | XGB_all_features | ANN_WTI_4lags | 1666 | 0.0054 | 0.0421 | 0.9664 | 1 | 0 |
| 20 | absolute | XGB_all_features | LSTM_WTI_20step | 1666 | -0.0215 | -0.1595 | 0.8733 | 1 | 0 |
| 20 | absolute | NARX_MLP_exogenous | ANN_WTI_4lags | 1666 | 0.3310 | 2.3703 | 0.0179 | 1 | 0 |
| 20 | absolute | NARX_MLP_exogenous | LSTM_WTI_20step | 1666 | 0.3041 | 2.7424 | 0.0062 | 0.4192 | 0 |
| 20 | absolute | ANN_WTI_4lags | LSTM_WTI_20step | 1666 | -0.0269 | -0.2703 | 0.7870 | 1 | 0 |
| 20 | squared | Persistence | XGB_WTI_only | 1666 | -2.9771 | -1.6068 | 0.1083 | 1 | 0 |
| 20 | squared | Persistence | XGB_all_features | 1666 | -1.0500 | -0.5685 | 0.5697 | 1 | 0 |
| 20 | squared | Persistence | NARX_MLP_exogenous | 1666 | -5.3328 | -3.9440 | 0.0001 | 0.0065 | 1 |
| 20 | squared | Persistence | ANN_WTI_4lags | 1666 | -1.9714 | -1.4820 | 0.1385 | 1 | 0 |
| 20 | squared | Persistence | LSTM_WTI_20step | 1666 | -1.6452 | -2.2362 | 0.0255 | 1 | 0 |
| 20 | squared | XGB_WTI_only | XGB_all_features | 1666 | 1.9271 | 0.8392 | 0.4015 | 1 | 0 |
| 20 | squared | XGB_WTI_only | NARX_MLP_exogenous | 1666 | -2.3557 | -1.2412 | 0.2147 | 1 | 0 |
| 20 | squared | XGB_WTI_only | ANN_WTI_4lags | 1666 | 1.0057 | 0.8676 | 0.3857 | 1 | 0 |
| 20 | squared | XGB_WTI_only | LSTM_WTI_20step | 1666 | 1.3319 | 0.7660 | 0.4438 | 1 | 0 |
| 20 | squared | XGB_all_features | NARX_MLP_exogenous | 1666 | -4.2828 | -2.4008 | 0.0165 | 0.9502 | 0 |
| 20 | squared | XGB_all_features | ANN_WTI_4lags | 1666 | -0.9214 | -0.4021 | 0.6876 | 1 | 0 |
| 20 | squared | XGB_all_features | LSTM_WTI_20step | 1666 | -0.5952 | -0.2707 | 0.7867 | 1 | 0 |
| 20 | squared | NARX_MLP_exogenous | ANN_WTI_4lags | 1666 | 3.3614 | 1.9400 | 0.0525 | 1 | 0 |
| 20 | squared | NARX_MLP_exogenous | LSTM_WTI_20step | 1666 | 3.6876 | 2.5939 | 0.0096 | 0.5889 | 0 |
| 20 | squared | ANN_WTI_4lags | LSTM_WTI_20step | 1666 | 0.3262 | 0.2752 | 0.7832 | 1 | 0 |

## 6. So sánh độ ổn định với Persistence

| horizon | loss | model_vs_persistence | n_seeds | mean_diff_median_over_seeds | mean_diff_min_over_seeds | mean_diff_max_over_seeds | same_direction_seeds | raw_p_lt_0_05_seeds | holm_within_seed_lt_0_05_seeds | median_seed_p_value | min_seed_p_value | max_seed_p_value | seed_averaged_DM_p_value | seed_averaged_DM_p_holm_global | seed_averaged_significant_5pct |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | absolute | XGB_WTI_only | 5 | -0.0068 | -0.0089 | -0.0054 | 5 | 2 | 0 | 0.0625 | 0.0403 | 0.0815 | 0.0535 | 1 | 0 |
| 1 | squared | XGB_WTI_only | 5 | -0.0192 | -0.0245 | -0.0139 | 5 | 0 | 0 | 0.0636 | 0.0504 | 0.1334 | 0.0673 | 1 | 0 |
| 1 | absolute | XGB_all_features | 5 | 0.0003 | -0.0012 | 0.0029 | 3 | 0 | 0 | 0.9250 | 0.4269 | 0.9903 | 0.9080 | 1 | 0 |
| 1 | squared | XGB_all_features | 5 | 0.0087 | 0.0038 | 0.0159 | 5 | 0 | 0 | 0.5160 | 0.1685 | 0.7728 | 0.4848 | 1 | 0 |
| 1 | absolute | NARX_MLP_exogenous | 5 | -0.0876 | -0.1214 | -0.0463 | 5 | 5 | 5 | 0.0000 | 0.0000 | 0.0001 | 0.0000 | 0.0000 | 1 |
| 1 | squared | NARX_MLP_exogenous | 5 | -0.2238 | -0.3243 | -0.1014 | 5 | 5 | 5 | 0.0000 | 0.0000 | 0.0002 | 0.0000 | 0.0000 | 1 |
| 1 | absolute | ANN_WTI_4lags | 5 | -0.0027 | -0.0060 | -0.0008 | 5 | 1 | 0 | 0.1752 | 0.0227 | 0.5713 | 0.0889 | 1 | 0 |
| 1 | squared | ANN_WTI_4lags | 5 | -0.0084 | -0.0092 | -0.0026 | 5 | 0 | 0 | 0.1587 | 0.1056 | 0.4920 | 0.1179 | 1 | 0 |
| 1 | absolute | LSTM_WTI_20step | 5 | -0.0099 | -0.0189 | -0.0051 | 5 | 4 | 0 | 0.0224 | 0.0007 | 0.1404 | 0.0000 | 0.0001 | 1 |
| 1 | squared | LSTM_WTI_20step | 5 | -0.0230 | -0.0489 | -0.0177 | 5 | 5 | 0 | 0.0061 | 0.0009 | 0.0429 | 0.0000 | 0.0000 | 1 |
| 5 | absolute | XGB_WTI_only | 5 | -0.0403 | -0.0453 | -0.0337 | 5 | 1 | 0 | 0.0737 | 0.0488 | 0.1181 | 0.0714 | 1 | 0 |
| 5 | squared | XGB_WTI_only | 5 | -0.2876 | -0.3515 | -0.2497 | 5 | 2 | 0 | 0.0537 | 0.0380 | 0.0899 | 0.0533 | 1 | 0 |
| 5 | absolute | XGB_all_features | 5 | 0.0318 | 0.0064 | 0.0405 | 5 | 0 | 0 | 0.2960 | 0.1631 | 0.8595 | 0.3768 | 1 | 0 |
| 5 | squared | XGB_all_features | 5 | 0.1439 | -0.0504 | 0.2303 | 4 | 0 | 0 | 0.5407 | 0.2906 | 0.8672 | 0.6161 | 1 | 0 |
| 5 | absolute | NARX_MLP_exogenous | 5 | -0.0756 | -0.3426 | -0.0050 | 5 | 4 | 1 | 0.0323 | 0.0005 | 0.7810 | 0.0006 | 0.0469 | 1 |
| 5 | squared | NARX_MLP_exogenous | 5 | -0.5420 | -4.0996 | -0.1827 | 5 | 4 | 1 | 0.0401 | 0.0003 | 0.2136 | 0.0014 | 0.1040 | 0 |
| 5 | absolute | ANN_WTI_4lags | 5 | -0.0213 | -0.0280 | -0.0128 | 5 | 0 | 0 | 0.1574 | 0.0943 | 0.3429 | 0.1523 | 1 | 0 |
| 5 | squared | ANN_WTI_4lags | 5 | -0.1888 | -0.2382 | -0.1440 | 5 | 2 | 0 | 0.0644 | 0.0355 | 0.1070 | 0.0534 | 1 | 0 |
| 5 | absolute | LSTM_WTI_20step | 5 | -0.0244 | -0.0445 | 0.0004 | 4 | 1 | 0 | 0.2326 | 0.0133 | 0.9816 | 0.0108 | 0.6373 | 0 |
| 5 | squared | LSTM_WTI_20step | 5 | -0.1513 | -0.2658 | -0.0245 | 5 | 2 | 0 | 0.2629 | 0.0359 | 0.8445 | 0.0042 | 0.2986 | 0 |
| 20 | absolute | XGB_WTI_only | 5 | -0.0906 | -0.0946 | -0.0782 | 5 | 0 | 0 | 0.5037 | 0.4763 | 0.5553 | 0.5072 | 1 | 0 |
| 20 | squared | XGB_WTI_only | 5 | -3.0159 | -3.0506 | -2.8010 | 5 | 0 | 0 | 0.1044 | 0.0994 | 0.1290 | 0.1083 | 1 | 0 |
| 20 | absolute | XGB_all_features | 5 | -0.0382 | -0.0600 | -0.0198 | 5 | 0 | 0 | 0.7364 | 0.6223 | 0.8751 | 0.7530 | 1 | 0 |
| 20 | squared | XGB_all_features | 5 | -1.0929 | -1.3740 | -0.6186 | 5 | 0 | 0 | 0.5471 | 0.4138 | 0.7721 | 0.5697 | 1 | 0 |
| 20 | absolute | NARX_MLP_exogenous | 5 | -0.3673 | -0.4186 | -0.2962 | 5 | 5 | 1 | 0.0080 | 0.0002 | 0.0275 | 0.0013 | 0.0966 | 0 |
| 20 | squared | NARX_MLP_exogenous | 5 | -5.2448 | -5.8780 | -4.7933 | 5 | 5 | 2 | 0.0014 | 0.0001 | 0.0045 | 0.0001 | 0.0065 | 1 |
| 20 | absolute | ANN_WTI_4lags | 5 | -0.0287 | -0.0695 | 0.0055 | 4 | 0 | 0 | 0.7837 | 0.4923 | 0.9499 | 0.7533 | 1 | 0 |
| 20 | squared | ANN_WTI_4lags | 5 | -1.9864 | -2.5097 | -1.0018 | 5 | 0 | 0 | 0.1581 | 0.0833 | 0.3376 | 0.1385 | 1 | 0 |
| 20 | absolute | LSTM_WTI_20step | 5 | -0.0917 | -0.2181 | 0.0920 | 3 | 1 | 0 | 0.1582 | 0.0102 | 0.4372 | 0.2472 | 1 | 0 |
| 20 | squared | LSTM_WTI_20step | 5 | -2.2604 | -3.5820 | 0.4999 | 4 | 2 | 0 | 0.0612 | 0.0012 | 0.5950 | 0.0255 | 1 | 0 |

## 7. Kết luận và lưu ý

- 10 folds là các cửa sổ theo thời gian, không phải 10 mẫu độc lập; các tập huấn luyện expanding-window chồng lấn.
- Năm seed là các lần khởi tạo/ngẫu nhiên hóa thuật toán trên cùng dữ liệu, không phải năm bộ dữ liệu độc lập.
- Không dùng kiểm định t độc lập trên 10 fold score. Dùng DM-HAC trên chuỗi loss OOF theo thời gian và hiệu chỉnh Holm cho nhiều phép so sánh.
- Kết quả CV này dùng để đánh giá độ ổn định trong giai đoạn development. Giữ holdout bắt đầu tại cutoff tách riêng để đánh giá cuối cùng.
- P-value nhỏ cho thấy khác biệt loss có bằng chứng thống kê; không tự nó chứng minh mô hình ổn định. Độ ổn định cần đánh giá qua độ phân tán và tính nhất quán giữa seeds.
- Directional Accuracy của Persistence là N/A vì baseline dự báo không thay đổi giá, tức dự báo thay đổi bằng 0.
