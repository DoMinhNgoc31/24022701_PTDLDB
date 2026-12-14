# WTI V3.1 neural benchmark extension

## Purpose
NARX, ANN and LSTM were rerun on the exact V3.1 origin-time split and the same direct targets `delta = WTI[t+h] - WTI[t]`, for h=1,5,20. All final reported point metrics are calculated on reconstructed WTI price levels, matching V3.1.

## Model definitions
- NARX_MLP_exogenous: feed-forward nonlinear autoregressive-with-exogenous-inputs network. Inputs are the four most recent WTI observations (`wti_lag_0..3`) plus all 34 V3.1 as-of exogenous variables. Direct h-step delta target.
- ANN_WTI_4lags: feed-forward ANN using only the four most recent WTI observations; no external variables. Direct h-step delta target.
- LSTM_WTI_20step: univariate sequence-to-one LSTM using the last 20 WTI closes at each forecast origin. Direct h-step delta target.

## Preprocessing / leakage control
- Same raw workbook, as-of alignment, WTI dates, development cutoff, calibration segment and forecast-origin holdout as V3.1.
- Missing NARX exogenous inputs are median-imputed with medians fit on each fold's training rows only. StandardScaler is also fit inside each fold's training partition only. ANN uses the same train-only scaler pipeline; LSTM input and target standardization are calculated on the training fold only.
- No random train/test shuffle. Tuning uses 2 expanding-window folds with a gap equal to the forecast horizon. Hyperparameters are selected only on the V3.1 core period. Final point models are refit on the full development period.
- Conformal calibration models are fit on the core period and calibrated on the chronologically later calibration period, matching the logic used by V3.1.

## Important comparability note
These are controlled reruns under the V3.1 evaluation protocol, not a byte-for-byte reproduction of the original paper's R implementation. In particular, the original supplied R script normalized some full samples before splitting and used ordinary random 5-fold CV. Those choices were not repeated because the purpose here is a leakage-controlled, common-split benchmark. The architecture/input definitions follow the model descriptions in the supplied paper/script, while using the same V3.1 direct-delta targets and strict holdout.

## Output files
- `metrics_all_models.csv`: V3.1 Persistence/XGBoost rows plus new neural rows.
- `neural_models_metrics.csv`: NARX, ANN, LSTM metrics.
- `all_models_test_predictions.csv`: all models on identical test origins.
- `neural_tuning_cv.csv`: expanding-window tuning scores and selected configurations.
- `neural_conformal_results.csv`, `neural_conformal_predictions.csv`: nominal 90% split/adaptive intervals for the new neural models.
- `all_models_diebold_mariano.csv`: pairwise DM tests with global Holm adjustment.
- `comparison_actual_predicted_h*.png`: actual vs all model forecasts.
