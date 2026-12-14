# WTI common-budget benchmark

## Purpose
This run compares Persistence, XGBoost (WTI-only), XGBoost (all features), NARX, ANN and LSTM under the same V3.1 forecast-origin holdout and an equal search budget.

## Equal tuning budget
Every learned model uses 2 prespecified candidate configurations and 2 expanding-window validation folds for each horizon. Each candidate is evaluated on the same fold boundaries for a given horizon. The selection metric is mean validation RMSE in delta-price space. Persistence is a fixed no-change baseline and therefore has no tuned parameters.

This is a common-budget rolling-CV tuning design with one untouched final holdout; it is **not** nested outer CV. The CV scores are used for configuration selection, while the final holdout is the main out-of-sample evaluation.

## Forecast targets and features
All learned models directly predict `WTI[t+h] - WTI[t]` for h=1,5,20 and are converted back to price forecasts by adding the origin price. NARX uses four recent WTI lags and all 34 as-of exogenous features; ANN uses four WTI lags; LSTM uses the previous 20 WTI observations. XGBoost is evaluated on the WTI-only and all-feature sets.

## Preprocessing
MLP imputation medians and standardization are fitted on each training fold only. LSTM input and target scaling are fitted on each training fold only; the modest sequence dataset is trained full-batch for CPU practicality. XGBoost receives raw inputs and uses its native missing-value handling. No scaler or imputer is fitted on holdout data.

## Split integrity
The original V3.1 train/calibration/holdout split is retained. Holdout forecast origins start at the first date outside the development period. For each horizon, the last training target precedes the first holdout forecast origin. Calibration remains chronologically after the core tuning period and before the holdout.

## Important limitations
Equal candidate and fold counts standardize the nominal search budget, but not the exact number of floating-point operations or architecture complexity. MLP and LSTM candidate spaces are model-specific. LSTM sequence inputs use the same 20-observation lookback for all horizons. The NARX model here is a direct feed-forward nonlinear autoregressive model with exogenous inputs, not necessarily an exact reproduction of every recursive NARX implementation in the original paper.

MAPE is retained as a diagnostic only because WTI prices include negative and near-zero values. Directional accuracy uses the V3.1 three-class sign definition; the no-change Persistence baseline will naturally have very few directional hits under this definition.

## Outputs
- `metrics_all_models.csv`: all six models and all requested metrics.
- `all_models_test_predictions.csv`: forecast and actual values on common origins.
- `tuning_cv_all_candidates.csv`: candidate/fold scores.
- `tuning_selected_configurations.csv`: selected configurations.
- `tuning_budget_audit.csv`, `run_manifest.json`: reproducibility and budget audit.
- `conformal_results_all_models.csv`, `conformal_predictions_all_models.csv`: nominal 90% split and adaptive intervals.
- `diebold_mariano_all_pairs.csv`: pairwise DM tests and global Holm adjustment.
- `fair_comparison_h*.png`: actual vs all six model forecasts.
