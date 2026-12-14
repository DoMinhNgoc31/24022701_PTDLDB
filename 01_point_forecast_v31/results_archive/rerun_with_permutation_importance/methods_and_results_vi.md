# WTI V3.1: direct price-change forecasting with strict rolling-origin holdout

## Data
- Source: original workbook `dataset(1).xlsx`; the normalized `dataused.xlsx` is not used.
- Target source: daily WTI from sheet `crude oil`, 4215 observations, 2006-10-16 to 2023-07-24.
- Exogenous columns aligned: 34. Values are the last recorded observation on or before the previous WTI session. No backward fill is used.
- Release timestamps are absent for macro/annual features; the as-of rule alone cannot prove public availability at the forecast time.

## Target and experiments
- V3 predicts the absolute h-session price change: `delta_t_h = WTI[t+h] - WTI[t]`.
- Reconstructed forecast: `WTI_hat[t+h] = WTI[t] + delta_hat_t_h`.
- E1 Persistence predicts zero price change, equivalent to carrying forward the latest WTI close.
- E2 XGBoost uses WTI lags, rolling statistics and absolute price differences.
- E3 adds all available workbook exogenous variables and target-date calendar indicators.
- Horizons are 1, 5 and 20 WTI trading sessions. All point metrics and DM tests are computed on reconstructed WTI price levels, in USD/barrel.
- MAPE is diagnostic only because negative and near-zero WTI observations make the usual percentage interpretation unreliable.

## Validation
- The 80% date boundary defines development labels: training samples must have target positions strictly before the boundary.
- Strict rolling-origin holdout: test forecasts are included only when their forecast origin is on or after the first date outside development. This purges the initial h pre-boundary origins for each horizon, so no final model is evaluated using training labels that occur after its forecast origin. Test counts therefore differ by horizon.
- The latest 15% of development is reserved for conformal calibration. The remaining core is used for model selection.
- Nested validation uses 4 outer expanding-window folds and 3 inner expanding-window folds. Inner folds select hyperparameters; each outer validation block assesses the selection procedure and is not used to tune its own model.
- For the final holdout models, the prespecified grid has 8 candidates and 10 expanding-window folds. The selected configuration is refit on the full development period, whose latest target is before the first holdout forecast origin.
- Nested outer blocks provide a less selection-biased model-selection estimate than reporting the same CV folds used for tuning. They are still within the development period; the final holdout remains the primary out-of-sample test.
- Primary Diebold-Mariano tests use Newey-West/Bartlett HAC with at least five lags (or h-1 when larger), plus HLN finite-sample adjustment. Sensitivity checks include conventional h-1, 5 and 10 lags, with Holm correction.

## Explainability
- Permutation feature importance (Hamouda, Arfaoui and Naeem 2025, Sec. IV.C, eq. 22-23) is computed before SHAP for the E3 XGBoost model at h=1, 5 and 20 on the holdout: FI = MAE after shuffling an input (or a whole feature family, shuffled jointly) divided by the original MAE of the predicted delta price. FI near 1 means no reliance, FI above 1 means the model relies on the input. Medians and 5-95% ranges over repeated shuffles are in `permutation_importance_features.csv`, `permutation_importance_groups.csv` and `permutation_importance_h*.png`. It measures reliance of the fitted model, not causal impact; shuffling breaks time-series dependence and creates unrealistic combinations for correlated inputs, so family-level FI is more reliable than single-feature FI.
- SHAP explains the XGBoost model output `predicted delta price`, not the WTI price level directly. SHAP values are in USD/barrel contribution to the predicted change.
- Global SHAP uses all h=1 holdout observations. Interactions use up to 120 evenly spaced holdout observations spanning the chronology.
- SHAP is an explanation of model associations, not causal effects.

## Prediction intervals
- Split conformal calibration uses absolute residuals in delta space; adding the origin price translates intervals back to price space.
- Adaptive prequential recalibration adds an h-step residual only after its target is observable. It is not a guarantee of nominal coverage under serial dependence or regime shifts; actual coverage and interval width are reported.

## Limitations
- Missing official release timestamps can leave residual point-in-time availability uncertainty for macro/annual variables.
- Nested folds share expanding training histories; their metrics are descriptive estimates, not independent replications.
- This project compares Persistence and XGBoost only. NARX, ANN and LSTM from the reference paper have not been rerun under identical conditions.

## Reproduction
- Full run: `python run_experiments.py --output results_v3_1`
- Smoke run: `python run_experiments.py --quick-test --skip-shap --output results_v3_1_smoke`
- Workbook check: `python run_experiments.py --check-only`
