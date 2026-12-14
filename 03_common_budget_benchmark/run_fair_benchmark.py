#!/usr/bin/env python3
"""Common-budget WTI benchmark: Persistence, XGBoost, NARX, ANN and LSTM.

All learnable models use the same number of parameter candidates and expanding
validation folds per horizon. All models are evaluated on the exact V3.1
forecast-origin holdout. Hyperparameters are selected on the development core;
the final untouched holdout is used only once for final metrics and DM tests.
"""
from __future__ import annotations
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import argparse, json, math, random, warnings, platform
from pathlib import Path
from datetime import date, datetime

import numpy as np
import pandas as pd
import sklearn, xgboost, torch
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.exceptions import ConvergenceWarning
from torch import nn

import sys as _sys
from pathlib import Path as _Path
PROJECT_ROOT = _Path(__file__).resolve().parents[2]  # [merge] gốc dự án
_sys.path.insert(0, str(PROJECT_ROOT / 'src' / 'core'))  # [merge] lõi V3.1 dùng chung
import run_experiments as v31

SEED = 42
FULL_CANDIDATES = 3
FULL_FOLDS = 2

# Four XGBoost candidates selected from the V3.1 prespecified search space.
XGB_CONFIGS = [
    {'n_estimators': 120, 'max_depth': 2, 'learning_rate': 0.07,
     'min_child_weight': 3, 'subsample': 0.90, 'colsample_bytree': 0.80,
     'reg_lambda': 3.0, 'reg_alpha': 0.00},
    {'n_estimators': 180, 'max_depth': 3, 'learning_rate': 0.03,
     'min_child_weight': 3, 'subsample': 0.80, 'colsample_bytree': 0.80,
     'reg_lambda': 5.0, 'reg_alpha': 0.10},
    {'n_estimators': 300, 'max_depth': 3, 'learning_rate': 0.02,
     'min_child_weight': 5, 'subsample': 0.90, 'colsample_bytree': 0.90,
     'reg_lambda': 10.0, 'reg_alpha': 0.50},
    {'n_estimators': 250, 'max_depth': 4, 'learning_rate': 0.02,
     'min_child_weight': 8, 'subsample': 0.90, 'colsample_bytree': 0.80,
     'reg_lambda': 10.0, 'reg_alpha': 0.50},
]

# Four MLP candidates; the same grid is applied to NARX and ANN.
MLP_CONFIGS = [
    {'hidden_layer_sizes': (32,), 'alpha': 1e-3, 'learning_rate_init': 1e-3},
    {'hidden_layer_sizes': (32, 16), 'alpha': 1e-3, 'learning_rate_init': 5e-4},
    {'hidden_layer_sizes': (64, 32), 'alpha': 1e-2, 'learning_rate_init': 1e-3},
    {'hidden_layer_sizes': (64, 32), 'alpha': 1e-2, 'learning_rate_init': 5e-4},
]

# Four LSTM candidates; same candidate/fold count as the other model classes.
LSTM_CONFIGS = [
    {'hidden_size': 16, 'epochs': 18, 'lr': 1e-3},
    {'hidden_size': 16, 'epochs': 30, 'lr': 5e-4},
    {'hidden_size': 32, 'epochs': 22, 'lr': 1e-3},
    {'hidden_size': 32, 'epochs': 30, 'lr': 5e-4},
]


def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(1)


def make_mlp(cfg, seed=SEED):
    # Imputation and scaling are fitted inside each training fold only.
    return Pipeline([
        ('imputer', SimpleImputer(strategy='median', keep_empty_features=True)),
        ('scaler', StandardScaler()),
        ('mlp', MLPRegressor(
            hidden_layer_sizes=tuple(cfg['hidden_layer_sizes']),
            activation='relu', solver='adam', alpha=float(cfg['alpha']),
            learning_rate_init=float(cfg['learning_rate_init']),
            max_iter=80, tol=1e-3, n_iter_no_change=10,
            early_stopping=False, shuffle=True, random_state=seed,
            batch_size=512, verbose=False))
    ])


class LSTMRegressor(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=hidden_size,
                            num_layers=1, batch_first=True)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


def fit_lstm_predict(X_train, y_train, X_eval, cfg, seed=SEED):
    """Univariate sequence-to-one LSTM, with train-only normalization."""
    seed_everything(seed)
    X_train = np.asarray(X_train, dtype=float)
    X_eval = np.asarray(X_eval, dtype=float)
    y_train = np.asarray(y_train, dtype=float)
    x_mu, x_sd = float(np.mean(X_train)), float(np.std(X_train))
    y_mu, y_sd = float(np.mean(y_train)), float(np.std(y_train))
    if not np.isfinite(x_sd) or x_sd < 1e-9:
        x_sd = 1.0
    if not np.isfinite(y_sd) or y_sd < 1e-9:
        y_sd = 1.0
    Xtr = ((X_train - x_mu) / x_sd).astype(np.float32)
    Xev = ((X_eval - x_mu) / x_sd).astype(np.float32)
    ytr = ((y_train - y_mu) / y_sd).astype(np.float32)
    # Full-batch training keeps the recurrent benchmark practical on CPU.
    # The training fold is small (roughly 1.4k-2.8k sequences), so one Adam
    # update per epoch is stable and avoids Python/DataLoader overhead.
    tx = torch.from_numpy(Xtr).unsqueeze(-1)
    ty = torch.from_numpy(ytr)
    model = LSTMRegressor(int(cfg['hidden_size']))
    optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg['lr']))
    loss_fn = nn.MSELoss()
    model.train()
    for _ in range(int(cfg['epochs'])):
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(tx), ty)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    model.eval()
    with torch.no_grad():
        pred = model(torch.from_numpy(Xev).unsqueeze(-1)).cpu().numpy()
    return pred.astype(float) * y_sd + y_mu


def make_lstm_sequences(y, origin_indices, window=20):
    seq = np.stack([np.asarray(y[t-window+1:t+1], dtype=float)
                    for t in origin_indices], axis=0)
    if not np.all(np.isfinite(seq)):
        raise ValueError('LSTM sequence contains non-finite values.')
    return seq


def make_xgb(params):
    return xgboost.XGBRegressor(
        objective='reg:squarederror', eval_metric='rmse', tree_method='hist',
        n_jobs=4, random_state=SEED, verbosity=0, **params)


def score_delta(y_true, y_pred):
    err = np.asarray(y_true, float) - np.asarray(y_pred, float)
    return float(np.sqrt(np.mean(err**2))), float(np.mean(np.abs(err)))


def tune_model(model_name, X, y, folds, configs, fit_predict, rows, horizon):
    """Shared candidate x fold budget; selection uses mean validation RMSE."""
    scores = []
    for ci, cfg in enumerate(configs, 1):
        fold_rmse, fold_mae = [], []
        for fi, (itr, iva) in enumerate(folds, 1):
            pred = fit_predict(X[itr], y[itr], X[iva], cfg,
                               seed=SEED + 1000*horizon + 100*ci + fi)
            rmse, mae = score_delta(y[iva], pred)
            fold_rmse.append(rmse)
            fold_mae.append(mae)
            rows.append({
                'horizon': horizon, 'model': model_name, 'candidate': ci,
                'fold': fi, 'n_train': len(itr), 'n_validation': len(iva),
                'RMSE_delta': rmse, 'MAE_delta': mae,
                'params_json': json.dumps(cfg, sort_keys=True),
            })
        scores.append((float(np.mean(fold_rmse)), ci, cfg,
                       float(np.mean(fold_mae)), fold_rmse, fold_mae))
    scores.sort(key=lambda z: (z[0], z[1]))
    best = scores[0]
    return best[2], {
        'horizon': horizon, 'model': model_name,
        'selected_candidate': best[1], 'n_candidates': len(configs),
        'n_folds': len(folds), 'mean_cv_RMSE_delta': best[0],
        'mean_cv_MAE_delta': best[3],
        'selected_params_json': json.dumps(best[2], sort_keys=True),
    }, scores


def fit_predict_xgb(Xtr, ytr, Xev, cfg, seed=SEED):
    model = make_xgb(cfg)
    model.set_params(random_state=int(seed))
    model.fit(Xtr, ytr, verbose=False)
    return model.predict(Xev)


def fit_predict_mlp(Xtr, ytr, Xev, cfg, seed=SEED):
    model = make_mlp(cfg, seed=seed)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', ConvergenceWarning)
        model.fit(Xtr, ytr)
    return model.predict(Xev)


def fit_predict_lstm(Xtr, ytr, Xev, cfg, seed=SEED):
    return fit_lstm_predict(Xtr, ytr, Xev, cfg, seed=seed)


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    out = np.empty(len(p))
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (len(p)-rank)*p[idx]))
        out[idx] = running
    return out


def save_plot(pred_df, horizon, outdir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    sub = pred_df[pred_df.horizon == horizon].copy()
    plt.figure(figsize=(15, 6))
    plt.plot(pd.to_datetime(sub.target_date), sub.actual_price,
             label='Actual', color='black', linewidth=1.5)
    columns = [
        ('persistence_price', 'Persistence'),
        ('xgb_lag_price', 'XGBoost WTI-only'),
        ('xgb_full_price', 'XGBoost all features'),
        ('narx_price', 'NARX'), ('ann_price', 'ANN'), ('lstm_price', 'LSTM')]
    for col, label in columns:
        plt.plot(pd.to_datetime(sub.target_date), sub[col], label=label, linewidth=0.9)
    plt.title(f'WTI actual vs forecasts: horizon {horizon} sessions (common tuning budget)')
    plt.xlabel('Target date')
    plt.ylabel('USD/barrel')
    plt.legend(ncol=3)
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(outdir / f'fair_comparison_h{horizon}.png', dpi=120)
    plt.close()


def main(input_path, reference_dir, outdir, quick_test=False, horizons=None):
    seed_everything()
    horizons = [1, 5, 20] if horizons is None else list(horizons)
    candidates = 2 if quick_test else FULL_CANDIDATES
    n_folds = 2 if quick_test else FULL_FOLDS
    xgb_configs = XGB_CONFIGS[:candidates]
    mlp_configs = MLP_CONFIGS[:candidates]
    lstm_configs = LSTM_CONFIGS[:candidates]
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print('[1/8] Read the original V3.1 workbook and establish the common split...', flush=True)
    tables, audit = v31.read_original_workbook(str(input_path))
    dates, y, features, e2_names, e3_names, raw = v31.build_daily_frame(tables)
    cutoff = int(math.floor(0.8 * len(dates)))
    print(f'      WTI observations={len(y)}; cutoff={dates[cutoff]}; '
          f'candidates/model={candidates}; expanding folds={n_folds}', flush=True)

    reference_dir = Path(reference_dir)
    ref_metrics = pd.read_csv(reference_dir / 'metrics_all_experiments.csv')
    ref_preds = pd.read_csv(reference_dir / 'test_predictions_all_horizons.csv')
    summary_rows, tuning_rows, tuning_summary_rows = [], [], []
    prediction_rows, conformal_rows, conformal_prediction_rows = [], [], []

    print('[2/8] Build common E1-E6 samples and run identical-budget time-series tuning...', flush=True)
    for h in horizons:
        X3, target_prices, origins, target_dates, origin_idx, names3 = v31.supervised_for_horizon(
            dates, y, features, e3_names, h)
        origin_prices = np.asarray(features['wti_lag_0'][origin_idx], dtype=float)
        y_delta = np.asarray(target_prices - origin_prices, dtype=float)
        target_pos = origin_idx + h
        train_mask = target_pos < cutoff
        test_mask = origin_idx >= cutoff
        if not np.any(train_mask) or not np.any(test_mask):
            raise ValueError(f'Empty development/holdout split for h={h}')
        last_train_target = int(np.max(target_pos[train_mask]))
        first_test_origin = int(np.min(origin_idx[test_mask]))
        if last_train_target >= first_test_origin:
            raise AssertionError(f'h={h}: train target crosses first holdout origin')

        # Verify exact V3.1 holdout samples and date ordering.
        ref_h = ref_preds[ref_preds.horizon == h].reset_index(drop=True)
        test_rows = np.where(test_mask)[0]
        if len(ref_h) != len(test_rows):
            raise AssertionError(f'h={h}: reference/test sample count mismatch')
        if (str(origins[test_mask][0]) != str(ref_h.origin_date.iloc[0]) or
                str(target_dates[test_mask][0]) != str(ref_h.target_date.iloc[0])):
            raise AssertionError(f'h={h}: reconstructed forecast dates differ from V3.1')

        Xdev3, Xtest3 = X3[train_mask], X3[test_mask]
        ydev, ytest = y_delta[train_mask], y_delta[test_mask]
        origin_price_dev, origin_price_test = origin_prices[train_mask], origin_prices[test_mask]
        target_price_dev, target_price_test = target_prices[train_mask], target_prices[test_mask]
        origin_dates_dev, origin_dates_test = origins[train_mask], origins[test_mask]
        target_dates_dev, target_dates_test = target_dates[train_mask], target_dates[test_mask]
        cal_start = int(math.floor(0.85 * len(ydev)))
        core_n = cal_start
        Xcore3, Xcal3 = Xdev3[:core_n], Xdev3[core_n:]
        ycore, ycal = ydev[:core_n], ydev[core_n:]
        origin_price_core, origin_price_cal = origin_price_dev[:core_n], origin_price_dev[core_n:]

        # Model input matrices.
        idx_e2 = [names3.index(n) for n in e2_names]
        X2 = X3[:, idx_e2]
        idx_narx = [names3.index(f'wti_lag_{i}') for i in range(4)] + [
            i for i, n in enumerate(names3) if n.startswith('exog_')]
        Xnarx = X3[:, idx_narx]
        idx_ann = [names3.index(f'wti_lag_{i}') for i in range(4)]
        Xann = X3[:, idx_ann]
        Xlstm = make_lstm_sequences(y, origin_idx, window=20)

        model_data = {
            'E2_XGB_WTI_only': (X2[train_mask], X2[test_mask], X2[:core_n], X2[train_mask][core_n:],
                                fit_predict_xgb, xgb_configs),
            'E3_XGB_all_features': (Xdev3, Xtest3, Xcore3, Xdev3[core_n:],
                                    fit_predict_xgb, xgb_configs),
            'NARX_MLP_exogenous': (Xnarx[train_mask], Xnarx[test_mask], Xnarx[train_mask][:core_n],
                                   Xnarx[train_mask][core_n:], fit_predict_mlp, mlp_configs),
            'ANN_WTI_4lags': (Xann[train_mask], Xann[test_mask], Xann[train_mask][:core_n],
                              Xann[train_mask][core_n:], fit_predict_mlp, mlp_configs),
            'LSTM_WTI_20step': (Xlstm[train_mask], Xlstm[test_mask], Xlstm[train_mask][:core_n],
                                Xlstm[train_mask][core_n:], fit_predict_lstm, lstm_configs),
        }

        folds = v31.make_expanding_folds(core_n, n_splits=n_folds,
                                         gap=h, initial_fraction=0.5)
        print(f'      h={h}: core={core_n}; calibration={len(ycal)}; holdout={len(ytest)}; '
              f'common folds={len(folds)}', flush=True)
        best_configs = {}
        for model_name, (Xdev_m, Xtest_m, Xcore_m, Xcal_m, fit_predict, cfgs) in model_data.items():
            best_cfg, best_summary, _ = tune_model(
                model_name, Xcore_m, ycore, folds, cfgs, fit_predict,
                tuning_rows, h)
            best_configs[model_name] = best_cfg
            tuning_summary_rows.append(best_summary)
            print(f'        {model_name}: best CV RMSE(delta)={best_summary["mean_cv_RMSE_delta"]:.4f}; '
                  f'candidate={best_summary["selected_candidate"]}', flush=True)

        # Fit final point models on full development data using selected configs.
        point_predictions = {}
        for model_name, (Xdev_m, Xtest_m, Xcore_m, Xcal_m, fit_predict, cfgs) in model_data.items():
            cfg = best_configs[model_name]
            pred_delta = fit_predict(Xdev_m, ydev, Xtest_m, cfg,
                                     seed=SEED + 10000 + h)
            point_predictions[model_name] = pred_delta
            print(f'        final fit complete: {model_name}', flush=True)

        # Persistence is the zero-change benchmark.
        point_predictions['E1_Persistence'] = np.zeros(len(ytest), dtype=float)
        price_predictions = {
            name: origin_price_test + pred for name, pred in point_predictions.items()
        }

        # Metrics on reconstructed price-level forecasts.
        train_price_series = y[:cutoff]
        ordered_models = ['E1_Persistence', 'E2_XGB_WTI_only', 'E3_XGB_all_features',
                          'NARX_MLP_exogenous', 'ANN_WTI_4lags', 'LSTM_WTI_20step']
        for model_name in ordered_models:
            pred_price = price_predictions[model_name]
            met = v31.metrics(target_price_test, pred_price, origin_price_test, train_price_series)
            cfg = best_configs.get(model_name, {})
            summary_rows.append({
                'horizon': h, 'experiment': model_name,
                'target_space': 'price_level_reconstructed_from_delta',
                'n_test': len(ytest), **met,
                'selected_params_json': json.dumps(cfg, sort_keys=True) if cfg else '{}',
                'tuning_candidates': candidates if model_name != 'E1_Persistence' else 0,
                'tuning_folds': n_folds if model_name != 'E1_Persistence' else 0,
            })

        # Train-only conformal calibration: fit calibrator on core, score on later calibration.
        for model_name in ordered_models:
            if model_name == 'E1_Persistence':
                cal_pred = np.zeros(len(ycal), dtype=float)
                test_pred = np.zeros(len(ytest), dtype=float)
                cfg = None
            else:
                _, _, Xcore_m, Xcal_m, fit_predict, _ = model_data[model_name]
                cfg = best_configs[model_name]
                # Fit once on the core and predict calibration + holdout together.
                # This is equivalent to fitting two deterministic copies, but saves
                # a second expensive LSTM/MLP/XGBoost training run. Calibration rows
                # remain prediction-only and are never used to fit this model.
                Xtest_m = model_data[model_name][1]
                X_eval = np.concatenate([Xcal_m, Xtest_m], axis=0)
                eval_pred = fit_predict(Xcore_m, ycore, X_eval, cfg,
                                        seed=SEED + 20000 + h)
                cal_pred = eval_pred[:len(ycal)]
                test_pred = eval_pred[len(ycal):]
            print(f'        conformal model fit complete: {model_name}', flush=True)
            abs_cal = np.abs(ycal - cal_pred)
            q = v31.conformal_quantile(abs_cal, v31.ALPHA)
            split_low = origin_price_test + test_pred - q
            split_high = origin_price_test + test_pred + q
            adapt_low_d, adapt_high_d, adapt_q = v31.adaptive_time_series_conformal(
                abs_cal, ytest, test_pred, h, v31.ALPHA, max_window=500)
            adapt_low = origin_price_test + adapt_low_d
            adapt_high = origin_price_test + adapt_high_d
            conformal_rows.append({
                'horizon': h, 'model': model_name, 'nominal_coverage_pct': 90.0,
                'n_calibration': len(ycal), 'n_test': len(ytest),
                'split_q90_USD_bbl': q,
                'split_coverage_pct': float(np.mean((target_price_test >= split_low) &
                                                    (target_price_test <= split_high))*100),
                'split_mean_width_USD_bbl': float(np.mean(split_high-split_low)),
                'adaptive_coverage_pct': float(np.mean((target_price_test >= adapt_low) &
                                                       (target_price_test <= adapt_high))*100),
                'adaptive_mean_width_USD_bbl': float(np.mean(adapt_high-adapt_low)),
                'adaptive_q_mean_USD_bbl': float(np.mean(adapt_q)),
                'best_params_json': json.dumps(cfg, sort_keys=True) if cfg else '{}',
            })
            for j in range(len(ytest)):
                conformal_prediction_rows.append({
                    'horizon': h, 'model': model_name,
                    'origin_date': origin_dates_test[j], 'target_date': target_dates_test[j],
                    'actual_price': target_price_test[j],
                    'point_prediction_price': price_predictions[model_name][j],
                    'split_lower': split_low[j], 'split_upper': split_high[j],
                    'adaptive_lower': adapt_low[j], 'adaptive_upper': adapt_high[j],
                    'adaptive_q': adapt_q[j],
                })

        # One row per identical origin/target across all six models.
        for j in range(len(ytest)):
            row = {
                'horizon': h, 'origin_date': origin_dates_test[j],
                'target_date': target_dates_test[j],
                'origin_price': origin_price_test[j],
                'actual_price': target_price_test[j], 'actual_delta': ytest[j],
            }
            col_map = {
                'E1_Persistence': ('persistence_delta', 'persistence_price'),
                'E2_XGB_WTI_only': ('xgb_lag_delta', 'xgb_lag_price'),
                'E3_XGB_all_features': ('xgb_full_delta', 'xgb_full_price'),
                'NARX_MLP_exogenous': ('narx_delta', 'narx_price'),
                'ANN_WTI_4lags': ('ann_delta', 'ann_price'),
                'LSTM_WTI_20step': ('lstm_delta', 'lstm_price'),
            }
            for name, (dcol, pcol) in col_map.items():
                row[dcol] = point_predictions[name][j]
                row[pcol] = price_predictions[name][j]
            prediction_rows.append(row)

    # Compose all outputs.
    summary = pd.DataFrame(summary_rows)
    preds = pd.DataFrame(prediction_rows)
    summary.to_csv(outdir/'metrics_all_models.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame([r for r in summary_rows if r['experiment'] not in ('E1_Persistence',)]).to_csv(
        outdir/'learned_models_metrics.csv', index=False, encoding='utf-8-sig')
    preds.to_csv(outdir/'all_models_test_predictions.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(tuning_rows).to_csv(outdir/'tuning_cv_all_candidates.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(tuning_summary_rows).to_csv(outdir/'tuning_selected_configurations.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(conformal_rows).to_csv(outdir/'conformal_results_all_models.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(conformal_prediction_rows).to_csv(outdir/'conformal_predictions_all_models.csv', index=False, encoding='utf-8-sig')

    # Pairwise DM test: 15 pairs x 2 loss functions x 3 horizons = up to 90 tests.
    dm_rows = []
    pred_columns = {
        'E1_Persistence': 'persistence_price',
        'E2_XGB_WTI_only': 'xgb_lag_price',
        'E3_XGB_all_features': 'xgb_full_price',
        'NARX_MLP_exogenous': 'narx_price',
        'ANN_WTI_4lags': 'ann_price',
        'LSTM_WTI_20step': 'lstm_price',
    }
    for h in horizons:
        sub = preds[preds.horizon == h]
        actual = sub.actual_price.to_numpy(float)
        names = list(pred_columns)
        for loss in ['MAE', 'MSE']:
            for i in range(len(names)):
                for j in range(i+1, len(names)):
                    a, b = names[i], names[j]
                    result = v31.dm_hac(actual, sub[pred_columns[a]].to_numpy(float),
                                        sub[pred_columns[b]].to_numpy(float), h, loss,
                                        hac_lag=max(5, h-1))
                    dm_rows.append({'horizon': h, 'model_A': a, 'model_B': b,
                                    'loss': loss, **result})
    if dm_rows:
        adjusted = holm([r['p_value'] for r in dm_rows])
        for row, p_adj in zip(dm_rows, adjusted):
            row['p_holm_global'] = float(p_adj)
    pd.DataFrame(dm_rows).to_csv(outdir/'diebold_mariano_all_pairs.csv',
                                 index=False, encoding='utf-8-sig')

    # Audit and explicit tuning-budget record is written before plotting so
    # core numerical outputs remain fully documented even if a renderer fails.
    budget_rows = []
    for h in horizons:
        for model_name in ['E2_XGB_WTI_only', 'E3_XGB_all_features',
                           'NARX_MLP_exogenous', 'ANN_WTI_4lags', 'LSTM_WTI_20step']:
            budget_rows.append({
                'horizon': h, 'model': model_name,
                'candidate_count': candidates, 'expanding_folds': n_folds,
                'candidate_fold_fits': candidates*n_folds,
                'selection_metric': 'mean expanding-validation RMSE in delta-price space',
                'seed': SEED,
            })
    pd.DataFrame(budget_rows).to_csv(outdir/'tuning_budget_audit.csv',
                                     index=False, encoding='utf-8-sig')
    manifest = {
        'mode': 'quick_test_NOT_FOR_FINAL_REPORT' if quick_test else 'full_common_budget',
        'horizons': horizons, 'candidate_count_per_learned_model': candidates,
        'expanding_folds_per_horizon': n_folds,
        'candidate_fold_fits_per_learned_model_per_horizon': candidates*n_folds,
        'same_candidate_count_and_fold_count': True,
        'same_forecast_origin_holdout_as_v3_1': True,
        'selection_metric': 'mean validation RMSE of delta price',
        'holdout_used_for_tuning': False,
        'versions': {'python': platform.python_version(), 'numpy': np.__version__,
                     'pandas': pd.__version__, 'scikit_learn': sklearn.__version__,
                     'xgboost': xgboost.__version__, 'torch': torch.__version__},
        'seed': SEED,
    }
    (outdir/'run_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')

    note = f'''# WTI common-budget benchmark

## Purpose
This run compares Persistence, XGBoost (WTI-only), XGBoost (all features), NARX, ANN and LSTM under the same V3.1 forecast-origin holdout and an equal search budget.

## Equal tuning budget
Every learned model uses {candidates} prespecified candidate configurations and {n_folds} expanding-window validation folds for each horizon. Each candidate is evaluated on the same fold boundaries for a given horizon. The selection metric is mean validation RMSE in delta-price space. Persistence is a fixed no-change baseline and therefore has no tuned parameters.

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
'''
    (outdir/'methods_common_budget_vi.md').write_text(note, encoding='utf-8')

    print('[7/8] Saving forecast comparison plots...', flush=True)
    plot_errors = []
    for h in horizons:
        try:
            save_plot(preds, h, outdir)
            print(f'        plot saved: horizon {h}', flush=True)
        except Exception as exc:
            plot_errors.append({'horizon': h, 'error': repr(exc)})
            warnings.warn(f'Plot for horizon {h} skipped: {exc}')
    if plot_errors:
        pd.DataFrame(plot_errors).to_csv(outdir/'plot_errors.csv', index=False, encoding='utf-8-sig')

    print('[8/8] Common-budget benchmark complete.', flush=True)
    print(summary[['horizon', 'experiment', 'MAE', 'RMSE', 'R2', 'n_test']].to_string(index=False))
    print('Outputs:', outdir.resolve(), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', default=str(PROJECT_ROOT / 'data' / 'raw' / 'dataset.xlsx'))
    parser.add_argument('--reference', default=str(PROJECT_ROOT / 'experiments' / '01_point_forecast_v31' / 'results'))
    parser.add_argument('--output', default=str(PROJECT_ROOT / 'experiments' / '03_common_budget_benchmark' / 'results_new_run'))
    parser.add_argument('--quick-test', action='store_true',
                        help='Use only 2 candidates x 2 folds; NOT for final report.')
    parser.add_argument('--horizon', type=int, choices=[1, 5, 20], action='append', default=None)
    args = parser.parse_args()
    main(args.input, args.reference, args.output, args.quick_test, args.horizon)
