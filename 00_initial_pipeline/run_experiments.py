#!/usr/bin/env python3
"""Leakage-aware WTI forecasting experiments with XGBoost, SHAP and conformal intervals.

Input: author's dataset.xlsx or dataused.xlsx (single merged sheet or multi-sheet workbook).
The script deliberately does NOT back-fill missing values. External variables are shifted
back one observation so that a forecast made at time t uses information available no later
than the previous observed date. Verify release-date alignment for low-frequency variables.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import warnings
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.compose import TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

DATE_ALIASES = {"date", "datetime", "timestamp", "ds", "time"}
TARGET_ALIASES = ["wti", "wti_spot", "wti_price", "oil", "oil_price", "crude_oil"]


def norm_name(value: object) -> str:
    s = str(value).strip().lower()
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s


def find_date_col(df: pd.DataFrame) -> Optional[str]:
    for col in df.columns:
        if norm_name(col) in DATE_ALIASES:
            return col
    # Fall back to a column that parses as dates for most non-null rows.
    for col in df.columns:
        parsed = pd.to_datetime(df[col], errors="coerce")
        nonnull = df[col].notna().sum()
        if nonnull >= 5 and parsed.notna().sum() / max(nonnull, 1) > 0.8:
            return col
    return None


def read_author_workbook(path: Path, target: str = "wti") -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Read all date-indexed sheets and outer-join them on date, preserving sheet audits."""
    sheets = pd.read_excel(path, sheet_name=None)
    usable: List[Tuple[str, pd.DataFrame]] = []
    audit_rows = []
    for sheet_name, raw in sheets.items():
        frame = raw.copy()
        date_col = find_date_col(frame)
        if date_col is None:
            audit_rows.append({"sheet": sheet_name, "rows": len(frame), "columns": len(frame.columns),
                               "date_column": None, "date_min": None, "date_max": None,
                               "status": "skipped_no_date_column"})
            continue
        frame = frame.rename(columns={date_col: "date"})
        frame["date"] = pd.to_datetime(frame["date"], errors="coerce").dt.tz_localize(None)
        frame = frame.dropna(subset=["date"]).sort_values("date")
        frame.columns = ["date"] + [norm_name(c) for c in frame.columns if c != "date"]
        # Keep last observation if a source sheet contains duplicate dates.
        frame = frame.groupby("date", as_index=False).last()
        for col in frame.columns:
            if col != "date":
                frame[col] = pd.to_numeric(frame[col], errors="coerce")
        audit_rows.append({"sheet": sheet_name, "rows": len(frame), "columns": len(frame.columns),
                           "date_column": date_col,
                           "date_min": frame["date"].min().date().isoformat() if len(frame) else None,
                           "date_max": frame["date"].max().date().isoformat() if len(frame) else None,
                           "status": "used"})
        usable.append((sheet_name, frame))

    if not usable:
        raise ValueError("Không tìm thấy sheet nào có cột ngày hợp lệ. Hãy kiểm tra workbook và tên cột date.")

    merged = usable[0][1]
    for sheet_name, frame in usable[1:]:
        # Avoid silently overwriting variables with the same name across sheets.
        duplicate_cols = (set(merged.columns) & set(frame.columns)) - {"date"}
        if duplicate_cols:
            frame = frame.rename(columns={c: f"{c}_{norm_name(sheet_name)}" for c in duplicate_cols})
        merged = merged.merge(frame, on="date", how="outer", validate="one_to_one")

    merged = merged.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    target_norm = norm_name(target)
    if target_norm not in merged.columns:
        matches = [c for c in merged.columns if c == target_norm or c.startswith(target_norm + "_")]
        if not matches:
            # Try common aliases only when explicit target name is not present.
            matches = [c for alias in TARGET_ALIASES for c in merged.columns if c == alias]
        if not matches:
            raise ValueError(
                f"Không tìm thấy cột mục tiêu '{target}'. Các cột hiện có: {list(merged.columns)}"
            )
        target_norm = matches[0]
    audit = pd.DataFrame(audit_rows)
    return merged, audit


def add_features(panel: pd.DataFrame, target: str) -> Tuple[pd.DataFrame, List[str], List[str]]:
    """Build strictly historical WTI lags/rolling features and lag exogenous variables."""
    df = panel.copy().sort_values("date").reset_index(drop=True)
    y = pd.to_numeric(df[target], errors="coerce")
    feat = pd.DataFrame({"date": df["date"], "current_price": y})

    for lag in [0, 1, 2, 3, 5, 10, 20]:
        feat[f"wti_lag_{lag}"] = y.shift(lag)
    returns = y.pct_change(fill_method=None)
    feat["wti_return_1"] = returns.shift(0)
    feat["wti_return_5"] = (y / y.shift(5) - 1.0)
    for win in [5, 10, 20]:
        feat[f"wti_roll_mean_{win}"] = y.rolling(win, min_periods=win).mean()
        feat[f"wti_roll_std_{win}"] = y.rolling(win, min_periods=win).std()

    # External variables are shifted one available observation to avoid using same-row releases.
    exog_cols = []
    exclude = {"date", target}
    for col in df.columns:
        if col in exclude:
            continue
        values = pd.to_numeric(df[col], errors="coerce")
        if values.notna().sum() < max(20, int(0.05 * len(df))) or values.nunique(dropna=True) <= 1:
            continue
        safe_col = norm_name(col)
        feat[f"x_{safe_col}"] = values.shift(1)
        exog_cols.append(f"x_{safe_col}")

    # Calendar features are known at forecast origin.
    dates = pd.to_datetime(feat["date"])
    feat["month_sin"] = np.sin(2 * np.pi * dates.dt.month / 12.0)
    feat["month_cos"] = np.cos(2 * np.pi * dates.dt.month / 12.0)
    feat["weekday_sin"] = np.sin(2 * np.pi * dates.dt.dayofweek / 7.0)
    feat["weekday_cos"] = np.cos(2 * np.pi * dates.dt.dayofweek / 7.0)

    lag_cols = [c for c in feat.columns if c.startswith("wti_lag_") or c.startswith("wti_return_") or c.startswith("wti_roll_")]
    return feat, lag_cols, exog_cols


def make_supervised(features: pd.DataFrame, target_series: pd.Series, horizon: int) -> pd.DataFrame:
    frame = features.copy()
    frame["target_date"] = frame["date"].shift(-horizon)
    frame["y_true"] = pd.to_numeric(target_series, errors="coerce").shift(-horizon)
    frame["origin_price"] = pd.to_numeric(target_series, errors="coerce")
    frame = frame.dropna(subset=["target_date", "y_true", "origin_price"]).reset_index(drop=True)
    # Keep rows with at least one usable feature; imputation is fitted on training data only.
    feature_cols = [c for c in frame.columns if c not in {"date", "target_date", "y_true", "origin_price"}]
    nonempty = [c for c in feature_cols if frame[c].notna().any() and frame[c].nunique(dropna=True) > 1]
    frame = frame[["date", "target_date", "y_true", "origin_price"] + nonempty]
    return frame


def metric_bundle(y_true: np.ndarray, y_pred: np.ndarray, origin: np.ndarray,
                  train_y: np.ndarray, horizon: int, lower: Optional[np.ndarray] = None,
                  upper: Optional[np.ndarray] = None) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    origin = np.asarray(origin, dtype=float)
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred)) if len(y_true) > 1 else np.nan
    nonzero = np.abs(y_true) > 1e-8
    mape = float(np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero])) * 100) if nonzero.any() else np.nan
    scale = np.mean(np.abs(train_y[horizon:] - train_y[:-horizon])) if len(train_y) > horizon else np.mean(np.abs(np.diff(train_y)))
    mase = float(mae / scale) if scale and np.isfinite(scale) else np.nan
    true_dir = np.sign(y_true - origin)
    pred_dir = np.sign(y_pred - origin)
    da = float(np.mean(true_dir == pred_dir) * 100)
    out = {"MAE": mae, "RMSE": rmse, "R2": r2, "MAPE_pct": mape,
           "MASE": mase, "Directional_Accuracy_pct": da}
    if lower is not None and upper is not None:
        out["PI_coverage_pct"] = float(np.mean((y_true >= lower) & (y_true <= upper)) * 100)
        out["PI_mean_width"] = float(np.mean(upper - lower))
    return out


def make_pipeline(seed: int) -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("model", XGBRegressor(
            objective="reg:squarederror", eval_metric="rmse", random_state=seed,
            n_jobs=-1, tree_method="hist", verbosity=0
        ))
    ])


def tune_xgb(X_train: pd.DataFrame, y_train: np.ndarray, seed: int, n_iter: int, cv_splits: int):
    pipe = make_pipeline(seed)
    params = {
        "model__n_estimators": [250, 400, 600, 800],
        "model__max_depth": [2, 3, 4, 5, 6],
        "model__learning_rate": [0.01, 0.03, 0.05, 0.08, 0.1],
        "model__subsample": [0.7, 0.85, 1.0],
        "model__colsample_bytree": [0.6, 0.8, 1.0],
        "model__min_child_weight": [1, 3, 5, 8],
        "model__reg_alpha": [0.0, 0.05, 0.2, 0.5],
        "model__reg_lambda": [1.0, 3.0, 5.0, 10.0],
    }
    tscv = TimeSeriesSplit(n_splits=cv_splits)
    search = RandomizedSearchCV(
        pipe, param_distributions=params, n_iter=n_iter,
        scoring="neg_root_mean_squared_error", cv=tscv,
        random_state=seed, n_jobs=1, refit=True, verbose=0,
        error_score="raise"
    )
    search.fit(X_train, y_train)
    return search.best_estimator_, search.best_params_, float(-search.best_score_)


def group_name(feature: str) -> str:
    s = feature.lower()
    if s.startswith("wti_") or "current_price" in s:
        return "Past_WTI_and_price_dynamics"
    if any(k in s for k in ["solar", "wind", "hydro", "bioenergy", "geothermal", "lcoe", "renewable", "patent", "marine"]):
        return "Renewable_energy_and_technology"
    if any(k in s for k in ["gr", "gpr", "geopolitical", "epi", "uncertainty"]):
        return "Political_and_geopolitical"
    if any(k in s for k in ["co2", "temp", "carbon", "emission"]):
        return "Environmental"
    if any(k in s for k in ["coal", "gas", "gp_"]):
        return "Other_energy_commodities"
    if any(k in s for k in ["tb", "lty", "infl", "m2", "ipi", "ump", "eeph", "gop", "gipio", "srv", "dxy", "vix", "ovx", "inventory", "production", "rig"]):
        return "Macroeconomic_and_oil_fundamentals"
    if "month_" in s or "weekday_" in s:
        return "Calendar_and_seasonality"
    return "Other_exogenous_features"


def save_shap_outputs(model: Pipeline, X_train: pd.DataFrame, X_test: pd.DataFrame,
                      test_meta: pd.DataFrame, out_dir: Path, seed: int,
                      stability_seeds: Iterable[int]) -> None:
    import shap

    shap_dir = out_dir / "xai"
    shap_dir.mkdir(parents=True, exist_ok=True)
    imputer = model.named_steps["imputer"]
    tree_model = model.named_steps["model"]
    # Global SHAP on a chronologically spread, held-out test sample.
    n_sample = min(600, len(X_test))
    indices = np.linspace(0, len(X_test) - 1, n_sample, dtype=int)
    X_sample_raw = X_test.iloc[indices].copy()
    X_sample = pd.DataFrame(imputer.transform(X_sample_raw), columns=X_test.columns, index=X_sample_raw.index)
    explainer = shap.TreeExplainer(tree_model)
    values = explainer.shap_values(X_sample)
    if isinstance(values, list):
        values = values[0]
    values = np.asarray(values)

    importance = pd.DataFrame({
        "feature": X_sample.columns,
        "mean_abs_shap": np.mean(np.abs(values), axis=0),
        "mean_shap": np.mean(values, axis=0),
    }).sort_values("mean_abs_shap", ascending=False)
    importance.to_csv(shap_dir / "shap_global_importance.csv", index=False)

    grouped = importance.copy()
    grouped["group"] = grouped["feature"].map(group_name)
    grouped = grouped.groupby("group", as_index=False).agg(
        mean_abs_shap_sum=("mean_abs_shap", "sum"),
        feature_count=("feature", "count")
    ).sort_values("mean_abs_shap_sum", ascending=False)
    grouped.to_csv(shap_dir / "shap_group_importance.csv", index=False)

    plt.figure()
    shap.summary_plot(values, X_sample, show=False, max_display=20)
    plt.tight_layout()
    plt.savefig(shap_dir / "shap_beeswarm.png", dpi=220, bbox_inches="tight")
    plt.close("all")

    plt.figure()
    shap.summary_plot(values, X_sample, plot_type="bar", show=False, max_display=20)
    plt.tight_layout()
    plt.savefig(shap_dir / "shap_bar.png", dpi=220, bbox_inches="tight")
    plt.close("all")

    # Local explanation for the largest absolute test error.
    test_pred = model.predict(X_test)
    actual = test_meta["y_true"].to_numpy()
    local_idx = int(np.argmax(np.abs(actual - test_pred)))
    local_raw = X_test.iloc[[local_idx]]
    local_x = pd.DataFrame(imputer.transform(local_raw), columns=X_test.columns)
    local_values = explainer.shap_values(local_x)
    if isinstance(local_values, list):
        local_values = local_values[0]
    base = explainer.expected_value
    if isinstance(base, (list, np.ndarray)):
        base = np.asarray(base).reshape(-1)[0]
    exp = shap.Explanation(
        values=np.asarray(local_values).reshape(-1), base_values=float(base),
        data=local_x.iloc[0].to_numpy(), feature_names=list(local_x.columns)
    )
    shap.plots.waterfall(exp, max_display=15, show=False)
    plt.gcf().set_size_inches(10, 6)
    plt.savefig(shap_dir / "shap_local_worst_error.png", dpi=220, bbox_inches="tight")
    plt.close("all")

    # Explain feature-group contributions in distinct market periods (descriptive attribution).
    seg = test_meta["target_date"].reset_index(drop=True)
    period = np.where(seg < pd.Timestamp("2020-03-11"), "Pre_COVID",
             np.where(seg < pd.Timestamp("2022-02-24"), "COVID_to_war", "Post_war_start"))
    period_rows = []
    for label in pd.unique(period):
        mask = period == label
        if mask.sum() < 5:
            continue
        local_values = values[mask[indices] if len(mask) > len(indices) else np.arange(mask.sum())] if False else None
        # Align period labels with the sampled rows used for global SHAP.
        sampled_dates = test_meta.iloc[indices]["target_date"].reset_index(drop=True)
        sampled_periods = np.where(sampled_dates < pd.Timestamp("2020-03-11"), "Pre_COVID",
                          np.where(sampled_dates < pd.Timestamp("2022-02-24"), "COVID_to_war", "Post_war_start"))
        p_mask = sampled_periods == label
        if p_mask.sum() == 0:
            continue
        for j, feat in enumerate(X_sample.columns):
            period_rows.append({"period": label, "feature": feat,
                                "mean_abs_shap": float(np.mean(np.abs(values[p_mask, j]))),
                                "mean_shap": float(np.mean(values[p_mask, j]))})
    if period_rows:
        pd.DataFrame(period_rows).to_csv(shap_dir / "shap_by_market_period.csv", index=False)

    # SHAP interaction values on a small sample to keep computation practical.
    inter_n = min(120, len(X_sample))
    try:
        inter_values = explainer.shap_interaction_values(X_sample.iloc[:inter_n])
        inter_values = np.asarray(inter_values)
        inter_matrix = np.mean(np.abs(inter_values), axis=0)
        np.fill_diagonal(inter_matrix, 0.0)
        interaction_df = pd.DataFrame(inter_matrix, index=X_sample.columns, columns=X_sample.columns)
        interaction_df.to_csv(shap_dir / "shap_interaction_matrix.csv")
        pairs = []
        for i in range(len(X_sample.columns)):
            for j in range(i + 1, len(X_sample.columns)):
                pairs.append((X_sample.columns[i], X_sample.columns[j], inter_matrix[i, j]))
        pairs_df = pd.DataFrame(pairs, columns=["feature_1", "feature_2", "mean_abs_interaction"])
        pairs_df.sort_values("mean_abs_interaction", ascending=False).head(30).to_csv(
            shap_dir / "shap_top_interactions.csv", index=False
        )
        plt.figure(figsize=(12, 10))
        plt.imshow(inter_matrix, aspect="auto")
        plt.colorbar(label="Mean absolute SHAP interaction")
        plt.xticks(range(len(X_sample.columns)), X_sample.columns, rotation=90, fontsize=6)
        plt.yticks(range(len(X_sample.columns)), X_sample.columns, fontsize=6)
        plt.tight_layout()
        plt.savefig(shap_dir / "shap_interaction_heatmap.png", dpi=220)
        plt.close()
    except Exception as exc:
        (shap_dir / "interaction_warning.txt").write_text(str(exc), encoding="utf-8")



def run_one_horizon(supervised: pd.DataFrame, horizon: int, lag_cols: List[str],
                    args: argparse.Namespace, out_dir: Path) -> Tuple[List[Dict], Optional[Pipeline], Optional[pd.DataFrame], Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    meta_cols = ["date", "target_date", "y_true", "origin_price"]
    feature_cols = [c for c in supervised.columns if c not in meta_cols]
    lag_cols = [c for c in lag_cols if c in feature_cols]
    full_cols = feature_cols
    n = len(supervised)
    train_end = int(n * 0.70)
    cal_end = int(n * 0.80)
    if train_end < 100 or cal_end <= train_end or n - cal_end < 50:
        raise ValueError(f"Quá ít quan sát sau tạo đặc trưng cho horizon={horizon}: n={n}.")

    train = supervised.iloc[:train_end].copy()
    calib = supervised.iloc[train_end:cal_end].copy()
    test = supervised.iloc[cal_end:].copy()
    y_train = train["y_true"].to_numpy(dtype=float)
    results: List[Dict] = []
    trained_full = None
    X_full_test = None
    test_meta = None

    # E1: persistence / last observed WTI price.
    pred_naive = test["origin_price"].to_numpy(dtype=float)
    naive_metrics = metric_bundle(test["y_true"], pred_naive, test["origin_price"], y_train, horizon)
    results.append({"horizon": horizon, "experiment": "E1_Persistence", "n_train": len(train),
                    "n_calibration": len(calib), "n_test": len(test), "cv_RMSE": np.nan, **naive_metrics})

    for exp_name, cols in [("E2_XGB_lags_only", lag_cols), ("E3_XGB_all_features", full_cols)]:
        X_train = train[cols]
        X_cal = calib[cols]
        X_test = test[cols]
        fitted, best_params, cv_rmse = tune_xgb(X_train, y_train, args.seed, args.n_iter, args.cv_splits)
        cal_pred = fitted.predict(X_cal)
        cal_abs = np.abs(calib["y_true"].to_numpy(dtype=float) - cal_pred)
        # Finite-sample split-conformal quantile for a two-sided 90% interval.
        alpha = 0.10
        q_level = min(1.0, np.ceil((len(cal_abs) + 1) * (1 - alpha)) / len(cal_abs))
        qhat = float(np.quantile(cal_abs, q_level, method="higher"))
        pred = fitted.predict(X_test)
        lower, upper = pred - qhat, pred + qhat
        metrics = metric_bundle(test["y_true"], pred, test["origin_price"], y_train, horizon, lower, upper)
        results.append({"horizon": horizon, "experiment": exp_name, "n_train": len(train),
                        "n_calibration": len(calib), "n_test": len(test), "cv_RMSE": cv_rmse,
                        "conformal_q90": qhat, "best_params": json.dumps(best_params), **metrics})

        pred_frame = pd.DataFrame({
            "origin_date": test["date"].to_numpy(), "target_date": test["target_date"].to_numpy(),
            "actual": test["y_true"].to_numpy(dtype=float), "origin_price": test["origin_price"].to_numpy(dtype=float),
            "prediction": pred, "lower_90": lower, "upper_90": upper,
            "abs_error": np.abs(test["y_true"].to_numpy(dtype=float) - pred),
        })
        pred_frame.to_csv(out_dir / f"predictions_h{horizon}_{exp_name}.csv", index=False)
        if exp_name == "E3_XGB_all_features":
            trained_full, X_full_test, test_meta = fitted, X_test.copy(), test[meta_cols].copy()
            joblib.dump(fitted, out_dir / f"xgb_full_h{horizon}.joblib")
            (out_dir / f"best_params_h{horizon}.json").write_text(json.dumps({
                "best_params": best_params, "cv_RMSE": cv_rmse, "conformal_q90": qhat
            }, indent=2), encoding="utf-8")
            if horizon == 1:
                # Stability across random seeds using the same selected hyperparameters.
                base_model = fitted.named_steps["model"]
                stab_rows = []
                rank_vectors = []
                for sd in [7, 21, 42, 77, 123]:
                    p = Pipeline([
                        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                        ("model", XGBRegressor(
                            objective="reg:squarederror", eval_metric="rmse", random_state=sd,
                            n_jobs=-1, tree_method="hist", verbosity=0,
                            n_estimators=base_model.n_estimators, max_depth=base_model.max_depth,
                            learning_rate=base_model.learning_rate, subsample=base_model.subsample,
                            colsample_bytree=base_model.colsample_bytree,
                            min_child_weight=base_model.min_child_weight,
                            reg_alpha=base_model.reg_alpha, reg_lambda=base_model.reg_lambda,
                        ))
                    ])
                    p.fit(X_train, y_train)
                    import shap
                    XX = pd.DataFrame(p.named_steps["imputer"].transform(X_test.iloc[:min(200, len(X_test))]),
                                      columns=X_test.columns)
                    ex = shap.TreeExplainer(p.named_steps["model"])
                    sv = ex.shap_values(XX)
                    if isinstance(sv, list): sv = sv[0]
                    mabs = np.mean(np.abs(np.asarray(sv)), axis=0)
                    ranks = pd.Series(mabs, index=XX.columns).rank(ascending=False)
                    rank_vectors.append(ranks)
                    for f, v in zip(XX.columns, mabs):
                        stab_rows.append({"seed": sd, "feature": f, "mean_abs_shap": float(v), "rank": float(ranks[f])})
                pd.DataFrame(stab_rows).to_csv(out_dir / "xai" / "shap_seed_stability.csv", index=False)
                corr_rows = []
                for i in range(len(rank_vectors)):
                    for j in range(i + 1, len(rank_vectors)):
                        corr_rows.append({"seed_1": [7,21,42,77,123][i], "seed_2": [7,21,42,77,123][j],
                                          "spearman_rank_corr": float(spearmanr(rank_vectors[i], rank_vectors[j]).statistic)})
                pd.DataFrame(corr_rows).to_csv(out_dir / "xai" / "shap_seed_rank_correlations.csv", index=False)

    return results, trained_full, X_full_test, test_meta, test


def make_figures(out_dir: Path, horizon: int = 1) -> None:
    pred_file = out_dir / f"predictions_h{horizon}_E3_XGB_all_features.csv"
    if not pred_file.exists():
        return
    df = pd.read_csv(pred_file, parse_dates=["target_date"])
    plt.figure(figsize=(12, 5))
    plt.plot(df["target_date"], df["actual"], label="Actual", linewidth=1.1)
    plt.plot(df["target_date"], df["prediction"], label="XGBoost", linewidth=1.0)
    plt.fill_between(df["target_date"], df["lower_90"], df["upper_90"], alpha=0.18, label="90% conformal interval")
    plt.title(f"WTI: Actual vs Predicted (horizon={horizon})")
    plt.xlabel("Date")
    plt.ylabel("WTI price")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "actual_vs_predicted_h1.png", dpi=220)
    plt.close()

    residuals = df["actual"] - df["prediction"]
    plt.figure(figsize=(8, 4))
    plt.scatter(df["prediction"], residuals, s=10, alpha=0.55)
    plt.axhline(0, linestyle="--")
    plt.title("Residuals vs fitted values")
    plt.xlabel("Predicted WTI")
    plt.ylabel("Residual")
    plt.tight_layout()
    plt.savefig(out_dir / "residuals_h1.png", dpi=220)
    plt.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="WTI XGBoost + SHAP + conformal forecasting experiments")
    parser.add_argument("--input", default=None, help="Path to dataset.xlsx or dataused.xlsx")
    parser.add_argument("--target", default="wti", help="Target column (default: wti)")
    parser.add_argument("--output", default=str(Path(__file__).resolve().parent / "results_new_run"), help="Output directory")
    parser.add_argument("--horizons", default="1,5,20", help="Comma-separated horizons in observed rows")
    parser.add_argument("--n-iter", type=int, default=12, help="Randomized search iterations per model/horizon")
    parser.add_argument("--cv-splits", type=int, default=3, help="TimeSeriesSplit folds")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-shap", action="store_true", help="Skip SHAP output (faster smoke test)")
    args = parser.parse_args()

    if args.input:
        input_path = Path(args.input)
    else:
        candidates = [Path(__file__).resolve().parents[2] / "data" / "raw" / "dataset.xlsx",  # [merge] workbook gốc có cột ngày
                      Path("dataused.xlsx"), Path("dataset.xlsx"), Path("dataused.xls"), Path("dataset.xls")]
        input_path = next((p for p in candidates if p.exists()), None)
        if input_path is None:
            raise FileNotFoundError("Không thấy dataused.xlsx hoặc dataset.xlsx trong thư mục chạy. Hãy đặt file dữ liệu cạnh script hoặc truyền --input.")
    if not input_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file: {input_path}")

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "xai").mkdir(exist_ok=True)

    print(f"[1/5] Loading workbook: {input_path}")
    panel, audit = read_author_workbook(input_path, args.target)
    audit.to_csv(out_dir / "workbook_audit.csv", index=False)
    panel.to_csv(out_dir / "merged_raw_data.csv", index=False)
    target_col = norm_name(args.target)
    if target_col not in panel.columns:
        candidates = [c for c in panel.columns if c == target_col or c.startswith(target_col + "_")]
        target_col = candidates[0] if candidates else target_col
    panel["date"] = pd.to_datetime(panel["date"])
    panel = panel.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    target_series = pd.to_numeric(panel[target_col], errors="coerce")
    # Forward-fill predictors only; never back-fill and never fill the target.
    predictor_panel = panel.drop(columns=[target_col]).copy()
    predictor_panel = predictor_panel.sort_values("date").ffill()
    panel_aligned = pd.concat([panel[["date"]].reset_index(drop=True),
                               target_series.rename(target_col).reset_index(drop=True),
                               predictor_panel.drop(columns=["date"]).reset_index(drop=True)], axis=1)
    panel_aligned.to_csv(out_dir / "merged_forward_filled_data.csv", index=False)

    print("[2/5] Engineering lagged and calendar features")
    features, lag_cols, exog_cols = add_features(panel_aligned, target_col)
    print(f"    Observations: {len(panel_aligned):,}; exogenous numeric features: {len(exog_cols)}")

    horizons = [int(x.strip()) for x in args.horizons.split(",") if x.strip()]
    all_results = []
    h1_model = h1_xtest = h1_meta = None
    for h in horizons:
        print(f"[3/5] Horizon {h}: persistence, XGBoost lags-only, XGBoost all-features")
        supervised = make_supervised(features, target_series, h)
        result, fitted, xtest, test_meta, test_frame = run_one_horizon(
            supervised, h, lag_cols, args, out_dir
        )
        all_results.extend(result)
        if h == 1:
            h1_model, h1_xtest, h1_meta = fitted, xtest, test_meta

    metrics = pd.DataFrame(all_results)
    metrics.to_csv(out_dir / "metrics_all_experiments.csv", index=False)
    print("[4/5] Saving comparison tables and figures")
    make_figures(out_dir, 1)

    if h1_model is not None and not args.skip_shap:
        print("[5/5] Computing SHAP global/local/interaction and grouped explanations")
        # For the main XAI run, reconstruct one-step supervised training/test partitions.
        sup1 = make_supervised(features, target_series, 1)
        end_train = int(len(sup1) * 0.70)
        end_cal = int(len(sup1) * 0.80)
        X_train = sup1.iloc[:end_train][[c for c in sup1.columns if c not in {"date", "target_date", "y_true", "origin_price"}]]
        save_shap_outputs(h1_model, X_train, h1_xtest, h1_meta, out_dir, args.seed, [7, 21, 42])
    else:
        print("[5/5] SHAP skipped")

    metadata = {
        "input_file": str(input_path), "target": target_col,
        "date_min": panel_aligned["date"].min().isoformat(),
        "date_max": panel_aligned["date"].max().isoformat(),
        "n_rows_after_merge": int(len(panel_aligned)),
        "n_exogenous_numeric_features": int(len(exog_cols)),
        "horizons": horizons,
        "split": {"train": 0.70, "calibration": 0.10, "test": 0.20},
        "missing_policy": "forward-fill predictors only; no backward fill; target rows with missing values excluded",
        "feature_availability": "external variables shifted by one observed row; verify true release dates for monthly/annual data",
        "seed": args.seed,
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("\nDONE. Main output:", out_dir.resolve())
    print(metrics[["horizon", "experiment", "MAE", "RMSE", "R2", "Directional_Accuracy_pct", "PI_coverage_pct"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
