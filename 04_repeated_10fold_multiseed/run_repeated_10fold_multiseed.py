#!/usr/bin/env python3
"""Repeated 10-fold expanding-window CV across multiple random seeds for WTI.

The experiment uses the original dated workbook and the V3.1 feature/target
construction. Hyperparameters are frozen before this robustness run; no tuning
is performed using outer validation folds. Ten contiguous validation blocks
cover the later half of the pre-holdout development period, with a horizon-aware label gap
in each fold's training set. The final 20% chronological holdout is never used.

Models: Persistence, XGBoost WTI-only, XGBoost all features, NARX-MLP,
ANN-MLP, and univariate LSTM.

Inference: paired DM-HAC + HLN on chronological out-of-fold loss differences,
calculated per seed and on seed-averaged losses. Holm correction is provided.
"""
from __future__ import annotations
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse, json, math, random, sys, warnings, platform, itertools, time
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import sklearn, xgboost, torch, scipy
from scipy.stats import t as student_t
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.exceptions import ConvergenceWarning
from xgboost import XGBRegressor
from torch import nn

# V3.1 data/feature construction; this is intentionally the same module used
# by the prior Common-Budget benchmark.
PROJECT_ROOT = Path(__file__).resolve().parents[2]  # [merge] gốc dự án
V31_DIR = PROJECT_ROOT / "src" / "core"  # [merge] lõi V3.1 dùng chung
sys.path.insert(0, str(V31_DIR))
import run_experiments as v31

DEFAULT_SEEDS = [7, 21, 42, 73, 101]
HORIZONS = [1, 5, 20]
MODELS = [
    "Persistence",
    "XGB_WTI_only",
    "XGB_all_features",
    "NARX_MLP_exogenous",
    "ANN_WTI_4lags",
    "LSTM_WTI_20step",
]

# Frozen configurations, specified before this repeated-CV run. These are
# deliberately held constant over folds/seeds to isolate temporal and
# initialization sensitivity rather than retune on each validation fold.
XGB_CFG = dict(
    n_estimators=70, max_depth=3, learning_rate=0.03,
    min_child_weight=3, subsample=0.80, colsample_bytree=0.80,
    reg_lambda=5.0, reg_alpha=0.10,
)
MLP_CFG = dict(hidden_layer_sizes=(32, 16), alpha=1e-3,
               learning_rate_init=5e-4, max_iter=30, tol=1e-3,
               n_iter_no_change=12, early_stopping=False,
               batch_size=512, solver="adam", activation="relu")
LSTM_CFG = dict(hidden_size=16, epochs=8, lr=5e-4)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(1)


class LSTMRegressor(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=hidden_size,
                            num_layers=1, batch_first=True)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


def fit_lstm_predict(X_train, y_train, X_eval, cfg, seed):
    seed_all(seed)
    X_train = np.asarray(X_train, dtype=float)
    X_eval = np.asarray(X_eval, dtype=float)
    y_train = np.asarray(y_train, dtype=float)
    x_mu, x_sd = float(np.mean(X_train)), float(np.std(X_train))
    y_mu, y_sd = float(np.mean(y_train)), float(np.std(y_train))
    if not np.isfinite(x_sd) or x_sd < 1e-9: x_sd = 1.0
    if not np.isfinite(y_sd) or y_sd < 1e-9: y_sd = 1.0
    Xtr = ((X_train - x_mu) / x_sd).astype(np.float32)
    Xev = ((X_eval - x_mu) / x_sd).astype(np.float32)
    ytr = ((y_train - y_mu) / y_sd).astype(np.float32)
    tx = torch.from_numpy(Xtr).unsqueeze(-1)
    ty = torch.from_numpy(ytr)
    model = LSTMRegressor(int(cfg["hidden_size"]))
    optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg["lr"]))
    loss_fn = nn.MSELoss()
    model.train()
    for _ in range(int(cfg["epochs"])):
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(tx), ty)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    model.eval()
    with torch.no_grad():
        pred = model(torch.from_numpy(Xev).unsqueeze(-1)).cpu().numpy()
    return pred.astype(float) * y_sd + y_mu


def make_mlp(seed: int) -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scaler", StandardScaler()),
        ("model", MLPRegressor(random_state=int(seed), verbose=False, **MLP_CFG)),
    ])


def fit_predict_mlp(Xtr, ytr, Xev, seed: int):
    model = make_mlp(seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(Xtr, ytr)
    return model.predict(Xev).astype(float)


def fit_predict_xgb(Xtr, ytr, Xev, seed: int):
    model = XGBRegressor(
        objective="reg:squarederror", eval_metric="rmse", tree_method="hist",
        n_jobs=2, random_state=int(seed), verbosity=0, **XGB_CFG,
    )
    model.fit(Xtr, ytr, verbose=False)
    return model.predict(Xev).astype(float)


def make_lstm_sequences(y, origin_indices, window=20):
    seq = np.stack([np.asarray(y[t-window+1:t+1], dtype=float)
                    for t in origin_indices], axis=0)
    if not np.all(np.isfinite(seq)):
        raise ValueError("LSTM sequence contains non-finite values")
    return seq


def make_outer_folds(core_origin_idx: np.ndarray, core_target_idx: np.ndarray,
                     n_splits: int, horizon: int, initial_fraction: float = 0.5):
    """Ten contiguous validation blocks; train labels must mature before val origin.

    Validation blocks are contiguous (no omitted validation origins). For each
    block the training set is all earlier core rows whose target index is
    strictly earlier than the first validation forecast origin. This creates a
    horizon-aware maturity gap in training while preserving a continuous OOF
    series for HAC inference.
    """
    n = len(core_origin_idx)
    initial = max(300, int(math.floor(n * initial_fraction)))
    remaining = n - initial
    if remaining < n_splits * 30:
        raise ValueError(f"Insufficient core rows for {n_splits} folds: n={n}")
    # Partition all post-initial rows into ten contiguous, near-equal blocks.
    sizes = np.full(n_splits, remaining // n_splits, dtype=int)
    sizes[:remaining % n_splits] += 1
    folds = []
    cursor = initial
    for k, size in enumerate(sizes, start=1):
        val_pos = np.arange(cursor, cursor + int(size), dtype=int)
        first_val_origin = int(core_origin_idx[val_pos[0]])
        train_pos = np.flatnonzero(core_target_idx < first_val_origin)
        if len(train_pos) < 200:
            raise ValueError(f"Fold {k} too few training samples: {len(train_pos)}")
        if int(np.max(core_target_idx[train_pos])) >= first_val_origin:
            raise AssertionError("Label-maturity leakage detected")
        folds.append((train_pos, val_pos, k))
        cursor += int(size)
    if cursor != n:
        raise AssertionError("Validation folds do not cover all post-initial rows")
    return folds


def metric_values(y_true, y_pred, origin_price):
    yt = np.asarray(y_true, float)
    yp = np.asarray(y_pred, float)
    op = np.asarray(origin_price, float)
    err = yt - yp
    move_actual = np.sign(yt - op)
    move_pred = np.sign(yp - op)
    moving = move_actual != 0
    da = float(np.mean(move_actual == move_pred) * 100)
    da_moving = float(np.mean(move_actual[moving] == move_pred[moving]) * 100) if moving.any() else np.nan
    denom = float(np.sum((yt - yt.mean()) ** 2))
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "R2": float(1 - np.sum(err ** 2) / denom) if denom > 0 else np.nan,
        "Directional_Accuracy_3class_pct": da,
        "Directional_Accuracy_moving_days_pct": da_moving,
    }


def dm_hac(loss_a, loss_b, horizon: int):
    """Two-sided DM-HAC with Bartlett kernel and HLN correction."""
    d = np.asarray(loss_a, float) - np.asarray(loss_b, float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < max(50, horizon + 5):
        return {"n": n, "mean_loss_diff_A_minus_B": np.nan,
                "DM_stat": np.nan, "p_value": np.nan, "hac_lag": np.nan}
    dbar = float(np.mean(d))
    z = d - dbar
    nw = int(np.floor(4 * (n / 100.0) ** (2.0 / 9.0)))
    lag = min(max(horizon - 1, nw), n - 1)
    gamma0 = float(np.dot(z, z) / n)
    lrv = gamma0
    for k in range(1, lag + 1):
        gamma = float(np.dot(z[k:], z[:-k]) / n)
        weight = 1.0 - k / (lag + 1.0)
        lrv += 2.0 * weight * gamma
    if not np.isfinite(lrv) or lrv <= 0:
        return {"n": n, "mean_loss_diff_A_minus_B": dbar,
                "DM_stat": np.nan, "p_value": np.nan, "hac_lag": lag}
    dm = dbar / math.sqrt(lrv / n)
    hln_sq = (n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n
    if hln_sq > 0:
        dm *= math.sqrt(hln_sq)
    p = float(2 * student_t.sf(abs(dm), df=n - 1))
    return {"n": n, "mean_loss_diff_A_minus_B": dbar,
            "DM_stat": float(dm), "p_value": p, "hac_lag": lag}


def holm_adjust(p_values):
    p = np.asarray(p_values, float)
    out = np.full(len(p), np.nan)
    valid = np.flatnonzero(np.isfinite(p))
    if not len(valid): return out
    order = valid[np.argsort(p[valid])]
    m = len(order); running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m-rank) * p[idx]))
        out[idx] = running
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(PROJECT_ROOT / 'data' / 'raw' / 'dataset.xlsx'))
    ap.add_argument("--output", default=str(PROJECT_ROOT / 'experiments' / '04_repeated_10fold_multiseed' / 'results_new_run'))
    ap.add_argument("--seeds", default="7,21,42,73,101")
    ap.add_argument("--horizons", default="1,5,20")
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--core-fraction", type=float, default=1.0, help="Fraction of pre-holdout development origins used for CV (default: 1.0)")
    ap.add_argument("--quick-test", action="store_true")
    ap.add_argument("--epochs", type=int, default=24)
    args = ap.parse_args()

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    horizons = [int(x.strip()) for x in args.horizons.split(",") if x.strip()]
    if len(seeds) < 2:
        raise ValueError("Please provide at least two random seeds")
    if len(set(seeds)) != len(seeds):
        raise ValueError("Seeds must be unique")
    if args.folds != 10:
        print("WARNING: user-requested primary protocol is 10 folds; overriding --folds to 10")
    n_folds = 10
    if not (0.50 < args.core_fraction <= 1.0):
        raise ValueError("--core-fraction must be in (0.50, 1.0]")
    lstm_cfg = dict(LSTM_CFG, epochs=args.epochs)
    if args.quick_test:
        XGB_CFG["n_estimators"] = 30
        MLP_CFG["max_iter"] = 12
        lstm_cfg["epochs"] = 2
        print("QUICK TEST: reduced model effort; do not use these results in the report", flush=True)

    input_path = Path(args.input)
    if not input_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy workbook: {input_path.resolve()}\nHãy đặt dataset(1).xlsx trong thư mục dự án hoặc truyền --input \"đường_dẫn\".")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    print(f"[1/5] Reading original dated workbook: {input_path.resolve()}", flush=True)
    tables, audit = v31.read_original_workbook(str(input_path))
    dates, y, features, e2_names, e3_names, raw = v31.build_daily_frame(tables)
    cutoff = int(math.floor(0.8 * len(dates)))
    print(f"      WTI={len(y)}; dates={dates[0]}..{dates[-1]}; min={np.min(y):.2f}; max={np.max(y):.2f}", flush=True)
    print(f"      development cutoff={dates[cutoff]}; features E2={len(e2_names)}, E3={len(e3_names)}", flush=True)
    pd.DataFrame(audit).to_csv(out / "workbook_audit.csv", index=False)

    # Save a concise manifest recording the precise resampling/seed protocol.
    manifest = {
        "protocol": "Repeated 10-fold expanding-window time-series CV, multi-seed",
        "seeds": seeds, "n_seeds": len(seeds), "folds": n_folds,
        "horizons": horizons,
        "development_cutoff_date": str(dates[cutoff]),
        "final_20_percent_holdout_excluded": True,
        "core_fraction_of_development": args.core_fraction,
        "initial_training_fraction_of_core": 0.50,
        "validation_blocks_contiguous": True,
        "training_label_maturity_gap": "target_index < first_validation_origin_index",
        "hyperparameters": {
            "selection": "Frozen before this robustness run; no tuning on validation folds",
            "xgb": XGB_CFG, "mlp": MLP_CFG, "lstm": lstm_cfg,
        },
        "models": MODELS,
        "inference": "paired DM-HAC with Bartlett kernel and HLN; Holm corrections",
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
                     "xgboost": xgboost.__version__, "torch": torch.__version__,
                     "scipy": scipy.__version__},
    }
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")

    all_pred_rows = []
    fold_metric_rows = []
    fold_def_rows = []
    oof_arrays = {}  # (h, seed, model) -> dataframe after all folds

    print("[2/5] Constructing 10 chronological folds for each horizon...", flush=True)
    for h in horizons:
        X3, target_price, origins, target_dates, origin_idx, names3 = v31.supervised_for_horizon(
            dates, y, features, e3_names, h)
        origin_price = np.asarray(features["wti_lag_0"][origin_idx], dtype=float)
        target_idx = origin_idx + h
        y_delta = target_price - origin_price
        dev_mask = target_idx < cutoff
        dev_pos = np.flatnonzero(dev_mask)
        core_n = int(math.floor(args.core_fraction * len(dev_pos)))
        core_pos = dev_pos[:core_n]
        core_origins = origin_idx[core_pos]
        core_targets = target_idx[core_pos]
        if not (len(core_pos) > 1000):
            raise ValueError(f"Too few development core rows at h={h}: {len(core_pos)}")
        folds = make_outer_folds(core_origins, core_targets, n_folds, h, 0.50)
        print(f"      h={h}: development={len(dev_pos)}, core={core_n}, OOF={core_n-int(math.floor(core_n*0.5))}, folds={len(folds)}", flush=True)

        # Reconstruct feature matrices matching the previous common-budget benchmark.
        idx_e2 = [names3.index(n) for n in e2_names]
        X2 = X3[:, idx_e2]
        idx_narx = [names3.index(f"wti_lag_{i}") for i in range(4)] + [i for i,n in enumerate(names3) if n.startswith("exog_")]
        Xnarx = X3[:, idx_narx]
        idx_ann = [names3.index(f"wti_lag_{i}") for i in range(4)]
        Xann = X3[:, idx_ann]
        Xlstm = make_lstm_sequences(y, origin_idx, window=20)

        mats = {
            "XGB_WTI_only": X2,
            "XGB_all_features": X3,
            "NARX_MLP_exogenous": Xnarx,
            "ANN_WTI_4lags": Xann,
            "LSTM_WTI_20step": Xlstm,
        }
        for tr_local, va_local, fold_no in folds:
            va_global = core_pos[va_local]
            tr_global = core_pos[tr_local]
            fold_def_rows.append({
                "horizon": h, "fold": fold_no,
                "n_train": len(tr_global), "n_validation": len(va_global),
                "train_last_origin": str(origins[tr_global[-1]]),
                "train_last_target": str(target_dates[tr_global[-1]]),
                "validation_first_origin": str(origins[va_global[0]]),
                "validation_last_target": str(target_dates[va_global[-1]]),
                "label_maturity_gap_sessions": h,
            })

        for seed in seeds:
            seed_all(seed)
            print(f"      h={h}, seed={seed}: training folds", flush=True)
            preds_seed = {m: [] for m in MODELS}
            for tr_local, va_local, fold_no in folds:
                tr_global = core_pos[tr_local]
                va_global = core_pos[va_local]
                # Confirm target label maturity before the first validation origin.
                first_val_origin = int(origin_idx[va_global[0]])
                if int(np.max(target_idx[tr_global])) >= first_val_origin:
                    raise AssertionError(f"Leakage at h={h}, fold={fold_no}")

                ytr = y_delta[tr_global]
                yva = y_delta[va_global]
                op = origin_price[va_global]
                yt_price = target_price[va_global]
                dates_origin = origins[va_global]
                dates_target = target_dates[va_global]

                fold_predictions = {
                    "Persistence": np.zeros(len(va_global), dtype=float),
                    "XGB_WTI_only": fit_predict_xgb(mats["XGB_WTI_only"][tr_global], ytr,
                                                    mats["XGB_WTI_only"][va_global], seed + 100000*h + 1000*fold_no),
                    "XGB_all_features": fit_predict_xgb(mats["XGB_all_features"][tr_global], ytr,
                                                        mats["XGB_all_features"][va_global], seed + 200000*h + 1000*fold_no),
                    "NARX_MLP_exogenous": fit_predict_mlp(mats["NARX_MLP_exogenous"][tr_global], ytr,
                                                          mats["NARX_MLP_exogenous"][va_global], seed + 300000*h + 1000*fold_no),
                    "ANN_WTI_4lags": fit_predict_mlp(mats["ANN_WTI_4lags"][tr_global], ytr,
                                                     mats["ANN_WTI_4lags"][va_global], seed + 400000*h + 1000*fold_no),
                    "LSTM_WTI_20step": fit_lstm_predict(mats["LSTM_WTI_20step"][tr_global], ytr,
                                                        mats["LSTM_WTI_20step"][va_global], lstm_cfg,
                                                        seed + 500000*h + 1000*fold_no),
                }

                for model in MODELS:
                    pred_delta = np.asarray(fold_predictions[model], float)
                    pred_price = op + pred_delta
                    m = metric_values(yt_price, pred_price, op)
                    m["Directional_Accuracy_3class_pct"] = (np.nan if model == "Persistence" else m["Directional_Accuracy_3class_pct"])
                    m["Directional_Accuracy_moving_days_pct"] = (np.nan if model == "Persistence" else m["Directional_Accuracy_moving_days_pct"])
                    row = {
                        "horizon": h, "seed": seed, "fold": fold_no,
                        "model": model, "n_train": len(tr_global), "n_validation": len(va_global),
                        **m,
                    }
                    fold_metric_rows.append(row)
                    preds_seed[model].append(pd.DataFrame({
                        "horizon": h, "seed": seed, "fold": fold_no, "model": model,
                        "origin_index": origin_idx[va_global],
                        "target_index": target_idx[va_global],
                        "origin_date": dates_origin,
                        "target_date": dates_target,
                        "actual_price": yt_price,
                        "origin_price": op,
                        "actual_delta": yva,
                        "predicted_delta": pred_delta,
                        "prediction_price": pred_price,
                    }))
                print(f"        fold {fold_no:02d}/10 complete; train={len(tr_global)} val={len(va_global)}", flush=True)

            for model in MODELS:
                fdf = pd.concat(preds_seed[model], ignore_index=True).sort_values("target_index").reset_index(drop=True)
                oof_arrays[(h, seed, model)] = fdf
                all_pred_rows.extend(fdf.to_dict(orient="records"))

    print("[3/5] Aggregating fold/seed metrics and chronological OOF DM-HAC tests...", flush=True)
    pred_df = pd.DataFrame(all_pred_rows)
    fold_df = pd.DataFrame(fold_metric_rows)
    folds_df = pd.DataFrame(fold_def_rows).drop_duplicates().sort_values(["horizon", "fold"])
    pred_df.to_csv(out / "oof_predictions_10fold_multiseed.csv", index=False)
    fold_df.to_csv(out / "fold_seed_metrics.csv", index=False)
    folds_df.to_csv(out / "fold_boundaries.csv", index=False)

    # Seed-level metrics pool the full OOF series for each model/horizon.
    seed_metric_rows = []
    for h in horizons:
        for seed in seeds:
            for model in MODELS:
                f = oof_arrays[(h, seed, model)]
                m = metric_values(f.actual_price, f.prediction_price, f.origin_price)
                if model == "Persistence":
                    m["Directional_Accuracy_3class_pct"] = np.nan
                    m["Directional_Accuracy_moving_days_pct"] = np.nan
                seed_metric_rows.append({"horizon":h,"seed":seed,"model":model,
                                         "n_oof":len(f),**m})
    seed_metrics = pd.DataFrame(seed_metric_rows)
    seed_metrics.to_csv(out / "seed_level_oof_metrics.csv", index=False)

    stability_rows=[]
    for (h,model),g in seed_metrics.groupby(["horizon","model"]):
        row={"horizon":h,"model":model,"n_seeds":g.seed.nunique()}
        for metric in ["MAE","RMSE","R2","Directional_Accuracy_3class_pct"]:
            vals=g[metric].dropna().to_numpy(float)
            row[f"{metric}_mean_over_seeds"]=float(np.mean(vals)) if len(vals) else np.nan
            row[f"{metric}_sd_over_seeds"]=float(np.std(vals,ddof=1)) if len(vals)>1 else np.nan
            row[f"{metric}_min_over_seeds"]=float(np.min(vals)) if len(vals) else np.nan
            row[f"{metric}_max_over_seeds"]=float(np.max(vals)) if len(vals) else np.nan
        stability_rows.append(row)
    stability_df=pd.DataFrame(stability_rows)
    stability_df.to_csv(out / "seed_stability_summary.csv", index=False)

    # DM tests for each seed and all model pairs, two loss functions.
    pair_rows=[]
    pairs=list(itertools.combinations(MODELS,2))
    for h in horizons:
        for seed in seeds:
            frames={m:oof_arrays[(h,seed,m)] for m in MODELS}
            for loss_name in ["absolute","squared"]:
                for model_a,model_b in pairs:
                    fa,fb=frames[model_a],frames[model_b]
                    if not np.array_equal(fa.target_index.to_numpy(),fb.target_index.to_numpy()):
                        raise AssertionError("Paired OOF target indices differ")
                    ya=fa.actual_price.to_numpy(float)
                    ea=ya-fa.prediction_price.to_numpy(float)
                    eb=ya-fb.prediction_price.to_numpy(float)
                    la=np.abs(ea) if loss_name=="absolute" else ea**2
                    lb=np.abs(eb) if loss_name=="absolute" else eb**2
                    stat=dm_hac(la,lb,h)
                    pair_rows.append({"horizon":h,"seed":seed,"loss":loss_name,
                                      "model_A":model_a,"model_B":model_b,**stat})
    dm_seed=pd.DataFrame(pair_rows)
    dm_seed["p_holm_within_seed_family"]=np.nan
    for seed in seeds:
        idx=dm_seed.index[dm_seed.seed==seed]
        dm_seed.loc[idx,"p_holm_within_seed_family"]=holm_adjust(dm_seed.loc[idx,"p_value"].tolist())
    dm_seed["p_holm_global_all_seeds"]=holm_adjust(dm_seed["p_value"].tolist())
    dm_seed.to_csv(out / "dm_hac_per_seed.csv",index=False)

    # Primary robustness inference: average paired loss differences across seeds
    # for each target timestamp, then run one chronological DM-HAC test. Seeds
    # are repeated algorithm initializations, not independent market observations.
    avg_rows=[]
    for h in horizons:
        frames={}
        for model in MODELS:
            seed_frames=[oof_arrays[(h,s,model)].sort_values("target_index") for s in seeds]
            target_idx0=seed_frames[0].target_index.to_numpy()
            if any(not np.array_equal(target_idx0,x.target_index.to_numpy()) for x in seed_frames[1:]):
                raise AssertionError("OOF dates differ across seeds")
            actual=seed_frames[0].actual_price.to_numpy(float)
            origin=seed_frames[0].origin_price.to_numpy(float)
            losses={"absolute":[],"squared":[]}
            for sf in seed_frames:
                err=actual-sf.prediction_price.to_numpy(float)
                losses["absolute"].append(np.abs(err))
                losses["squared"].append(err**2)
            frames[model]={
                "target_index":target_idx0,
                "mean_absolute_loss":np.mean(np.vstack(losses["absolute"]),axis=0),
                "mean_squared_loss":np.mean(np.vstack(losses["squared"]),axis=0),
            }
        for loss_name in ["absolute","squared"]:
            for model_a,model_b in pairs:
                la=frames[model_a][f"mean_{loss_name}_loss"]
                lb=frames[model_b][f"mean_{loss_name}_loss"]
                stat=dm_hac(la,lb,h)
                avg_rows.append({"horizon":h,"loss":loss_name,
                                 "model_A":model_a,"model_B":model_b,
                                 "n_seeds_averaged":len(seeds),**stat})
    dm_avg=pd.DataFrame(avg_rows)
    dm_avg["p_holm_global_90_tests"]=holm_adjust(dm_avg["p_value"].tolist())
    dm_avg["significant_5pct_holm_global"]=dm_avg["p_holm_global_90_tests"]<0.05
    dm_avg.to_csv(out / "dm_hac_seed_averaged_losses.csv",index=False)

    # Across-seed stability of paired comparisons, focused on the Persistence baseline.
    base_rows=[]
    for h in horizons:
        for model in MODELS:
            if model=="Persistence": continue
            for loss_name in ["absolute","squared"]:
                # A=Persistence, B=learned model. Positive diff means learned model has lower loss.
                g=dm_seed[(dm_seed.horizon==h)&(dm_seed.loss==loss_name)&
                          (dm_seed.model_A=="Persistence")&(dm_seed.model_B==model)].copy()
                avg=dm_avg[(dm_avg.horizon==h)&(dm_avg.loss==loss_name)&
                           (dm_avg.model_A=="Persistence")&(dm_avg.model_B==model)].iloc[0]
                diffs=g.mean_loss_diff_A_minus_B.to_numpy(float)
                base_rows.append({
                    "horizon":h,"loss":loss_name,"model_vs_persistence":model,
                    "n_seeds":len(g),
                    "mean_diff_median_over_seeds":float(np.nanmedian(diffs)),
                    "mean_diff_min_over_seeds":float(np.nanmin(diffs)),
                    "mean_diff_max_over_seeds":float(np.nanmax(diffs)),
                    "same_direction_seeds":int(np.sum(np.sign(diffs)==np.sign(np.nanmedian(diffs)))),
                    "raw_p_lt_0_05_seeds":int(np.sum(g.p_value<0.05)),
                    "holm_within_seed_lt_0_05_seeds":int(np.sum(g.p_holm_within_seed_family<0.05)),
                    "median_seed_p_value":float(np.nanmedian(g.p_value)),
                    "min_seed_p_value":float(np.nanmin(g.p_value)),
                    "max_seed_p_value":float(np.nanmax(g.p_value)),
                    "seed_averaged_DM_p_value":float(avg.p_value),
                    "seed_averaged_DM_p_holm_global":float(avg.p_holm_global_90_tests),
                    "seed_averaged_significant_5pct":bool(avg.significant_5pct_holm_global),
                })
    pd.DataFrame(base_rows).to_csv(out / "persistence_comparison_seed_stability.csv",index=False)

    print("[4/5] Creating summary tables and diagnostic plots...", flush=True)
    # Mean and SD across folds (within each seed), then across seeds.
    fold_agg=(fold_df.groupby(["horizon","model"])
              .agg(MAE_mean_fold_seed=("MAE","mean"), MAE_sd_fold_seed=("MAE","std"),
                   RMSE_mean_fold_seed=("RMSE","mean"), RMSE_sd_fold_seed=("RMSE","std"),
                   n_fold_seed_observations=("fold","count"))
              .reset_index())
    fold_agg.to_csv(out / "fold_dispersion_summary.csv",index=False)

    # Visuals: OOF metrics over time and variation across seeds.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for h in horizons:
        plt.figure(figsize=(13,5))
        for model in MODELS:
            f=oof_arrays[(h,seeds[0],model)].sort_values("target_index")
            plt.plot(pd.to_datetime(f.target_date), f.prediction_price, linewidth=0.8, alpha=0.8, label=model)
        actual=oof_arrays[(h,seeds[0],MODELS[0])].sort_values("target_index")
        plt.plot(pd.to_datetime(actual.target_date),actual.actual_price,color="black",linewidth=1.2,label="Actual")
        plt.title(f"10-fold expanding-window OOF predictions (seed={seeds[0]}, h={h})")
        plt.xlabel("Target date"); plt.ylabel("WTI (USD/barrel)"); plt.legend(ncol=3,fontsize=7)
        plt.tight_layout(); plt.savefig(out/f"oof_forecasts_h{h}.png",dpi=160); plt.close()

    plt.figure(figsize=(13,5))
    plot_df=seed_metrics.copy()
    for model in MODELS:
        g=plot_df[plot_df.model==model]
        plt.plot(g.horizon,g.RMSE,marker="o",label=model)
    plt.xlabel("Forecast horizon (sessions)"); plt.ylabel("OOF RMSE (USD/barrel)")
    plt.title("Repeated 10-fold CV: RMSE by seed")
    plt.xticks(horizons); plt.legend(ncol=3,fontsize=7); plt.tight_layout()
    plt.savefig(out/"seed_rmse_stability.png",dpi=160); plt.close()

    print("[5/5] Writing run summary...", flush=True)
    summary=[]
    for h in horizons:
        for model in MODELS:
            g=seed_metrics[(seed_metrics.horizon==h)&(seed_metrics.model==model)]
            summary.append({"horizon":h,"model":model,
                            "MAE_mean_seeds":g.MAE.mean(),"MAE_sd_seeds":g.MAE.std(ddof=1),
                            "RMSE_mean_seeds":g.RMSE.mean(),"RMSE_sd_seeds":g.RMSE.std(ddof=1),
                            "R2_mean_seeds":g.R2.mean(),"R2_sd_seeds":g.R2.std(ddof=1),
                            "n_oof":int(g.n_oof.iloc[0])})
    summary_df=pd.DataFrame(summary)
    summary_df.to_csv(out/"repeated_10fold_multiseed_summary.csv",index=False)
    # Human-readable report with key caveats.
    lines=[
        "# Repeated 10-fold expanding-window CV with multiple seeds",
        "",
        f"- Seeds: {', '.join(map(str,seeds))} ({len(seeds)} seeds).",
        f"- Outer validation folds: {n_folds} contiguous time-ordered folds per horizon and seed.",
        f"- Horizons: {', '.join(map(str,horizons))} sessions.",
        f"- Models: {', '.join(MODELS)}.",
        f"- Data: original dated workbook, {len(y)} WTI observations; {dates[0]} to {dates[-1]}; WTI range {np.min(y):.2f} to {np.max(y):.2f} USD/barrel.",
        f"- Development/holdout cutoff: {dates[cutoff]}; final 20% holdout excluded from this CV robustness exercise.",
        f"- Each horizon uses {args.core_fraction:.0%} of the pre-holdout development origins as the CV core; the first 50% of the core initializes training and ten contiguous validation blocks cover the later 50%.",
        "- Horizon-aware maturity rule: training rows satisfy target_index < first_validation_origin_index.",
        "- Hyperparameters are frozen, not retuned on the validation folds; this isolates sensitivity to temporal windows and random initialization.",
        "- P-values: paired DM-HAC with Bartlett kernel and HLN correction; Holm adjustment across 90 model-pair/horizon/loss tests for seed-averaged loss series. Per-seed p-values are reported separately and are not treated as independent datasets.",
        "- These are development-period cross-validation results, not the final untouched holdout metrics. Keep them separate in the report.",
        "",
        "## Mean OOF metrics across seeds",
        "",
        summary_df.to_markdown(index=False),
        "",
        "## Interpretation guide",
        "",
        "- Lower MAE/RMSE is better.",
        "- For DM rows, mean_loss_diff_A_minus_B > 0 means model B has lower loss than model A.",
        "- A small p-value indicates a difference in predictive loss, not that the model is stable across all market regimes.",
        "- Stability is assessed with dispersion across seeds, consistency of the sign of pairwise loss differences, and the count of seeds with p<0.05.",
        "- Persistence has no directional forecast (predicted change=0); Directional Accuracy is therefore N/A for this baseline.",
        "",
        "## Required caution",
        "",
        "Ten temporal folds are not ten independent random samples: the training windows overlap and validation observations are time dependent. DM-HAC is applied to the chronological out-of-fold loss-difference series; do not perform an ordinary independent-samples t-test on the ten fold scores.",
    ]
    (out/"REPORT_VI.md").write_text("\n".join(lines),encoding="utf-8")
    print("Completed:",out.resolve(),flush=True)

if __name__ == "__main__":
    main()
