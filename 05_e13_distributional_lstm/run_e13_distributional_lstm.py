#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E13: Paper-inspired heavy-tailed Distributional LSTM for WTI.

Adapts Sendi et al. (2026) to the V3.1 WTI price-difference target so that the
negative WTI observation in April 2020 remains valid. This is NOT an exact
replication of the paper's daily-return sample or its ETS/AI/SPKS dataset.
"""
from __future__ import annotations
import argparse, copy, json, math, random, warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from scipy.integrate import trapezoid
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt

try:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
except Exception as exc:  # pragma: no cover
    raise SystemExit("PyTorch chưa được cài. Chạy: pip install -r requirements.txt") from exc

SEED = 42
HORIZONS = [1, 5, 20]
CUT_FRACTION = 0.80
CAL_FRACTION = 0.15
SEQ_LEN = 30


def set_seed(seed: int = SEED) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def feature_frame(df: pd.DataFrame, extra_path: Path | None) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Create past-only WTI state features and as-of changes from existing V3.1 data."""
    out = pd.DataFrame(index=df.index)
    p = pd.to_numeric(df["wti"], errors="coerce")
    d1 = p.diff()
    out["wti_diff"] = d1
    for lag in range(1, 6):
        out[f"wti_diff_lag_{lag}"] = d1.shift(lag)
    for w in (5, 10, 20):
        out[f"wti_abs_mean_{w}"] = d1.abs().rolling(w, min_periods=w).mean()
        out[f"wti_vol_{w}"] = d1.rolling(w, min_periods=w).std(ddof=1)
        out[f"wti_diff_mean_{w}"] = d1.rolling(w, min_periods=w).mean()

    # Existing V3.1 variables with broad pre-holdout coverage. These are
    # aligned as-of the previous WTI session in original_dataset_daily_asof.csv.
    existing = [
        "GP", "coal", "TB", "LTY", "I", "GOP", "GIPIO", "M2", "IPI",
        "UMP", "GR", "EPI", "TEMP", "co2_per_capita",
        "AC_WIND_E", "AC_SOLAR_E", "AC_HYD_E", "wind", "solarpv",
        "solarthermal", "hydropower", "bioenergy", "geothermal",
    ]
    current_exog = []
    for c in existing:
        if c in df.columns:
            s = pd.to_numeric(df[c], errors="coerce")
            # First differences are defined for levels/indexes that may be zero
            # or negative; no percentage/log return is imposed on these series.
            out[f"d_{c}"] = s.diff()
            current_exog.append(f"d_{c}")

    added = []
    if extra_path and extra_path.exists() and extra_path.stat().st_size > 60:
        extra = pd.read_csv(extra_path, parse_dates=["date"])
        needed = {"date", "ETS_PRICE", "AI_PRICE", "SPKS_PRICE"}
        if not needed.issubset(extra.columns):
            raise ValueError(f"{extra_path.name} cần các cột: {sorted(needed)}")
        extra = extra.sort_values("date").drop_duplicates("date", keep="last")
        wti_dates = pd.to_datetime(df["date"])
        # Values available at origin t are restricted to the previous WTI
        # session, matching the no-look-ahead convention of V3.1.
        prev_dates = pd.Series(wti_dates).shift(1)
        left = pd.DataFrame({"_i": np.arange(len(df)), "date": prev_dates})
        aligned = pd.merge_asof(left.sort_values("date"), extra.sort_values("date"),
                                on="date", direction="backward")
        aligned = aligned.sort_values("_i")
        for c in ("ETS_PRICE", "AI_PRICE", "SPKS_PRICE"):
            v = pd.to_numeric(aligned[c], errors="coerce").to_numpy(float)
            # These are market price/index levels expected to be positive.
            # Simple percentage changes avoid assumptions about Gaussianity.
            ret = pd.Series(v).pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
            name = f"{c}_return"
            out[name] = ret.to_numpy()
            added.append(name)
        # State-dependent interactions used in the reference paper for ETS and SPKS.
        for drv in ("ETS_PRICE_return", "SPKS_PRICE_return"):
            if drv in out.columns:
                for w in (5, 10, 20):
                    name = f"{drv}_x_abs_wti_{w}"
                    out[name] = out[drv] * out[f"wti_abs_mean_{w}"]
                    added.append(name)
    return out.replace([np.inf, -np.inf], np.nan), list(out.columns), current_exog + added


class DistributionalLSTM(nn.Module):
    def __init__(self, n_features: int, hidden: int = 64, dropout: float = 0.1):
        super().__init__()
        self.lstm = nn.LSTM(input_size=n_features, hidden_size=hidden, num_layers=1,
                            batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.mu_head = nn.Linear(hidden, 1)
        self.scale_head = nn.Linear(hidden, 1)
        self.raw_df = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))

    def forward(self, x):
        _, (h, _) = self.lstm(x)
        z = self.dropout(h[-1])
        mu = self.mu_head(z).squeeze(-1)
        scale = torch.nn.functional.softplus(self.scale_head(z).squeeze(-1)) + 1e-4
        df = 2.05 + torch.nn.functional.softplus(self.raw_df)
        return mu, scale, df


def student_nll(y, mu, scale, df):
    dist = torch.distributions.StudentT(df=df, loc=mu, scale=scale)
    return -dist.log_prob(y).mean()


def build_samples(df: pd.DataFrame, feats: pd.DataFrame, h: int):
    dates = pd.to_datetime(df["date"]).to_numpy()
    prices = pd.to_numeric(df["wti"], errors="coerce").to_numpy(float)
    F = feats.to_numpy(float)
    X, y, origins, targets, origin_idx, target_idx, p0, p1 = [], [], [], [], [], [], [], []
    for i in range(SEQ_LEN - 1, len(df) - h):
        j = i + h
        seq = F[i - SEQ_LEN + 1:i + 1]
        if not np.isfinite(prices[i]) or not np.isfinite(prices[j]) or not np.all(np.isfinite(seq)):
            continue
        X.append(seq); y.append(prices[j] - prices[i])
        origins.append(dates[i]); targets.append(dates[j])
        origin_idx.append(i); target_idx.append(j)
        p0.append(prices[i]); p1.append(prices[j])
    return (np.asarray(X, np.float32), np.asarray(y, float), np.asarray(origins),
            np.asarray(targets), np.asarray(origin_idx), np.asarray(target_idx),
            np.asarray(p0, float), np.asarray(p1, float))


def fit_one_model(X, y, target_idx, origin_idx, core_mask, epochs=250, batch_size=256,
                  hidden=64, lr=1e-3, weight_decay=1e-4, patience=20, seed=SEED,
                  quick=False):
    """Chronological fit/validation split with a horizon-aware purge gap."""
    set_seed(seed)
    ix = np.where(core_mask)[0]
    if len(ix) < 250:
        raise ValueError(f"Core sample quá nhỏ để huấn luyện Distributional LSTM: n={len(ix)}")
    split = int(len(ix) * 0.85)
    val_ix = ix[split:]
    first_val_origin = int(origin_idx[val_ix[0]])
    train_ix = ix[target_idx[ix] < first_val_origin]
    val_ix = val_ix[target_idx[val_ix] < int(np.max(target_idx[core_mask])) + 1]
    if len(train_ix) < 150 or len(val_ix) < 25:
        raise ValueError(f"Không đủ train/validation sau purge: train={len(train_ix)}, val={len(val_ix)}")

    # Fit feature scaler on training windows only.
    raw_train_rows = np.concatenate([X[train_ix].reshape(-1, X.shape[-1])], axis=0)
    x_scaler = StandardScaler().fit(raw_train_rows)
    Xs = x_scaler.transform(X.reshape(-1, X.shape[-1])).reshape(X.shape).astype(np.float32)
    y_mean = float(np.mean(y[train_ix])); y_scale = float(np.std(y[train_ix], ddof=1))
    if not np.isfinite(y_scale) or y_scale < 1e-8: y_scale = 1.0
    ys = ((y - y_mean) / y_scale).astype(np.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DistributionalLSTM(X.shape[-1], hidden=hidden, dropout=0.1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    tr_ds = TensorDataset(torch.from_numpy(Xs[train_ix]), torch.from_numpy(ys[train_ix]))
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    xv = torch.from_numpy(Xs[val_ix]).to(device)
    yv = torch.from_numpy(ys[val_ix]).to(device)
    best_loss = float("inf"); best_state = None; stale = 0; history = []
    max_epochs = min(epochs, 12) if quick else epochs
    for ep in range(1, max_epochs + 1):
        model.train(); batch_losses = []
        for xb, yb in tr_loader:
            xb = xb.to(device); yb = yb.to(device)
            opt.zero_grad(set_to_none=True)
            mu, sc, dfree = model(xb)
            loss = student_nll(yb, mu, sc, dfree)
            if not torch.isfinite(loss):
                raise FloatingPointError("Student-t NLL không hữu hạn; kiểm tra scaling hoặc learning rate.")
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); batch_losses.append(float(loss.detach().cpu()))
        model.eval()
        with torch.no_grad():
            mu, sc, dfree = model(xv)
            val_loss = float(student_nll(yv, mu, sc, dfree).cpu())
        train_loss = float(np.mean(batch_losses))
        history.append({"epoch": ep, "train_nll_scaled": train_loss, "validation_nll_scaled": val_loss})
        if val_loss < best_loss - 1e-5:
            best_loss = val_loss; best_state = copy.deepcopy(model.state_dict()); stale = 0
        else:
            stale += 1
        if not quick and stale >= patience: break
    if best_state is not None: model.load_state_dict(best_state)
    model.eval()
    return model, x_scaler, y_mean, y_scale, device, pd.DataFrame(history), {
        "n_core": int(len(ix)), "n_fit": int(len(train_ix)), "n_validation": int(len(val_ix)),
        "best_validation_nll_scaled": float(best_loss), "best_epoch": int(np.argmin([z['validation_nll_scaled'] for z in history]) + 1),
        "device": str(device), "hidden": hidden, "seq_len": X.shape[1],
    }


def predict_distribution(model, x_scaler, y_mean, y_scale, device, X, mc_draws=2000, seed=SEED):
    Xs = x_scaler.transform(X.reshape(-1, X.shape[-1])).reshape(X.shape).astype(np.float32)
    model.eval()
    with torch.no_grad():
        mu_s, scale_s, dfree = model(torch.from_numpy(Xs).to(device))
    mu = mu_s.cpu().numpy().astype(float) * y_scale + y_mean
    scale = scale_s.cpu().numpy().astype(float) * y_scale
    dfv = float(dfree.cpu())
    sigma = scale * math.sqrt(dfv / (dfv - 2.0))
    q95 = student_t.ppf(0.95, dfv)
    q05 = student_t.ppf(0.05, dfv)
    lo_raw = mu + q05 * scale
    hi_raw = mu + q95 * scale
    rng = np.random.default_rng(seed)
    sims = mu[:, None] + scale[:, None] * rng.standard_t(dfv, size=(len(mu), mc_draws))
    expected_abs = np.mean(np.abs(sims), axis=1)
    q05_mc = np.quantile(sims, 0.05, axis=1)
    q95_mc = np.quantile(sims, 0.95, axis=1)
    es05 = np.mean(np.where(sims <= q05_mc[:, None], sims, np.nan), axis=1)
    return mu, scale, sigma, dfv, lo_raw, hi_raw, expected_abs, q05_mc, q95_mc, es05


def interval_score(y, lo, hi, alpha=0.10):
    width = hi - lo
    return width + (2 / alpha) * np.maximum(lo - y, 0) + (2 / alpha) * np.maximum(y - hi, 0)




def pinball_loss(y: np.ndarray, qhat: np.ndarray, tau: float) -> np.ndarray:
    """Per-observation quantile (pinball) loss."""
    err = np.asarray(y, float) - np.asarray(qhat, float)
    return np.maximum(tau * err, (tau - 1.0) * err)


def student_t_crps_approx(y: np.ndarray, mu: np.ndarray, scale: np.ndarray, df: float,
                          grid_size: int = 199) -> np.ndarray:
    """Numerical CRPS approximation via the quantile-integral identity.

    CRPS(F,y) = 2 * integral_0^1 pinball_tau(y, F^{-1}(tau)) d tau.
    We integrate over tau in [0.005, 0.995]; this truncation is explicitly
    recorded because Student-t distributions have unbounded tails.
    """
    y = np.asarray(y, float); mu = np.asarray(mu, float); scale = np.asarray(scale, float)
    taus = np.linspace(0.005, 0.995, grid_size)
    qs = student_t.ppf(taus[None, :], df=df, loc=mu[:, None], scale=scale[:, None])
    err = y[:, None] - qs
    losses = np.maximum(taus[None, :] * err, (taus[None, :] - 1.0) * err)
    return 2.0 * trapezoid(losses, taus, axis=1)


def finite_sample_conformal_quantile(scores: np.ndarray, coverage: float = 0.90) -> float:
    """Finite-sample split-conformal order statistic (higher rank)."""
    z = np.asarray(scores, float); z = z[np.isfinite(z)]
    if len(z) == 0:
        return float('inf')
    rank = int(math.ceil((len(z) + 1) * coverage))
    if rank > len(z):
        return float('inf')
    return float(np.sort(z)[rank - 1])


def rolling_prequential_conformal(y_test: np.ndarray, mu_test: np.ndarray, scale_test: np.ndarray,
                                  origin_idx_test: np.ndarray, target_idx_test: np.ndarray,
                                  calibration_scores: np.ndarray, window: int = 126,
                                  coverage: float = 0.90):
    """One-step-updated rolling conformal scores, respecting target maturity.

    A previous test residual is added only once its target index is no later
    than the current forecast origin. Thus overlapping h-step forecasts cannot
    leak an outcome that has not yet occurred. Initial scores come from the
    chronologically prior calibration block.
    """
    from collections import deque
    q = deque([float(v) for v in np.asarray(calibration_scores, float)[np.isfinite(calibration_scores)]],
              maxlen=int(window))
    y_test=np.asarray(y_test,float); mu_test=np.asarray(mu_test,float)
    scale_test=np.asarray(scale_test,float); origin_idx_test=np.asarray(origin_idx_test,int)
    target_idx_test=np.asarray(target_idx_test,int)
    qs=np.full(len(y_test), np.nan); counts=np.zeros(len(y_test), dtype=int)
    add_ptr=0
    for k in range(len(y_test)):
        # Mature every earlier forecast whose actual target is observable now.
        while add_ptr < k and target_idx_test[add_ptr] <= origin_idx_test[k]:
            score=abs(y_test[add_ptr]-mu_test[add_ptr])/max(scale_test[add_ptr],1e-8)
            if np.isfinite(score): q.append(float(score))
            add_ptr += 1
        qs[k]=finite_sample_conformal_quantile(np.asarray(q,float), coverage)
        counts[k]=len(q)
    lo=mu_test-qs*scale_test; hi=mu_test+qs*scale_test
    return qs, lo, hi, counts


def main():
    ap = argparse.ArgumentParser(description="E13 Distributional LSTM Student-t cho WTI")
    ap.add_argument("--data", default=str(Path(__file__).resolve().parents[2] / "data" / "processed" / "original_dataset_daily_asof.csv"))
    ap.add_argument("--external-drivers", default=str(Path(__file__).resolve().parents[2] / "data" / "external" / "e13_external_drivers.csv"))
    ap.add_argument("--output", default=str(Path(__file__).resolve().parents[2] / "experiments" / "05_e13_distributional_lstm" / "results_new_run"))
    ap.add_argument("--horizons", default="1,5,20")
    ap.add_argument("--epochs", type=int, default=250)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--quick-test", action="store_true")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    data_path = Path(args.data)
    if not data_path.exists(): raise SystemExit(f"Không tìm thấy dữ liệu: {data_path}")
    df = pd.read_csv(data_path, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    if not {"date", "wti"}.issubset(df.columns): raise SystemExit("CSV cần có cột date và wti.")
    feats, feat_names, exog_used = feature_frame(df, Path(args.external_drivers))
    cutoff = int(math.floor(CUT_FRACTION * len(df)))
    first_test_origin = pd.Timestamp(df.loc[cutoff, "date"])
    print(f"WTI={len(df)}; cutoff={first_test_origin.date()}; features={len(feat_names)}; exog={len(exog_used)}", flush=True)
    print("E13 target = ΔP (USD/bbl), adapted for negative WTI prices; not log-return replication.", flush=True)
    print("Paper-specific ETS/AI/SPKS:", "loaded" if any(x.startswith(("ETS_", "AI_", "SPKS_")) for x in feat_names) else "not supplied; using available V3.1 as-of drivers", flush=True)
    summaries=[]; predictions=[]; tuning=[]
    horizons = [int(x) for x in args.horizons.split(",") if x.strip()]
    for h in horizons:
        print(f"[E13] horizon={h}", flush=True)
        X, y, origins, targets, oi, ti, p0, p1 = build_samples(df, feats, h)
        dev_mask = ti < cutoff
        test_mask = oi >= cutoff
        if not dev_mask.any() or not test_mask.any(): raise RuntimeError(f"Không đủ mẫu h={h}")
        dev_ix = np.where(dev_mask)[0]
        core_end = int(math.floor(0.85 * len(dev_ix)))
        core_ix = dev_ix[:core_end]
        cal_ix = dev_ix[core_end:]
        core_mask = np.zeros(len(y), dtype=bool); core_mask[core_ix] = True
        test_ix = np.where(test_mask)[0]
        # Two model variants: WTI/state-only and available exogenous drivers.
        variants = {
            "E13_DistLSTM_WTI_State": [c for c in feat_names if c.startswith("wti_")],
            "E13_DistLSTM_Multifactor": feat_names,
        }
        for variant, cols in variants.items():
            col_idx = [feat_names.index(c) for c in cols]
            Xv = X[:, :, col_idx]
            print(f"  {variant}: features={len(cols)}, dev={len(dev_ix)}, core={len(core_ix)}, cal={len(cal_ix)}, holdout={len(test_ix)}", flush=True)
            model, scaler, ymean, yscale, device, hist, audit = fit_one_model(
                Xv, y, ti, oi, core_mask, epochs=args.epochs, hidden=args.hidden,
                seed=args.seed, quick=args.quick_test)
            hist.insert(0, "horizon", h); hist.insert(1, "model", variant)
            tuning.append(hist)
            # Predict calibration and test with model chosen using core only.
            cal_pred = predict_distribution(model, scaler, ymean, yscale, device, Xv[cal_ix], seed=args.seed)
            test_pred = predict_distribution(model, scaler, ymean, yscale, device, Xv[test_ix], seed=args.seed + h)
            mu_c, scale_c, sigma_c, dfree_c = cal_pred[:4]
            ycal = y[cal_ix]
            cal_nonconf = np.abs(ycal - mu_c) / np.maximum(scale_c, 1e-8)
            q_cal = finite_sample_conformal_quantile(cal_nonconf, 0.90) if len(cal_nonconf) else float(student_t.ppf(0.95, dfree_c))
            (mu, scale, sigma, dfree, lo_raw, hi_raw, eabs, q05, q95, es05) = test_pred
            lo_cal = mu - q_cal * scale
            hi_cal = mu + q_cal * scale
            ytest = y[test_ix]; actual_price = p1[test_ix]; origin_price = p0[test_ix]
            # Rolling prequential conformal: only matured prior test outcomes
            # can update the calibration window for the current forecast.
            roll_q, lo_roll, hi_roll, roll_n = rolling_prequential_conformal(
                ytest, mu, scale, oi[test_ix], ti[test_ix], cal_nonconf,
                window=126, coverage=0.90)
            q05_dist = mu + student_t.ppf(0.05, dfree) * scale
            q50_dist = mu + student_t.ppf(0.50, dfree) * scale
            q95_dist = mu + student_t.ppf(0.95, dfree) * scale
            crps_rows = student_t_crps_approx(ytest, mu, scale, dfree)
            pred_price = origin_price + mu
            d = actual_price - pred_price
            mae = float(mean_absolute_error(actual_price, pred_price))
            rmse = float(np.sqrt(mean_squared_error(actual_price, pred_price)))
            r2 = float(r2_score(actual_price, pred_price))
            nll = float(-np.mean(student_t.logpdf(ytest, df=dfree, loc=mu, scale=scale)))
            actual_abs = np.abs(ytest)
            vol_mae = float(mean_absolute_error(actual_abs, eabs))
            vol_rmse = float(np.sqrt(mean_squared_error(actual_abs, eabs)))
            da = float(np.mean(np.sign(ytest) == np.sign(mu)))
            raw_cov = float(np.mean((ytest >= lo_raw) & (ytest <= hi_raw)))
            cal_cov = float(np.mean((ytest >= lo_cal) & (ytest <= hi_cal)))
            raw_width = float(np.mean(hi_raw - lo_raw))
            cal_width = float(np.mean(hi_cal - lo_cal))
            raw_is = float(np.mean(interval_score(ytest, lo_raw, hi_raw)))
            cal_is = float(np.mean(interval_score(ytest, lo_cal, hi_cal)))
            roll_cov = float(np.mean((ytest >= lo_roll) & (ytest <= hi_roll)))
            roll_width = float(np.mean(hi_roll - lo_roll))
            roll_is = float(np.mean(interval_score(ytest, lo_roll, hi_roll)))
            summaries.append({"horizon":h,"model":variant,"n_test":len(test_ix),"n_features":len(cols),
                "MAE_price_USD":mae,"RMSE_price_USD":rmse,"R2_price":r2,
                "StudentT_NLL_delta":nll,"CRPS_delta_approx_0.005_0.995":float(np.mean(crps_rows)),
                "Pinball_q05_delta":float(np.mean(pinball_loss(ytest, mu + student_t.ppf(0.05,dfree)*scale, 0.05))),
                "Pinball_q50_delta":float(np.mean(pinball_loss(ytest, q50_dist, 0.50))),
                "Pinball_q95_delta":float(np.mean(pinball_loss(ytest, mu + student_t.ppf(0.95,dfree)*scale, 0.95))),
                "MAE_abs_delta_magnitude":vol_mae,"RMSE_abs_delta_magnitude":vol_rmse,
                "Directional_Accuracy_delta":da,"df_nu":dfree,"mean_predictive_sigma_delta":float(np.mean(sigma)),
                "raw_90_coverage":raw_cov,"raw_90_width_USD":raw_width,"raw_interval_score":raw_is,
                "split_calibrated_90_coverage":cal_cov,"split_calibrated_90_width_USD":cal_width,"split_calibrated_interval_score":cal_is,
                "rolling_prequential_90_coverage":roll_cov,"rolling_prequential_90_width_USD":roll_width,
                "rolling_prequential_interval_score":roll_is,"rolling_window":126,
                "rolling_calibration_n_min":int(np.min(roll_n)),"rolling_calibration_n_max":int(np.max(roll_n)),
                "calibration_multiplier":q_cal,"best_val_nll_scaled":audit["best_validation_nll_scaled"],
                "best_epoch":audit["best_epoch"],"n_fit":audit["n_fit"],"n_validation":audit["n_validation"],
                "first_test_origin":str(pd.Timestamp(origins[test_ix[0]]).date()),"last_test_target":str(pd.Timestamp(targets[test_ix[-1]]).date())})
            for k, j in enumerate(test_ix):
                predictions.append({"horizon":h,"model":variant,"origin_date":pd.Timestamp(origins[j]).date(),
                    "target_date":pd.Timestamp(targets[j]).date(),"origin_price":origin_price[k],
                    "actual_price":actual_price[k],"actual_delta":ytest[k],"predicted_delta_mean":mu[k],
                    "predicted_price_mean":pred_price[k],"student_t_scale_delta":scale[k],"student_t_sigma_delta":sigma[k],
                    "student_t_df":dfree,"student_t_q05_delta":q05_dist[k],"student_t_q50_delta":q50_dist[k],"student_t_q95_delta":q95_dist[k],
                    "raw_price_lower90":origin_price[k]+lo_raw[k],"raw_price_upper90":origin_price[k]+hi_raw[k],
                    "split_cal_price_lower90":origin_price[k]+lo_cal[k],"split_cal_price_upper90":origin_price[k]+hi_cal[k],
                    "rolling_calibration_q":roll_q[k],"rolling_calibration_n":int(roll_n[k]),
                    "rolling_cal_price_lower90":origin_price[k]+lo_roll[k],"rolling_cal_price_upper90":origin_price[k]+hi_roll[k],
                    "rolling_cal_interval_covered":bool(ytest[k]>=lo_roll[k] and ytest[k]<=hi_roll[k]),
                    "expected_abs_delta":eabs[k],"lower_tail_expected_delta_5pct":es05[k]})
            print(f"    RMSE={rmse:.4f}; NLL={nll:.4f}; raw90={raw_cov:.1%}; calibrated90={cal_cov:.1%}", flush=True)
    pd.DataFrame(summaries).to_csv(out/"e13_distributional_metrics.csv", index=False)
    pd.DataFrame(predictions).to_csv(out/"e13_distributional_predictions.csv", index=False)
    pd.concat(tuning, ignore_index=True).to_csv(out/"e13_training_history.csv", index=False)
    (out/"e13_run_manifest.json").write_text(json.dumps({"seed":args.seed,"horizons":horizons,"sequence_length":SEQ_LEN,
        "cutoff_date":str(first_test_origin.date()),"target":"direct WTI price change ΔP in USD/bbl",
        "features":feat_names,"external_features_present":exog_used,
        "added_metrics":{"CRPS":"quantile-integral approximation over tau=[0.005,0.995]","quantile_loss":[0.05,0.50,0.95],
                         "rolling_conformal":"prequential, window=126, only residuals matured by forecast origin are admitted"},
        "note":"Adaptation of Sendi et al. (2026). Existing workbook does not supply the article's ETS, AI and SPKS asset series unless e13_external_drivers.csv is populated. CRPS is numerically approximated on the stated quantile grid."},indent=2),encoding="utf-8")
    if predictions:
        pred_df=pd.DataFrame(predictions)
        for h in horizons:
            sub=pred_df[(pred_df.horizon==h)&(pred_df.model=="E13_DistLSTM_Multifactor")]
            if len(sub):
                plt.figure(figsize=(12,4)); plt.plot(pd.to_datetime(sub.target_date),sub.actual_price,label="Actual",lw=1)
                plt.plot(pd.to_datetime(sub.target_date),sub.predicted_price_mean,label="Dist-LSTM mean",lw=0.9)
                plt.fill_between(pd.to_datetime(sub.target_date),sub.split_cal_price_lower90,sub.split_cal_price_upper90,alpha=.16,label="Split-calibrated 90% interval")
                plt.fill_between(pd.to_datetime(sub.target_date),sub.rolling_cal_price_lower90,sub.rolling_cal_price_upper90,alpha=.12,label="Rolling-prequential 90% interval")
                plt.title(f"E13 Distributional LSTM – WTI horizon {h}"); plt.ylabel("USD/bbl"); plt.legend(); plt.tight_layout()
                plt.savefig(out/f"e13_forecast_h{h}.png",dpi=160); plt.close()
    print(f"[E13] Complete. Output: {out.resolve()}", flush=True)

if __name__ == "__main__":
    main()
