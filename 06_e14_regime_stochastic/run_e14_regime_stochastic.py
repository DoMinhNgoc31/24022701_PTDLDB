#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E14: Regime-aware stochastic WTI forecasting and long-memory diagnostics.

Implements arithmetic FBM forecasts (valid even when WTI <= 0), GBM forecasts
only when valid positive-price log returns exist, retrospective Brownian-Bridge
paths (NOT a real-time forecast because the terminal event price is known),
Hurst estimators, moving-block bootstrap, and GARCH-filtered diagnostics.
"""
from __future__ import annotations
import argparse, json, math, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm, t as student_t, binomtest
from statsmodels.stats.diagnostic import acorr_ljungbox

try:
    from arch import arch_model
except Exception:
    arch_model = None

EVENTS = [
    {"event":"Global_Financial_Crisis", "start":"2008-09-15", "end":"2009-06-30"},
    {"event":"Oil_Price_Collapse_2014_2016", "start":"2014-06-19", "end":"2016-02-11"},
    {"event":"COVID_19_Shock_and_Initial_Recovery", "start":"2020-03-11", "end":"2020-09-30"},
    {"event":"Russia_Ukraine_Conflict", "start":"2022-02-24", "end":"2023-07-24"},
]


def rs_hurst(x: np.ndarray) -> float:
    x=np.asarray(x,float); x=x[np.isfinite(x)]
    n=len(x)
    if n<80: return float("nan")
    scales=[s for s in (10,16,24,32,48,64,96,128) if s<=n//4]
    vals=[]
    for s in scales:
        chunks=[]
        for st in range(0,n-s+1,s):
            z=x[st:st+s]; z=z-z.mean(); y=np.cumsum(z)
            sd=np.std(z,ddof=1)
            if sd>1e-12: chunks.append((y.max()-y.min())/sd)
        if chunks and np.mean(chunks)>0: vals.append((s,float(np.mean(chunks))))
    if len(vals)<3: return float("nan")
    return float(np.polyfit(np.log([v[0] for v in vals]),np.log([v[1] for v in vals]),1)[0])


def dfa_hurst(x: np.ndarray) -> float:
    x=np.asarray(x,float); x=x[np.isfinite(x)]; n=len(x)
    if n<80: return float("nan")
    y=np.cumsum(x-x.mean())
    scales=[s for s in (8,12,16,24,32,48,64,96,128) if s<=n//4]
    xx=[]; ff=[]
    for s in scales:
        rms=[]
        starts=list(range(0,n-s+1,s))
        starts += list(range(n-s, -1, -s))
        for st in starts:
            seg=y[st:st+s]
            if len(seg)!=s: continue
            t=np.arange(s,dtype=float)
            coef=np.polyfit(t,seg,1); trend=np.polyval(coef,t)
            rms.append(float(np.sqrt(np.mean((seg-trend)**2))))
        if rms and np.mean(rms)>1e-12: xx.append(s); ff.append(np.mean(rms))
    if len(xx)<3: return float("nan")
    return float(np.polyfit(np.log(xx),np.log(ff),1)[0])


def gph_hurst(x: np.ndarray) -> float:
    x=np.asarray(x,float); x=x[np.isfinite(x)]; n=len(x)
    if n<100: return float("nan")
    x=x-x.mean(); m=max(10,int(n**0.5))
    fft=np.fft.fft(x); period=(np.abs(fft[1:m+1])**2)/(2*np.pi*n)
    freq=2*np.pi*np.arange(1,m+1)/n
    z=4*np.sin(freq/2)**2
    ok=(period>0)&(z>0)
    if ok.sum()<8: return float("nan")
    slope=np.polyfit(np.log(z[ok]),np.log(period[ok]),1)[0]
    d=float(-slope/2)
    return float(np.clip(0.5+d,0.01,0.99))


def lo_modified_rs_stat(x: np.ndarray, q: int=10) -> float:
    x=np.asarray(x,float); x=x[np.isfinite(x)]; n=len(x)
    if n<50: return float("nan")
    z=x-x.mean(); cum=np.cumsum(z); R=float(cum.max()-cum.min())
    gamma0=float(np.dot(z,z)/n)
    lrv=gamma0
    q=min(q,n//4)
    for k in range(1,q+1):
        g=float(np.dot(z[k:],z[:-k])/n)
        lrv += 2*(1-k/(q+1))*g
    if lrv<=1e-12: return float("nan")
    return float(R/math.sqrt(n*lrv))


def moving_block_bootstrap_dfa(x: np.ndarray, reps=300, block=20, seed=42):
    x=np.asarray(x,float); x=x[np.isfinite(x)]; n=len(x)
    if n<100: return (float("nan"),float("nan"),float("nan"))
    rng=np.random.default_rng(seed); vals=[]
    block=max(2,min(block,n//3))
    for _ in range(reps):
        parts=[]
        while sum(len(a) for a in parts)<n:
            st=int(rng.integers(0,n-block+1)); parts.append(x[st:st+block])
        sample=np.concatenate(parts)[:n]
        h=dfa_hurst(sample)
        if np.isfinite(h): vals.append(h)
    if not vals: return (float("nan"),float("nan"),float("nan"))
    return (float(np.median(vals)),float(np.quantile(vals,.025)),float(np.quantile(vals,.975)))


def garch_diagnostics(x: np.ndarray):
    if arch_model is None: return {"garch_status":"arch package missing"}
    x=np.asarray(x,float); x=x[np.isfinite(x)]
    if len(x)<150: return {"garch_status":"too few observations"}
    # Scale by 10 for numerical stability, as in the previous WTI workstream.
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit=arch_model(x*10, mean="AR", lags=1, vol="GARCH", p=1, q=1,
                           dist="t", rescale=False).fit(disp="off", show_warning=False)
        z=np.asarray(fit.std_resid); z=z[np.isfinite(z)]
        lb1=acorr_ljungbox(z,lags=[10],return_df=True)
        lb2=acorr_ljungbox(z*z,lags=[10],return_df=True)
        return {"garch_status":"ok","garch_converged":bool(fit.convergence_flag==0),
                "garch_alpha1":float(fit.params.get("alpha[1]",np.nan)),
                "garch_beta1":float(fit.params.get("beta[1]",np.nan)),
                "garch_nu":float(fit.params.get("nu",np.nan)),
                "lb10_resid_p":float(lb1["lb_pvalue"].iloc[0]),
                "lb10_squared_resid_p":float(lb2["lb_pvalue"].iloc[0]),
                "dfa_h_garch_std_resid":dfa_hurst(z)}
    except Exception as e:
        return {"garch_status":f"failed: {type(e).__name__}: {e}"}


def fgn_gamma(k: int, H: float) -> float:
    k=abs(int(k))
    if k==0: return 1.0
    return 0.5*((k+1)**(2*H)-2*(k**(2*H))+(abs(k-1))**(2*H))


_FBM_CACHE = {}

def fbm_conditional_sim(past_increments, h, H, n_sims=1000, seed=42):
    """Conditional fGn increments, summed into additive FBM price paths.

    H is estimated once from the pre-event training sample and held fixed for
    that event. Conditional covariance matrices depend only on H, lookback
    length, and forecast horizon, so they are cached across rolling origins.
    """
    past=np.asarray(past_increments,float); past=past[np.isfinite(past)]
    if len(past)<80: raise ValueError("FBM needs >=80 past increments")
    mu=float(np.mean(past)); sigma=float(np.std(past,ddof=1))
    if sigma<1e-8: sigma=1e-8
    H=float(np.clip(H,0.05,0.95))
    L=min(80,len(past))
    key=(round(H,4),L,int(h))
    if key not in _FBM_CACHE:
        Cxx=np.fromfunction(np.vectorize(lambda i,j: fgn_gamma(int(i-j),H)),(L,L),dtype=int)
        Cyy=np.fromfunction(np.vectorize(lambda i,j: fgn_gamma(int(i-j),H)),(h,h),dtype=int)
        Cxy=np.zeros((h,L),float)
        for j in range(h):
            for i in range(L): Cxy[j,i]=fgn_gamma(j+L-i,H)
        Cxx += np.eye(L)*1e-7
        B=np.linalg.solve(Cxx,Cxy.T).T
        cond_cov=Cyy-B@Cxy.T
        cond_cov=(cond_cov+cond_cov.T)/2 + np.eye(h)*1e-8
        eig,vec=np.linalg.eigh(cond_cov); eig=np.maximum(eig,1e-10)
        root=vec@np.diag(np.sqrt(eig))
        _FBM_CACHE[key]=(B,root)
    B,root=_FBM_CACHE[key]
    obs=past[-L:]
    cond_mean=np.full(h,mu)+B@(obs-mu)
    rng=np.random.default_rng(seed)
    z=rng.standard_normal((n_sims,h))
    future=cond_mean[None,:]+sigma*(z@root.T)
    return np.sum(future,axis=1), H, mu, sigma


def gbm_sim(current_price, train_prices, h, n_sims=1000, seed=42):
    p=np.asarray(train_prices,float)
    valid=(p[1:]>0)&(p[:-1]>0)
    lr=np.log(p[1:][valid]/p[:-1][valid])
    if current_price<=0 or len(lr)<60: return None
    mu=float(np.mean(lr)); sig=float(np.std(lr,ddof=1))
    rng=np.random.default_rng(seed)
    z=rng.standard_normal((n_sims,h))
    future=current_price*np.exp(np.cumsum(mu+sig*z,axis=1)[:,-1])
    return future,mu,sig,len(lr)


def brownian_bridge_retrospective(event_prices, pre_event_deltas, n_sims=1000, seed=42):
    """Conditional bridge from the known event start to known event end.
    Retrospective interpolation only: endpoint is future information.
    """
    p=np.asarray(event_prices,float); n=len(p)
    if n<3: return None
    sig=float(np.std(pre_event_deltas,ddof=1)) if len(pre_event_deltas)>2 else float(np.std(np.diff(p),ddof=1))
    T=n-1; k=np.arange(n,dtype=float)
    mean=p[0]+(k/T)*(p[-1]-p[0])
    var=(sig**2)*k*(T-k)/T
    rng=np.random.default_rng(seed)
    paths=mean[None,:]+rng.standard_normal((n_sims,n))*np.sqrt(np.maximum(var,0))[None,:]
    return mean,np.quantile(paths,.05,axis=0),np.quantile(paths,.95,axis=0)



def lo_modified_rs_ar1_bootstrap(x: np.ndarray, q: int = 10, reps: int = 500, seed: int = 42):
    """Parametric AR(1)-null bootstrap for Lo's modified R/S statistic.

    The null is short-memory AR(1), estimated from the supplied sample. This
    is an empirical reference distribution, not Lo's tabulated asymptotic test.
    """
    x=np.asarray(x,float); x=x[np.isfinite(x)]; n=len(x)
    observed=lo_modified_rs_stat(x,q=q)
    if n<80 or not np.isfinite(observed) or reps<50:
        return {"lo_null_status":"insufficient sample/reps","lo_null_pvalue":np.nan,
                "lo_null_critical_90":np.nan,"lo_null_critical_95":np.nan,"lo_null_critical_99":np.nan}
    z=x-x.mean()
    den=float(np.dot(z[:-1],z[:-1]))
    phi=float(np.dot(z[1:],z[:-1])/den) if den>1e-12 else 0.0
    phi=float(np.clip(phi,-0.95,0.95))
    resid=z[1:]-phi*z[:-1]
    eps_sd=float(np.std(resid,ddof=1)) if len(resid)>2 else float(np.std(z,ddof=1))
    if not np.isfinite(eps_sd) or eps_sd<1e-10: eps_sd=1e-10
    rng=np.random.default_rng(seed); stats=[]; burn=200
    for _ in range(int(reps)):
        e=rng.normal(0.0,eps_sd,n+burn)
        sim=np.zeros(n+burn,float)
        for j in range(1,n+burn): sim[j]=phi*sim[j-1]+e[j]
        stat=lo_modified_rs_stat(sim[burn:],q=q)
        if np.isfinite(stat): stats.append(stat)
    if not stats:
        return {"lo_null_status":"bootstrap_failed","lo_null_pvalue":np.nan,
                "lo_null_critical_90":np.nan,"lo_null_critical_95":np.nan,"lo_null_critical_99":np.nan}
    stats=np.asarray(stats,float)
    p=(1+int(np.sum(stats>=observed)))/(len(stats)+1)
    return {"lo_null_status":"ok_AR1_parametric_bootstrap","lo_null_phi_ar1":phi,
            "lo_null_reps_valid":int(len(stats)),"lo_null_pvalue":float(p),
            "lo_null_critical_90":float(np.quantile(stats,.90)),
            "lo_null_critical_95":float(np.quantile(stats,.95)),
            "lo_null_critical_99":float(np.quantile(stats,.99))}


def moving_block_bootstrap_pairwise(forecasts: pd.DataFrame, reps: int = 300,
                                    block_lengths=(5,10,20), seed: int = 42) -> pd.DataFrame:
    """Paired moving-block bootstrap for differences in MAE/RMSE.

    Only stochastic rolling-origin forecasts (Persistence/GBM/FBM) are used;
    V3.1 frozen holdout forecasts are deliberately evaluated separately.
    Difference is Model A minus Model B; negative favors A.
    """
    rows=[]
    if forecasts.empty: return pd.DataFrame()
    use=forecasts[forecasts.get("role",pd.Series(index=forecasts.index,dtype=str))=="forecast"].copy()
    for (event,h),g in use.groupby(["event","horizon"]):
        pivot=g.pivot_table(index="origin_date",columns="model",values="predicted_price_mean",aggfunc="first")
        actual=g.drop_duplicates("origin_date").set_index("origin_date")["actual_price"]
        for a,b in (("FBM","Persistence"),("GBM","Persistence"),("FBM","GBM")):
            if a not in pivot.columns or b not in pivot.columns: continue
            z=pd.concat([actual.rename("actual"),pivot[a].rename("a"),pivot[b].rename("b")],axis=1).dropna()
            n=len(z)
            if n<6: continue
            ya=z.actual.to_numpy(float); pa=z.a.to_numpy(float); pb=z.b.to_numpy(float)
            d_mae=np.abs(ya-pa)-np.abs(ya-pb)
            d_mse=(ya-pa)**2-(ya-pb)**2
            obs_mae=float(np.mean(d_mae)); obs_mse=float(np.mean(d_mse))
            obs_rmse=float(np.sqrt(np.mean((ya-pa)**2))-np.sqrt(np.mean((ya-pb)**2)))
            for block in block_lengths:
                bl=max(2,min(int(block),max(2,n//3)))
                rng=np.random.default_rng(seed+int(h)*100+len(rows))
                boot_mae=[]; boot_mse=[]; boot_rmse=[]; null_mae=[]; null_mse=[]
                centered_mae=d_mae-obs_mae; centered_mse=d_mse-obs_mse
                for _ in range(int(reps)):
                    starts=[]
                    while len(starts)<n:
                        st=int(rng.integers(0,n-bl+1)); starts.extend(range(st,st+bl))
                    ix=np.asarray(starts[:n],int)
                    aa=ya[ix]; p_a=pa[ix]; p_b=pb[ix]
                    boot_mae.append(float(np.mean(np.abs(aa-p_a))-np.mean(np.abs(aa-p_b))))
                    boot_mse.append(float(np.mean((aa-p_a)**2)-np.mean((aa-p_b)**2)))
                    boot_rmse.append(float(np.sqrt(np.mean((aa-p_a)**2))-np.sqrt(np.mean((aa-p_b)**2))))
                    null_mae.append(float(np.mean(centered_mae[ix])))
                    null_mse.append(float(np.mean(centered_mse[ix])))
                bm=np.asarray(boot_mae); bms=np.asarray(boot_mse); br=np.asarray(boot_rmse)
                nma=np.asarray(null_mae); nms=np.asarray(null_mse)
                # Centered MBB null tests; still exploratory and not a substitute
                # for HAC Diebold-Mariano testing on a larger common sample.
                p_mae=float((1+np.sum(np.abs(nma)>=abs(obs_mae)))/(len(nma)+1))
                p_mse=float((1+np.sum(np.abs(nms)>=abs(obs_mse)))/(len(nms)+1))
                rows.append({"event":event,"horizon":int(h),"model_a":a,"model_b":b,"n_common_origins":n,
                    "requested_block_length":int(block),"effective_block_length":bl,"bootstrap_reps":int(len(bm)),
                    "mae_diff_a_minus_b":obs_mae,"mae_diff_ci95_low":float(np.quantile(bm,.025)),
                    "mae_diff_ci95_high":float(np.quantile(bm,.975)),"mae_mbb_null_p_approx":p_mae,
                    "mse_diff_a_minus_b":obs_mse,"mse_diff_ci95_low":float(np.quantile(bms,.025)),
                    "mse_diff_ci95_high":float(np.quantile(bms,.975)),"mse_mbb_null_p_approx":p_mse,
                    "rmse_diff_a_minus_b":obs_rmse,"rmse_diff_ci95_low":float(np.quantile(br,.025)),
                    "rmse_diff_ci95_high":float(np.quantile(br,.975)),
                    "mae_ci_excludes_zero":bool(np.quantile(bm,.025)>0 or np.quantile(bm,.975)<0),
                    "rmse_ci_excludes_zero":bool(np.quantile(br,.025)>0 or np.quantile(br,.975)<0),
                    "small_sample_warning":bool(n<30),
                    "interpretation":"negative difference favors model_a; exploratory moving-block bootstrap, not DM"})
    return pd.DataFrame(rows)


def garch_rolling_event_forecasts(prices: np.ndarray, dates: pd.Series, start_idx: int, end_idx: int,
                                  train_window: int = 750, refit_step: int = 10):
    """Rolling one-step AR(1)-GARCH(1,1)-t variance forecasts for one event.

    Model is re-estimated every `refit_step` origins using data through the
    forecast origin only. Between refits, the fitted AR-GARCH recursion is
    updated with newly observed returns. Returns are multiplied by 10 for
    numerical stability; variance is converted back by dividing by 100.
    """
    if arch_model is None:
        return pd.DataFrame(), {"status":"arch package missing"}
    rows=[]; params=None; prev_mu_scaled=np.nan; prev_var_scaled=np.nan
    prev_actual_scaled=np.nan; prev_prev_scaled=np.nan; refit_count=0; fail_count=0
    for k,t in enumerate(range(start_idx,end_idx)):
        # At origin t, price P_t is known; the next target is P_(t+1).
        refit=(params is None) or (k % max(1,int(refit_step))==0)
        if refit:
            tr_start=max(0,t-int(train_window))
            train=np.diff(np.asarray(prices[tr_start:t+1],float))*10.0
            train=train[np.isfinite(train)]
            if len(train)<150:
                continue
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    fit=arch_model(train,mean="AR",lags=1,vol="GARCH",p=1,q=1,dist="t",rescale=False).fit(
                        disp="off",show_warning=False,options={"maxiter":500})
                if fit.convergence_flag != 0:
                    fail_count += 1
                mean_names=fit.model.parameter_names()
                mp=fit.params.loc[mean_names]
                const=float(mp.iloc[0]) if len(mp)>=1 else 0.0
                phi=float(mp.iloc[1]) if len(mp)>=2 else 0.0
                params={"const":const,"phi":phi,"omega":float(fit.params.get("omega",np.nan)),
                        "alpha":float(fit.params.get("alpha[1]",np.nan)),"beta":float(fit.params.get("beta[1]",np.nan)),
                        "nu":float(fit.params.get("nu",8.0))}
                fc=fit.forecast(horizon=1,reindex=False)
                mu_scaled=float(fc.mean.iloc[-1,0]); var_scaled=float(fc.variance.iloc[-1,0])
                refit_count += 1
            except Exception as exc:
                fail_count += 1
                rows.append({"event_date_origin":dates.iloc[t],"status":f"fit_failed:{type(exc).__name__}: {exc}"})
                params=None
                continue
        else:
            # Newly observed return at t was forecast at origin t-1.
            actual_current_scaled=(float(prices[t])-float(prices[t-1]))*10.0
            eps=actual_current_scaled-prev_mu_scaled
            var_scaled=params["omega"]+params["alpha"]*(eps**2)+params["beta"]*prev_var_scaled
            var_scaled=max(float(var_scaled),1e-8)
            mu_scaled=params["const"]+params["phi"]*actual_current_scaled
        var_usd2=max(float(var_scaled)/100.0,1e-10)
        mean_usd=float(mu_scaled)/10.0
        nu=max(float(params["nu"]),2.05)
        t_scale=math.sqrt(var_usd2*(nu-2.0)/nu)
        q01=mean_usd+float(student_t.ppf(.01,nu))*t_scale
        q05=mean_usd+float(student_t.ppf(.05,nu))*t_scale
        q95=mean_usd+float(student_t.ppf(.95,nu))*t_scale
        q99=mean_usd+float(student_t.ppf(.99,nu))*t_scale
        actual_delta=float(prices[t+1]-prices[t])
        residual=actual_delta-mean_usd
        hist_delta=np.diff(np.asarray(prices[max(0,t-20):t+1],float))
        hist_var=float(np.var(hist_delta,ddof=1)) if len(hist_delta)>2 else np.nan
        rows.append({"event":None,"origin_date":pd.Timestamp(dates.iloc[t]),"target_date":pd.Timestamp(dates.iloc[t+1]),
            "origin_price":float(prices[t]),"actual_price":float(prices[t+1]),"actual_delta":actual_delta,
            "forecast_mean_delta":mean_usd,"forecast_variance_delta":var_usd2,"forecast_sigma_delta":math.sqrt(var_usd2),
            "forecast_q01_delta":q01,"forecast_q05_delta":q05,"forecast_q95_delta":q95,"forecast_q99_delta":q99,
            "student_t_nu":nu,"refit_now":bool(refit),"train_window_n":int(len(train)) if refit else np.nan,
            "historical20_variance":hist_var,"residual_delta":residual,"status":"ok"})
        # Save this forecast state so next origin can update the GARCH recursion.
        prev_mu_scaled=mu_scaled; prev_var_scaled=var_scaled
        prev_actual_scaled=(actual_delta*10.0); prev_prev_scaled=(float(prices[t])*10.0)
    out=pd.DataFrame(rows)
    return out,{"status":"ok" if len(out) else "no_forecasts","n_forecasts":int(len(out)),
                "n_refits":int(refit_count),"n_fit_failures":int(fail_count),"refit_step":int(refit_step)}


def score_garch_rolling(garch_df: pd.DataFrame, event_name: str) -> dict:
    """QLIKE/MSE and lower-tail VaR exceedance diagnostics."""
    if garch_df.empty or "status" not in garch_df or not (garch_df.status=="ok").any():
        return {"event":event_name,"status":"no_valid_garch_forecasts"}
    g=garch_df[garch_df.status=="ok"].copy()
    rv=np.square(g.residual_delta.to_numpy(float))
    var=np.maximum(g.forecast_variance_delta.to_numpy(float),1e-10)
    qlike=np.log(var)+rv/var
    var_mse=float(np.mean((rv-var)**2))
    hit01=(g.actual_delta.to_numpy(float)<=g.forecast_q01_delta.to_numpy(float))
    hit05=(g.actual_delta.to_numpy(float)<=g.forecast_q05_delta.to_numpy(float))
    n=len(g); k01=int(hit01.sum()); k05=int(hit05.sum())
    bt01=binomtest(k01,n,.01,alternative="two-sided") if n else None
    bt05=binomtest(k05,n,.05,alternative="two-sided") if n else None
    hist_var=np.maximum(g.historical20_variance.to_numpy(float),1e-10)
    hist_qlike=np.log(hist_var)+rv/hist_var
    hist_mse=float(np.mean((rv-hist_var)**2))
    return {"event":event_name,"status":"ok","n_forecasts":n,"n_refits":int(g.refit_now.sum()),
        "GARCH_QLIKE":float(np.mean(qlike)),"GARCH_MSE_variance_proxy":var_mse,
        "GARCH_lower_VaR01_exception_rate":float(np.mean(hit01)),"GARCH_lower_VaR05_exception_rate":float(np.mean(hit05)),
        "GARCH_lower_VaR01_exceptions":k01,"GARCH_lower_VaR05_exceptions":k05,
        "GARCH_VaR01_binomial_p":float(bt01.pvalue) if bt01 else np.nan,
        "GARCH_VaR05_binomial_p":float(bt05.pvalue) if bt05 else np.nan,
        "Historical20_QLIKE":float(np.mean(hist_qlike)),"Historical20_MSE_variance_proxy":hist_mse,
        "mean_forecast_sigma":float(np.mean(g.forecast_sigma_delta)),
        "note":"Realized variance proxy is squared AR-GARCH residual; lower-tail VaR exceptions use Student-t conditional quantiles."}

def main():
    ap=argparse.ArgumentParser(description="E14 regime-aware GBM/FBM/Brownian Bridge and Hurst/GARCH diagnostics")
    ap.add_argument("--data",default=str(Path(__file__).resolve().parents[2] / "data" / "processed" / "original_dataset_daily_asof.csv"))
    ap.add_argument("--common-predictions",default=str(Path(__file__).resolve().parents[2] / "experiments" / "03_common_budget_benchmark" / "results" / "all_models_test_predictions.csv"))
    ap.add_argument("--output",default=str(Path(__file__).resolve().parents[2] / "experiments" / "06_e14_regime_stochastic" / "results_new_run"))
    ap.add_argument("--n-sims",type=int,default=1000)
    ap.add_argument("--bootstrap-reps",type=int,default=300)
    ap.add_argument("--lo-null-reps",type=int,default=500)
    ap.add_argument("--garch-refit-step",type=int,default=10)
    ap.add_argument("--quick-test",action="store_true")
    ap.add_argument("--seed",type=int,default=42)
    args=ap.parse_args(); out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(args.data,parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    dates=pd.to_datetime(df.date); prices=pd.to_numeric(df.wti,errors="coerce").to_numpy(float)
    deltas=np.diff(prices); delta_dates=dates.iloc[1:].reset_index(drop=True)
    events=EVENTS[:2] if args.quick_test else EVENTS
    n_sims=100 if args.quick_test else args.n_sims
    reps=20 if args.quick_test else args.bootstrap_reps
    lo_reps=50 if args.quick_test else args.lo_null_reps
    garch_refit_step=30 if args.quick_test else args.garch_refit_step
    event_metrics=[]; forecast_rows=[]; diag_rows=[]; bridge_rows=[]
    garch_forecasts_all=[]; garch_metrics=[]; garch_status=[]
    pairwise_bootstrap_parts=[]
    print(f"WTI observations={len(df)}; simulations={n_sims}; bootstrap={reps}",flush=True)
    for ei,event in enumerate(events):
        start=pd.Timestamp(event["start"]); end=pd.Timestamp(event["end"])
        idx=np.where((dates>=start)&(dates<=end))[0]
        if len(idx)<80:
            print(f"Skip {event['event']}: only {len(idx)} observations",flush=True); continue
        s,e=int(idx[0]),int(idx[-1])
        # Descriptive event and pre-event persistence diagnostics.
        pre_start=max(0,s-750)
        pre_deltas=np.diff(prices[pre_start:s+1])
        event_deltas=np.diff(prices[s:e+1])
        for sample_name,xx in (("pre_event",pre_deltas),("event",event_deltas)):
            bmed,blo,bhi=moving_block_bootstrap_dfa(xx,reps=reps,block=20,seed=args.seed+ei)
            lo_test=lo_modified_rs_ar1_bootstrap(xx,q=10,reps=lo_reps,seed=args.seed+500+ei+(0 if sample_name=="pre_event" else 100))
            row={"event":event["event"],"sample":sample_name,"n":len(xx),
                 "hurst_rs":rs_hurst(xx),"hurst_dfa":dfa_hurst(xx),"hurst_gph":gph_hurst(xx),
                 "lo_modified_rs_q10":lo_modified_rs_stat(xx,q=10),**lo_test,
                 "dfa_h_bootstrap_median":bmed,"dfa_h_bootstrap_ci95_low":blo,"dfa_h_bootstrap_ci95_high":bhi}
            if sample_name=="pre_event": row.update(garch_diagnostics(xx))
            diag_rows.append(row)

        # Retrospective Brownian Bridge; explicitly not scored as forecast.
        bb=brownian_bridge_retrospective(prices[s:e+1],pre_deltas,n_sims=n_sims,seed=args.seed+ei)
        if bb:
            bmean,blo,bhi=bb
            for k,ix0 in enumerate(range(s,e+1)):
                bridge_rows.append({"event":event["event"],"date":dates.iloc[ix0],"actual_price":prices[ix0],
                    "bridge_conditional_mean":bmean[k],"bridge_q05":blo[k],"bridge_q95":bhi[k],
                    "evaluation_role":"RETROSPECTIVE_ONLY_future_endpoint_conditioned"})

        print(f"[E14] {event['event']} ({len(idx)} rows)",flush=True)
        # Estimate the long-memory parameter only from information available
        # before this event, then hold it fixed throughout the event backtest.
        event_H = float(np.clip(dfa_hurst(pre_deltas), 0.05, 0.95))
        for h in (1,5,20):
            step=h  # non-overlapping forecast origins within each event
            origins=range(s,e-h,step)
            for k,t in enumerate(origins):
                train_start=max(0,t-750)
                train_prices=prices[train_start:t+1]
                train_deltas=np.diff(train_prices)
                if len(train_deltas)<120 or not np.all(np.isfinite(train_deltas)): continue
                p0=float(prices[t]); p1=float(prices[t+h])
                # Persistence benchmark.
                forecasts={"Persistence":{"samples":np.array([p0]),"role":"forecast"}}
                # GBM is only defined for positive price levels. Retain it when
                # enough positive adjacent training pairs and current P_t > 0.
                gb=gbm_sim(p0,train_prices,h,n_sims=n_sims,seed=args.seed+1000+ei*10000+t)
                if gb is not None:
                    sim,mu_g,sig_g,nlr=gb
                    forecasts["GBM"]={"samples":sim,"role":"forecast","mu_log":mu_g,"sigma_log":sig_g,"n_log_returns":nlr}
                # Additive FBM is valid with negative and zero WTI levels.
                try:
                    sim_f,H,mu_f,sig_f=fbm_conditional_sim(train_deltas,h,event_H,n_sims=n_sims,seed=args.seed+2000+ei*10000+t)
                    sim_price=p0+sim_f
                    forecasts["FBM"]={"samples":sim_price,"role":"forecast","H":H,"mu_increment":mu_f,"sigma_increment":sig_f}
                except Exception as exc:
                    forecasts["FBM"]={"samples":None,"role":"skip","skip_reason":str(exc)}

                for model_name,info in forecasts.items():
                    sims=info.get("samples")
                    if sims is None: continue
                    sims=np.asarray(sims,float)
                    pred=float(np.mean(sims)); lo=float(np.quantile(sims,.05)); hi=float(np.quantile(sims,.95))
                    forecast_rows.append({"event":event["event"],"horizon":h,"origin_date":dates.iloc[t],
                        "target_date":dates.iloc[t+h],"origin_price":p0,"actual_price":p1,
                        "model":model_name,"predicted_price_mean":pred,"predicted_price_median":float(np.median(sims)),
                        "predicted_q05":(lo if model_name!="Persistence" else np.nan),
                        "predicted_q95":(hi if model_name!="Persistence" else np.nan),
                        "interval_90_covered":(bool(lo<=p1<=hi) if model_name!="Persistence" else np.nan),
                        "interval_90_width":(hi-lo if model_name!="Persistence" else np.nan),"simulation_count":len(sims),
                        "hurst_H":info.get("H",np.nan),"drift_or_mu":info.get("mu_increment",info.get("mu_log",np.nan)),
                        "sigma":info.get("sigma_increment",info.get("sigma_log",np.nan)),
                        "role":info.get("role","forecast")})
            print(f"  horizon={h} origins={len(list(range(s,e-h,step)))}",flush=True)

    # Rolling one-step-ahead AR(1)-GARCH(1,1)-t volatility forecasts.
    for ei,event in enumerate(events):
        idx=np.where((dates>=pd.Timestamp(event["start"]))&(dates<=pd.Timestamp(event["end"])))[0]
        if len(idx)<80: continue
        s,e=int(idx[0]),int(idx[-1])
        gf,status=garch_rolling_event_forecasts(prices,dates,s,e,train_window=750,refit_step=garch_refit_step)
        if len(gf):
            # The rolling GARCH function already returns an event column; assign
            # the label directly instead of inserting a duplicate column.
            gf["event"] = event["event"]
            garch_forecasts_all.append(gf)
        status["event"]=event["event"]; garch_status.append(status)
        garch_metrics.append(score_garch_rolling(gf,event["event"]))
        print(f"[E14-GARCH] {event['event']}: {status}",flush=True)

    # Preserve stochastic rolling forecasts as one evaluation protocol.
    stochastic_forecasts = pd.DataFrame(forecast_rows)
    common_rows=[]
    # Bring the already-computed V3.1 common-budget ML predictions into the
    # COVID/Ukraine event windows only. These are frozen V3.1 holdout-origin
    # predictions, so they are reported separately rather than pooled with
    # rolling/re-estimated stochastic forecasts.
    common_path=Path(args.common_predictions)
    if common_path.exists():
        cp=pd.read_csv(common_path,parse_dates=["origin_date","target_date"])
        colmap={"Persistence":"persistence_price","XGBoost_WTI_only":"xgb_lag_price",
                "XGBoost_all_features":"xgb_full_price","NARX":"narx_price",
                "ANN":"ann_price","LSTM":"lstm_price"}
        for event in events:
            es=pd.Timestamp(event["start"]); ee=pd.Timestamp(event["end"])
            sub=cp[(cp.origin_date>=es)&(cp.origin_date<=ee)&(cp.target_date<=ee)]
            for _,r in sub.iterrows():
                for model_name,col in colmap.items():
                    if col not in sub.columns or not np.isfinite(r[col]): continue
                    common_rows.append({"event":event["event"],"horizon":int(r.horizon),
                        "origin_date":r.origin_date,"target_date":r.target_date,"origin_price":float(r.origin_price),
                        "actual_price":float(r.actual_price),"model":model_name,"predicted_price_mean":float(r[col]),
                        "predicted_price_median":float(r[col]),"predicted_q05":np.nan,"predicted_q95":np.nan,
                        "interval_90_covered":np.nan,"interval_90_width":np.nan,"simulation_count":0,
                        "hurst_H":np.nan,"drift_or_mu":np.nan,"sigma":np.nan,"role":"existing_common_budget_holdout"})

    common_df=pd.DataFrame(common_rows)
    forecasts=pd.concat([stochastic_forecasts,common_df],ignore_index=True) if len(common_df) else stochastic_forecasts
    if len(forecasts):
        forecasts.to_csv(out/"e14_event_forecasts.csv",index=False)
    # Score stochastic models only under the rolling-origin protocol.
    if len(stochastic_forecasts):
        for keys,g in stochastic_forecasts.groupby(["event","horizon","model"]):
            event_name,h,model=keys
            mae=float(np.mean(np.abs(g.actual_price-g.predicted_price_mean)))
            rmse=float(np.sqrt(np.mean((g.actual_price-g.predicted_price_mean)**2)))
            mase_denom=float(np.mean(np.abs(np.diff(prices[max(0,np.searchsorted(dates.values,pd.Timestamp(g.origin_date.min()).to_datetime64())-750):np.searchsorted(dates.values,pd.Timestamp(g.origin_date.min()).to_datetime64())+1]))))
            da=float(np.mean(np.sign(g.actual_price-g.origin_price)==np.sign(g.predicted_price_mean-g.origin_price)))
            event_metrics.append({"event":event_name,"horizon":h,"model":model,"n_forecasts":len(g),
                "MAE_USD":mae,"RMSE_USD":rmse,"MASE":mae/max(mase_denom,1e-8),"Directional_Accuracy":da,
                "coverage_90":float(g.interval_90_covered.mean()),"mean_width_90_USD":float(g.interval_90_width.mean())})
        met=pd.DataFrame(event_metrics); met.to_csv(out/"e14_event_metrics.csv",index=False)
        pairwise_bootstrap_parts.append(moving_block_bootstrap_pairwise(
            stochastic_forecasts,reps=reps,block_lengths=(5,10,20),seed=args.seed+700))
    if len(common_df):
        common_metrics=[]
        for keys,g in common_df.groupby(["event","horizon","model"]):
            event_name,h,model=keys
            mae=float(np.mean(np.abs(g.actual_price-g.predicted_price_mean)))
            rmse=float(np.sqrt(np.mean((g.actual_price-g.predicted_price_mean)**2)))
            da=float(np.mean(np.sign(g.actual_price-g.origin_price)==np.sign(g.predicted_price_mean-g.origin_price)))
            common_metrics.append({"event":event_name,"horizon":h,"model":model,"n_forecasts":len(g),
                "MAE_USD":mae,"RMSE_USD":rmse,"Directional_Accuracy":da,
                "evaluation_protocol":"frozen V3.1 common-budget holdout slice"})
        pd.DataFrame(common_metrics).to_csv(out/"e14_common_budget_event_metrics.csv",index=False)
    if len(forecasts):
        # Plot one file per event, showing available rolling stochastic and
        # frozen V3.1 ML forecasts; chart is descriptive, not a pooled ranking.
        for event_name,g0 in forecasts.groupby("event"):
            h=1; g=g0[g0.horizon==h]
            if len(g):
                plt.figure(figsize=(12,4)); plt.plot(g.target_date,g.actual_price,label="Actual",lw=1)
                for name,gm in g.groupby("model"):
                    plt.plot(gm.target_date,gm.predicted_price_mean,label=name,lw=.9)
                plt.title(f"E14 one-step event forecasts: {event_name}"); plt.ylabel("USD/bbl"); plt.legend(); plt.tight_layout()
                plt.savefig(out/f"e14_{event_name}_h1.png",dpi=150); plt.close()
    pd.DataFrame(diag_rows).to_csv(out/"e14_hurst_garch_diagnostics.csv",index=False)
    pd.DataFrame(bridge_rows).to_csv(out/"e14_brownian_bridge_retrospective.csv",index=False)
    pd.concat(garch_forecasts_all,ignore_index=True).to_csv(out/"e14_garch_rolling_forecasts.csv",index=False) if garch_forecasts_all else pd.DataFrame().to_csv(out/"e14_garch_rolling_forecasts.csv",index=False)
    pd.DataFrame(garch_metrics).to_csv(out/"e14_garch_rolling_metrics.csv",index=False)
    pd.DataFrame(garch_status).to_csv(out/"e14_garch_rolling_status.csv",index=False)
    if pairwise_bootstrap_parts and any(len(x) for x in pairwise_bootstrap_parts):
        pd.concat([x for x in pairwise_bootstrap_parts if len(x)],ignore_index=True).to_csv(out/"e14_mbb_pairwise_model_differences.csv",index=False)
    else:
        pd.DataFrame().to_csv(out/"e14_mbb_pairwise_model_differences.csv",index=False)
    (out/"e14_run_manifest.json").write_text(json.dumps({"events":events,"horizons":[1,5,20],"simulations":n_sims,
        "bootstrap_reps":reps,"lo_null_bootstrap_reps":lo_reps,"garch_refit_step":garch_refit_step,
        "methods_added":["AR(1)-null parametric bootstrap for Lo modified R/S","paired moving-block bootstrap of MAE/RMSE differences",
                         "rolling one-step AR(1)-GARCH(1,1)-Student-t volatility forecast with QLIKE/MSE/VaR exceptions"],
        "forecast_methods":["Persistence","GBM (positive-price domain only)","conditional additive FBM"],
        "brownian_bridge":"retrospective-only; conditioned on observed event end price; excluded from forecast leaderboard",
        "common_budget_predictions_included":str(Path(args.common_predictions).exists()),
        "negative_WTI":"handled by additive price-difference FBM; GBM omitted at non-positive origin prices",
        "lo_modified_rs_inference":"parametric bootstrap under estimated AR(1) short-memory null; not tabulated Lo asymptotic critical values",
        "garch_rolling":"one-step ahead; refit every configured number of origins; Student-t VaR based on forecast variance",
        "note":"Event windows are study-defined windows around major shocks; they are not asserted to be the exact eight windows of Celik et al. (2026). MBB tests with small event-origin counts are exploratory."},indent=2),encoding="utf-8")
    print(f"[E14] Complete. Output: {out.resolve()}",flush=True)

if __name__ == "__main__":
    main()
