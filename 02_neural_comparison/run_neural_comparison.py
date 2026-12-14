#!/usr/bin/env python3
"""Add NARX, ANN and LSTM comparisons on the exact V3.1 WTI split.

This add-on imports data construction, feature alignment, split rules, metrics,
DM test and conformal helpers from the V3.1 run_experiments.py in the same folder.
"""
from __future__ import annotations
import os, sys, json, csv, math, random, argparse, warnings
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.exceptions import ConvergenceWarning
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import sys as _sys
from pathlib import Path as _Path
PROJECT_ROOT = _Path(__file__).resolve().parents[2]  # [merge] gốc dự án
_sys.path.insert(0, str(PROJECT_ROOT / 'src' / 'core'))  # [merge] lõi V3.1 dùng chung
import run_experiments as v31

SEED = 42
CV_FOLDS = 2
MLP_CONFIGS = [
    {'hidden_layer_sizes': (32, 16), 'alpha': 1e-3, 'learning_rate_init': 1e-3},
    {'hidden_layer_sizes': (64, 32), 'alpha': 1e-2, 'learning_rate_init': 5e-4},
]
LSTM_CONFIGS = [
    {'hidden_size': 16, 'epochs': 18, 'lr': 1e-3},
    {'hidden_size': 32, 'epochs': 22, 'lr': 1e-3},
]


def seed_everything(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(1)


def make_mlp(cfg, seed=SEED):
    return Pipeline([
        ('imputer', SimpleImputer(strategy='median', keep_empty_features=True)),
        ('scaler', StandardScaler()),
        ('mlp', MLPRegressor(
            hidden_layer_sizes=tuple(cfg['hidden_layer_sizes']),
            activation='relu', solver='adam', alpha=float(cfg['alpha']),
            learning_rate_init=float(cfg['learning_rate_init']),
            max_iter=120, tol=1e-3, n_iter_no_change=12,
            early_stopping=False, shuffle=True, random_state=seed,
            batch_size=128, verbose=False))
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
    """Fit univariate sequence-to-one LSTM; scalers are fitted on train only."""
    seed_everything(seed)
    x_mu = float(np.mean(X_train)); x_sd = float(np.std(X_train))
    if not np.isfinite(x_sd) or x_sd < 1e-9: x_sd = 1.0
    y_mu = float(np.mean(y_train)); y_sd = float(np.std(y_train))
    if not np.isfinite(y_sd) or y_sd < 1e-9: y_sd = 1.0
    Xtr = ((X_train - x_mu) / x_sd).astype(np.float32)
    Xev = ((X_eval - x_mu) / x_sd).astype(np.float32)
    ytr = ((y_train - y_mu) / y_sd).astype(np.float32)
    tx = torch.from_numpy(Xtr).unsqueeze(-1)
    ty = torch.from_numpy(ytr)
    loader = DataLoader(TensorDataset(tx, ty), batch_size=512, shuffle=True,
                        drop_last=False)
    model = LSTMRegressor(int(cfg['hidden_size']))
    optim = torch.optim.Adam(model.parameters(), lr=float(cfg['lr']))
    loss_fn = nn.MSELoss()
    model.train()
    for _ in range(int(cfg['epochs'])):
        for xb, yb in loader:
            optim.zero_grad(set_to_none=True)
            yp = model(xb)
            loss = loss_fn(yp, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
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


def tune_mlp(X, y_delta, horizon, label, configs=MLP_CONFIGS, n_splits=CV_FOLDS):
    folds = v31.make_expanding_folds(len(y_delta), n_splits=n_splits,
                                     gap=horizon, initial_fraction=0.5)
    rows=[]; scores=[]
    for cid,cfg in enumerate(configs,1):
        rmses=[]; maes=[]
        for fold_id,(itr,iva) in enumerate(folds,1):
            model=make_mlp(cfg, seed=SEED+fold_id)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', ConvergenceWarning)
                model.fit(X[itr], y_delta[itr])
            pred=model.predict(X[iva])
            rmse=float(np.sqrt(np.mean((y_delta[iva]-pred)**2)))
            mae=float(np.mean(np.abs(y_delta[iva]-pred)))
            rmses.append(rmse); maes.append(mae)
            rows.append({'horizon':horizon,'model':label,'candidate':cid,'fold':fold_id,
                         'n_train':len(itr),'n_validation':len(iva),
                         'RMSE_delta':rmse,'MAE_delta':mae,
                         'params_json':json.dumps(cfg,sort_keys=True)})
        scores.append((float(np.mean(rmses)),cid,cfg,float(np.mean(maes)),rmses,maes))
    scores.sort(key=lambda z:z[0])
    best=scores[0]
    return best[2],rows,{'mean_cv_RMSE_delta':best[0],'mean_cv_MAE_delta':best[3],
                         'selected_candidate':best[1],
                         'selected_params_json':json.dumps(best[2],sort_keys=True),
                         'n_folds':n_splits}


def tune_lstm(Xseq, y_delta, horizon, configs=LSTM_CONFIGS, n_splits=CV_FOLDS):
    folds=v31.make_expanding_folds(len(y_delta),n_splits=n_splits,
                                   gap=horizon,initial_fraction=0.5)
    rows=[]; scores=[]
    for cid,cfg in enumerate(configs,1):
        print(f'          LSTM config {cid}/{len(configs)} start',flush=True)
        rmses=[]; maes=[]
        for fold_id,(itr,iva) in enumerate(folds,1):
            print(f'            LSTM fold {fold_id}/{len(folds)} train={len(itr)} valid={len(iva)}',flush=True)
            pred=fit_lstm_predict(Xseq[itr],y_delta[itr],Xseq[iva],cfg,
                                  seed=SEED+100*fold_id+cid)
            rmse=float(np.sqrt(np.mean((y_delta[iva]-pred)**2)))
            mae=float(np.mean(np.abs(y_delta[iva]-pred)))
            rmses.append(rmse); maes.append(mae)
            print(f'            LSTM fold {fold_id} done rmse={rmse:.4f}',flush=True)
            rows.append({'horizon':horizon,'model':'LSTM_WTI_20step','candidate':cid,
                         'fold':fold_id,'n_train':len(itr),'n_validation':len(iva),
                         'RMSE_delta':rmse,'MAE_delta':mae,
                         'params_json':json.dumps(cfg,sort_keys=True)})
        scores.append((float(np.mean(rmses)),cid,cfg,float(np.mean(maes)),rmses,maes))
    scores.sort(key=lambda z:z[0]); best=scores[0]
    return best[2],rows,{'mean_cv_RMSE_delta':best[0],'mean_cv_MAE_delta':best[3],
                         'selected_candidate':best[1],
                         'selected_params_json':json.dumps(best[2],sort_keys=True),
                         'n_folds':n_splits}


def holm(pvals):
    p=np.asarray(pvals,float); order=np.argsort(p); out=np.empty(len(p)); run=0.0
    for rank,idx in enumerate(order):
        run=max(run,min(1.0,(len(p)-rank)*p[idx])); out[idx]=run
    return out


def make_plot(df, h, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    sub=df[df.horizon==h].copy()
    plt.figure(figsize=(14,5))
    plt.plot(pd.to_datetime(sub.target_date),sub.actual_price,label='Actual',lw=1.5,color='black')
    cols=[('persistence_price','Persistence'),('xgb_lag_forecast_price','XGBoost WTI-only'),
          ('xgb_full_forecast_price','XGBoost all features'),('narx_forecast_price','NARX'),
          ('ann_forecast_price','ANN'),('lstm_forecast_price','LSTM')]
    colors=['#707070','#2878B5','#E28A2B','#279B73','#9456A6','#C64E52']
    for (c,l),color in zip(cols,colors):
        if c in sub and sub[c].notna().any():
            plt.plot(pd.to_datetime(sub.target_date),sub[c],label=l,lw=1.0,alpha=.9,color=color)
    plt.title(f'WTI actual vs forecast: horizon {h} sessions')
    plt.xlabel('Target date'); plt.ylabel('USD/barrel'); plt.legend(ncol=3)
    plt.tight_layout(); plt.savefig(out/f'comparison_actual_predicted_h{h}.png',dpi=180); plt.close()


def main(input_path, reference_dir, outdir, quick=False, skip_lstm=False, horizons=None):
    seed_everything()
    horizons = [1, 5, 20] if horizons is None else list(horizons)
    out=Path(outdir); out.mkdir(parents=True,exist_ok=True)
    n_splits=2
    mlp_cfgs=MLP_CONFIGS[:1] if quick else MLP_CONFIGS
    lstm_cfgs=LSTM_CONFIGS[:1] if quick else LSTM_CONFIGS
    print('[1/7] Load original V3.1 source workbook and build identical feature frame...',flush=True)
    tables,audit=v31.read_original_workbook(str(input_path))
    dates,y,features,e2_names,e3_names,raw=v31.build_daily_frame(tables)
    cutoff=int(math.floor(0.8*len(dates)))
    print(f'      WTI={len(y)}; cutoff index={cutoff}; first holdout date={dates[cutoff]}',flush=True)

    # Preserve the V3.1 reference outputs as the common comparison baseline.
    ref=Path(reference_dir)
    base_metrics=pd.read_csv(ref/'metrics_all_experiments.csv')
    base_preds=pd.read_csv(ref/'test_predictions_all_horizons.csv')
    base_metrics=base_metrics[base_metrics.horizon.isin(horizons)].copy()
    base_preds=base_preds[base_preds.horizon.isin(horizons)].copy()
    all_summary=[]; tuning_rows=[]; pred_rows=[]; conf_rows=[]; conf_pred_rows=[]
    print('[2/7] Train/tune NARX, ANN and LSTM using identical V3.1 origin split...',flush=True)

    for h in horizons:
        X3,target_prices,origins,target_dates,origin_idx,names3=v31.supervised_for_horizon(
            dates,y,features,e3_names,h)
        origin_prices=np.asarray(features['wti_lag_0'][origin_idx],float)
        y_delta=target_prices-origin_prices
        target_pos=origin_idx+h
        trmask=target_pos<cutoff
        temask=origin_idx>=cutoff
        if not (np.any(trmask) and np.any(temask)):
            raise ValueError(f'Empty split for h={h}')
        # Verify the exact same counts and origin/target dates as V3.1 reference forecasts.
        refh=base_preds[base_preds.horizon==h].reset_index(drop=True)
        test_idx=np.where(temask)[0]
        if len(refh)!=len(test_idx):
            raise AssertionError(f'h={h}: reference n_test={len(refh)} vs reconstructed={len(test_idx)}')
        if str(origins[temask][0])!=str(refh.origin_date.iloc[0]) or str(target_dates[temask][0])!=str(refh.target_date.iloc[0]):
            raise AssertionError(f'h={h}: V3.1 split dates do not match reference output')
        Xdev,Xtest=X3[trmask],X3[temask]
        ydev,ytest=y_delta[trmask],y_delta[temask]
        tprice_dev,tprice_test=target_prices[trmask],target_prices[temask]
        oprice_dev,oprice_test=origin_prices[trmask],origin_prices[temask]
        odate_dev,odate_test=origins[trmask],origins[temask]
        tdate_dev,tdate_test=target_dates[trmask],target_dates[temask]
        cal_start=int(math.floor(0.85*len(ydev)))
        core_n=cal_start

        # NARX: four latest known WTI observations + 34 as-of exogenous series.
        narx_cols=[f'wti_lag_{i}' for i in range(4)] + [n for n in names3 if n.startswith('exog_')]
        narx_idx=[names3.index(n) for n in narx_cols]
        X_narx=X3[:,narx_idx]
        # ANN: the four latest WTI values only (the univariate autoregressive ANN form).
        ann_cols=[f'wti_lag_{i}' for i in range(4)]
        ann_idx=[names3.index(n) for n in ann_cols]
        X_ann=X3[:,ann_idx]
        # LSTM: last 20 WTI closes at each forecast origin (univariate sequence).
        X_lstm=make_lstm_sequences(y,origin_idx,window=20)
        Xn_dev,Xn_test=X_narx[trmask],X_narx[temask]
        Xa_dev,Xa_test=X_ann[trmask],X_ann[temask]
        Xl_dev,Xl_test=X_lstm[trmask],X_lstm[temask]
        Xn_core,Xn_cal=Xn_dev[:core_n],Xn_dev[core_n:]
        Xa_core,Xa_cal=Xa_dev[:core_n],Xa_dev[core_n:]
        Xl_core,Xl_cal=Xl_dev[:core_n],Xl_dev[core_n:]
        y_core,y_cal=ydev[:core_n],ydev[core_n:]
        core_origin_price=oprice_dev[:core_n]
        cal_origin_price=oprice_dev[core_n:]

        # Five-fold expanding validation on the V3.1 core; each fold has a horizon gap.
        print(f'      h={h}: dev={len(ydev)}, core={core_n}, cal={len(ycal:=ydev[core_n:])}, holdout={len(ytest)}',flush=True)
        narx_cfg,nrows,ncv=tune_mlp(Xn_core,y_core,h,'NARX_MLP_exogenous',mlp_cfgs,n_splits=n_splits)
        print(f'        NARX tuning done: {ncv["mean_cv_RMSE_delta"]:.4f}',flush=True)
        ann_cfg,arows,acv=tune_mlp(Xa_core,y_core,h,'ANN_WTI_4lags',mlp_cfgs,n_splits=n_splits)
        print(f'        ANN tuning done: {acv["mean_cv_RMSE_delta"]:.4f}',flush=True)
        tuning_rows += nrows+arows
        lrows=[]
        if not skip_lstm:
            lstm_cfg,lrows,lcv=tune_lstm(Xl_core,y_core,h,lstm_cfgs,n_splits=n_splits)
            print(f'        LSTM tuning done: {lcv["mean_cv_RMSE_delta"]:.4f}',flush=True)
            tuning_rows += lrows
        else:
            lstm_cfg=None; lcv={'mean_cv_RMSE_delta':np.nan,'mean_cv_MAE_delta':np.nan,
                                'selected_candidate':'skipped','selected_params_json':'{}','n_folds':0}

        # Fit final point models on the complete V3.1 development set.
        narx=make_mlp(narx_cfg,SEED+h); ann=make_mlp(ann_cfg,SEED+10+h)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',ConvergenceWarning)
            narx.fit(Xn_dev,ydev); ann.fit(Xa_dev,ydev)
        print('        final MLP fits done',flush=True)
        pred_n_delta=narx.predict(Xn_test); pred_a_delta=ann.predict(Xa_test)
        if skip_lstm:
            pred_l_delta=np.full(len(ytest),np.nan)
        else:
            pred_l_delta=fit_lstm_predict(Xl_dev,ydev,Xl_test,lstm_cfg,seed=SEED+1000+h)
            print('        final LSTM fit done',flush=True)
        price_n=oprice_test+pred_n_delta
        price_a=oprice_test+pred_a_delta
        price_l=oprice_test+pred_l_delta if not skip_lstm else pred_l_delta

        # Add metrics on the exact same holdout origin/target rows and target-price scale.
        models=[('NARX_MLP_exogenous',price_n,ncv),('ANN_WTI_4lags',price_a,acv)]
        if not skip_lstm: models.append(('LSTM_WTI_20step',price_l,lcv))
        train_series=y[:cutoff]
        for name,pred,cvres in models:
            met=v31.metrics(tprice_test,pred,oprice_test,train_series)
            all_summary.append({'horizon':h,'experiment':name,
                'target_space':'price_level_reconstructed_from_delta',**met,
                'n_test':len(tprice_test),'cv_folds':cvres['n_folds'],
                'cv_mean_RMSE_delta':cvres['mean_cv_RMSE_delta'],
                'cv_mean_MAE_delta':cvres['mean_cv_MAE_delta'],
                'selected_candidate':cvres['selected_candidate'],
                'best_params':cvres['selected_params_json']})

        # Conformal: separate core-fit model calibrates on the chronologically later calibration slice.
        conf_models=[('NARX_MLP_exogenous',Xn_core,Xn_cal,Xn_test,narx_cfg,None),
                     ('ANN_WTI_4lags',Xa_core,Xa_cal,Xa_test,ann_cfg,None)]
        if not skip_lstm: conf_models.append(('LSTM_WTI_20step',Xl_core,Xl_cal,Xl_test,None,lstm_cfg))
        for name,Xc,Xcal,Xte,mcfg,lcfg in conf_models:
            if lcfg is None:
                cm=make_mlp(mcfg,SEED+2000+h)
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore',ConvergenceWarning)
                    cm.fit(Xc,y_core)
                cal_pred=cm.predict(Xcal); test_pred=cm.predict(Xte)
            else:
                cal_pred=fit_lstm_predict(Xc,y_core,Xcal,lcfg,seed=SEED+3000+h)
                test_pred=fit_lstm_predict(Xc,y_core,Xte,lcfg,seed=SEED+3000+h)
            abs_cal=np.abs(y_cal-cal_pred)
            q=v31.conformal_quantile(abs_cal,v31.ALPHA)
            split_low=oprice_test+test_pred-q; split_high=oprice_test+test_pred+q
            adapt_low_d,adapt_high_d,adapt_q=v31.adaptive_time_series_conformal(
                abs_cal,ytest,test_pred,h,v31.ALPHA,max_window=500)
            adapt_low=oprice_test+adapt_low_d; adapt_high=oprice_test+adapt_high_d
            cov_split=float(np.mean((tprice_test>=split_low)&(tprice_test<=split_high))*100)
            cov_adapt=float(np.mean((tprice_test>=adapt_low)&(tprice_test<=adapt_high))*100)
            conf_rows.append({'horizon':h,'model':name,'nominal_coverage_pct':90.0,
                'n_calibration':len(y_cal),'n_test':len(ytest),'split_q90_USD_bbl':q,
                'split_coverage_pct':cov_split,'split_mean_width_USD_bbl':float(np.mean(split_high-split_low)),
                'adaptive_coverage_pct':cov_adapt,
                'adaptive_mean_width_USD_bbl':float(np.mean(adapt_high-adapt_low)),
                'adaptive_q_mean_USD_bbl':float(np.mean(adapt_q)),
                'best_params':json.dumps(mcfg if mcfg is not None else lcfg,sort_keys=True)})
            for j in range(len(ytest)):
                conf_pred_rows.append({'horizon':h,'model':name,'origin_date':odate_test[j],
                    'target_date':tdate_test[j],'actual_price':tprice_test[j],
                    'point_prediction_price':oprice_test[j]+test_pred[j],
                    'split_lower':split_low[j],'split_upper':split_high[j],
                    'adaptive_lower':adapt_low[j],'adaptive_upper':adapt_high[j],
                    'adaptive_q':adapt_q[j]})

        # Model predictions side by side with exact same rows as V3.1.
        for j in range(len(ytest)):
            pred_rows.append({'horizon':h,'origin_date':odate_test[j],'target_date':tdate_test[j],
                'origin_price':oprice_test[j],'actual_price':tprice_test[j],
                'actual_delta':ytest[j], 'narx_predicted_delta':pred_n_delta[j],
                'narx_forecast_price':price_n[j], 'ann_predicted_delta':pred_a_delta[j],
                'ann_forecast_price':price_a[j],
                'lstm_predicted_delta':pred_l_delta[j] if not skip_lstm else np.nan,
                'lstm_forecast_price':price_l[j] if not skip_lstm else np.nan})
        print(f"      h={h}: NARX RMSE={all_summary[-len(models)]['RMSE']:.4f}; "
              f"ANN RMSE={all_summary[-len(models)+1]['RMSE']:.4f}; "
              f"LSTM RMSE={all_summary[-1]['RMSE']:.4f}" if not skip_lstm else
              f"      h={h}: neural models complete (LSTM skipped)",flush=True)

    # Merge V3.1 baselines with newly evaluated neural models.
    new_metrics=pd.DataFrame(all_summary)
    combined=pd.concat([base_metrics,new_metrics],ignore_index=True,sort=False)
    combined.to_csv(out/'metrics_all_models.csv',index=False,encoding='utf-8-sig')
    new_metrics.to_csv(out/'neural_models_metrics.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(tuning_rows).to_csv(out/'neural_tuning_cv.csv',index=False,encoding='utf-8-sig')
    new_preds=pd.DataFrame(pred_rows)
    for _df in (base_preds,new_preds):
        for _col in ('origin_date','target_date'):
            _df[_col]=pd.to_datetime(_df[_col]).dt.strftime('%Y-%m-%d')
    new_preds.to_csv(out/'neural_test_predictions.csv',index=False,encoding='utf-8-sig')
    # Join baseline and neural predictions one-to-one by horizon/origin/target.
    merged=base_preds.merge(new_preds,on=['horizon','origin_date','target_date'],how='inner',suffixes=('_v31','_neural'),validate='one_to_one')
    for _c in ('origin_price','actual_price','actual_delta'):
        if not np.allclose(merged[f'{_c}_v31'],merged[f'{_c}_neural'],rtol=0,atol=1e-9):
            raise AssertionError(f'V3.1 and neural data differ in {_c}')
        merged[_c]=merged[f'{_c}_v31']
        merged.drop(columns=[f'{_c}_v31',f'{_c}_neural'],inplace=True)
    expected_n={1:842,5:838,20:823}
    for _h in horizons:
        _n=int((merged.horizon==_h).sum())
        if _n!=expected_n[_h]:
            raise AssertionError(f'Only {_n} matched holdout rows for horizon {_h}; expected {expected_n[_h]}')
    merged.to_csv(out/'all_models_test_predictions.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(conf_rows).to_csv(out/'neural_conformal_results.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(conf_pred_rows).to_csv(out/'neural_conformal_predictions.csv',index=False,encoding='utf-8-sig')

    # Pairwise DM comparisons across Persistence, the two XGB versions and neural models.
    dm_rows=[]
    for h in horizons:
        sub=merged[merged.horizon==h]
        act=sub.actual_price.to_numpy(float)
        predmap={'E1_Persistence':sub.persistence_price.to_numpy(float),
                 'E2_XGB_lags_only':sub.xgb_lag_forecast_price.to_numpy(float),
                 'E3_XGB_all_features':sub.xgb_full_forecast_price.to_numpy(float),
                 'NARX_MLP_exogenous':sub.narx_forecast_price.to_numpy(float),
                 'ANN_WTI_4lags':sub.ann_forecast_price.to_numpy(float)}
        if not skip_lstm: predmap['LSTM_WTI_20step']=sub.lstm_forecast_price.to_numpy(float)
        names=list(predmap)
        for loss in ['MAE','MSE']:
            for i in range(len(names)):
                for j in range(i+1,len(names)):
                    a,b=names[i],names[j]
                    dm=v31.dm_hac(act,predmap[a],predmap[b],h,loss,hac_lag=max(5,h-1))
                    dm_rows.append({'horizon':h,'model_A':a,'model_B':b,**dm})
    if dm_rows:
        adj=holm([r['p_value'] for r in dm_rows])
        for r,p in zip(dm_rows,adj): r['p_holm_global']=p
    pd.DataFrame(dm_rows).to_csv(out/'all_models_diebold_mariano.csv',index=False,encoding='utf-8-sig')

    for h in horizons: make_plot(merged,h,out)
    # Configuration / audit notes for research reproducibility.
    note=f'''# WTI V3.1 neural benchmark extension

## Purpose
NARX, ANN and LSTM were rerun on the exact V3.1 origin-time split and the same direct targets `delta = WTI[t+h] - WTI[t]`, for h=1,5,20. All final reported point metrics are calculated on reconstructed WTI price levels, matching V3.1.

## Model definitions
- NARX_MLP_exogenous: feed-forward nonlinear autoregressive-with-exogenous-inputs network. Inputs are the four most recent WTI observations (`wti_lag_0..3`) plus all 34 V3.1 as-of exogenous variables. Direct h-step delta target.
- ANN_WTI_4lags: feed-forward ANN using only the four most recent WTI observations; no external variables. Direct h-step delta target.
- LSTM_WTI_20step: univariate sequence-to-one LSTM using the last 20 WTI closes at each forecast origin. Direct h-step delta target.

## Preprocessing / leakage control
- Same raw workbook, as-of alignment, WTI dates, development cutoff, calibration segment and forecast-origin holdout as V3.1.
- Missing NARX exogenous inputs are median-imputed with medians fit on each fold's training rows only. StandardScaler is also fit inside each fold's training partition only. ANN uses the same train-only scaler pipeline; LSTM input and target standardization are calculated on the training fold only.
- No random train/test shuffle. Tuning uses {n_splits} expanding-window folds with a gap equal to the forecast horizon. Hyperparameters are selected only on the V3.1 core period. Final point models are refit on the full development period.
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
'''
    (out/'methods_neural_comparison_vi.md').write_text(note,encoding='utf-8')
    print('[7/7] Neural benchmark complete. Output:',out,flush=True)
    print('\nSUMMARY:')
    print(combined[['horizon','experiment','MAE','RMSE','R2','n_test']].to_string(index=False))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--input',default=str(PROJECT_ROOT / 'data' / 'raw' / 'dataset.xlsx'))
    ap.add_argument('--reference',default=str(PROJECT_ROOT / 'experiments' / '01_point_forecast_v31' / 'results'))
    ap.add_argument('--output',default=str(PROJECT_ROOT / 'experiments' / '02_neural_comparison' / 'results_new_run'))
    ap.add_argument('--quick-test',action='store_true')
    ap.add_argument('--skip-lstm',action='store_true')
    ap.add_argument('--horizon',type=int,choices=[1,5,20],action='append',default=None,
                    help='Run only selected horizons; repeat to select more than one.')
    args=ap.parse_args()
    main(args.input,args.reference,args.output,args.quick_test,args.skip_lstm,args.horizon)
