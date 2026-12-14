#!/usr/bin/env python3
"""WTI V3.1: direct price-change forecasting with strict forecast-origin holdout.

Reads Excel OpenXML sheets using the Python standard library, then NumPy,
scikit-learn, XGBoost, SciPy, Matplotlib and SHAP for the experiments. Outputs CSV and PNG files.
"""
from __future__ import annotations
import os, re, json, csv, math, zipfile, shutil, warnings, xml.etree.ElementTree as ET
from pathlib import Path
from datetime import datetime, timedelta, date
from bisect import bisect_right

import numpy as np
from scipy import stats
from sklearn.model_selection import ParameterGrid
from xgboost import XGBRegressor
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


START_DATE = date(2006, 10, 16)
END_DATE = date(2023, 7, 24)
ALPHA = 0.10
N_FOLDS = 10
SEED = 42


def excel_date(v):
    if isinstance(v, datetime): return v.date()
    if isinstance(v, date): return v
    if isinstance(v, (int, float)) and math.isfinite(float(v)):
        return (datetime(1899, 12, 30) + timedelta(days=float(v))).date()
    if isinstance(v, str):
        s = v.strip()
        if not s or s.startswith('#'): return None
        for fmt in ('%Y-%m-%d', '%m/%d/%Y', '%d/%m/%Y', '%Y/%m/%d'):
            try: return datetime.strptime(s, fmt).date()
            except ValueError: pass
    return None


def as_number(v):
    if v is None or isinstance(v, bool): return np.nan
    if isinstance(v, (int, float)):
        f = float(v)
        return f if math.isfinite(f) else np.nan
    if isinstance(v, str):
        s = v.strip()
        if not s or s.startswith('#') or s.lower() in {'nan','na','n/a','null'}: return np.nan
        try:
            f = float(s.replace(',', ''))
            return f if math.isfinite(f) else np.nan
        except ValueError: return np.nan
    return np.nan


def excel_col_to_num(col):
    out=0
    for ch in col: out=out*26+(ord(ch.upper())-64)
    return out


def read_original_workbook(path: str):
    """Read the simple tabular sheets through the XLSX OpenXML package.

    This avoids a slow workbook-engine inspection path on this 22-sheet source;
    artifact_tool remains the writer for the deliverable results workbook.
    """
    ns_main='{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
    ns_rel='{http://schemas.openxmlformats.org/officeDocument/2006/relationships}'
    ns_pkg='{http://schemas.openxmlformats.org/package/2006/relationships}'
    with zipfile.ZipFile(path,'r') as z:
        shared=[]
        if 'xl/sharedStrings.xml' in z.namelist():
            root=ET.fromstring(z.read('xl/sharedStrings.xml'))
            for si in root.findall(ns_main+'si'):
                shared.append(''.join((t.text or '') for t in si.iter(ns_main+'t')))
        wroot=ET.fromstring(z.read('xl/workbook.xml'))
        rroot=ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))
        relmap={r.attrib['Id']:r.attrib['Target'] for r in rroot.findall(ns_pkg+'Relationship')
                if r.attrib.get('Type','').endswith('/worksheet')}
        sheet_defs=[]
        for sh in wroot.find(ns_main+'sheets').findall(ns_main+'sheet'):
            nm=sh.attrib['name']; rid=sh.attrib.get(ns_rel+'id')
            target=relmap.get(rid)
            if target:
                target=target.lstrip('/')
                if not target.startswith('xl/'): target='xl/'+target
                sheet_defs.append((nm,target))
        tables={}; audit=[]
        for name, target in sheet_defs:
            xml=ET.fromstring(z.read(target))
            sd=xml.find(ns_main+'sheetData')
            if sd is None: continue
            rows=[]
            for row_el in sd.findall(ns_main+'row'):
                row=[]
                for cell in row_el.findall(ns_main+'c'):
                    ref=cell.attrib.get('r','')
                    m=re.match(r'([A-Z]+)',ref)
                    if not m: continue
                    col=excel_col_to_num(m.group(1))-1
                    while len(row)<=col: row.append(None)
                    typ=cell.attrib.get('t')
                    if typ=='inlineStr':
                        isel=cell.find(ns_main+'is')
                        val=''.join((t.text or '') for t in isel.iter(ns_main+'t')) if isel is not None else None
                    else:
                        vel=cell.find(ns_main+'v')
                        rawv=vel.text if vel is not None else None
                        if typ=='s' and rawv is not None:
                            try: val=shared[int(rawv)]
                            except (ValueError,IndexError): val=None
                        elif typ in {'str','e'}:
                            val=rawv
                        else:
                            if rawv is None: val=None
                            else:
                                try: val=float(rawv)
                                except ValueError: val=rawv
                    row[col]=val
                rows.append(row)
            if not rows: continue
            headers=[str(x).strip() if x is not None else '' for x in rows[0]]
            if not headers or headers[0].lower()!='date':
                audit.append({'sheet':name,'status':'skipped_no_date_header','raw_rows':max(0,len(rows)-1),
                              'variables':max(0,len(headers)-1),'observations_in_study_window':0,'columns':';'.join(headers[1:])})
                continue
            col_names=headers[1:]
            series={c:[] for c in col_names if c}
            nwin=0
            for row in rows[1:]:
                if not row: continue
                d=excel_date(row[0] if len(row)>0 else None)
                if d is None or d<START_DATE or d>END_DATE: continue
                for j,c in enumerate(col_names,start=1):
                    if not c: continue
                    v=as_number(row[j] if j<len(row) else None)
                    if not np.isnan(v):
                        series[c].append((d,v)); nwin+=1
            clean={}
            for c,items in series.items():
                items.sort(key=lambda z:z[0]); dmap={}
                for d,v in items: dmap[d]=v
                clean[c]=sorted(dmap.items(),key=lambda z:z[0])
            tables[name]=clean
            audit.append({'sheet':name,'status':'loaded','raw_rows':max(0,len(rows)-1),
                          'variables':len(clean),'observations_in_study_window':nwin,
                          'columns':';'.join(col_names)})
            print(f'      loaded {name}: {len(rows)-1} rows, {len(clean)} variables',flush=True)
    return tables,audit


def asof_align(source_items, target_dates, shift_sessions=1):
    """Last observed value as of prior WTI session; never backward-fill."""
    if not source_items: return np.full(len(target_dates), np.nan)
    sd=[x[0] for x in source_items]; sv=np.array([x[1] for x in source_items], dtype=float)
    out=np.full(len(target_dates), np.nan)
    for i in range(len(target_dates)):
        j=i-shift_sessions
        if j < 0: continue
        k=bisect_right(sd, target_dates[j])-1
        if k>=0: out[i]=sv[k]
    return out


def build_daily_frame(tables):
    if 'crude oil' not in tables or 'wti' not in tables['crude oil']:
        raise ValueError("Không tìm thấy sheet 'crude oil' với cột 'wti'.")
    wti_items=tables['crude oil']['wti']
    wti_items=[(d,v) for d,v in wti_items if START_DATE<=d<=END_DATE and not np.isnan(v)]
    wti_items.sort(key=lambda z:z[0])
    dates=[d for d,_ in wti_items]
    y=np.array([v for _,v in wti_items],dtype=float)
    if len(dates)<500: raise ValueError(f"Số quan sát WTI trong giai đoạn nghiên cứu quá ít: {len(dates)}")
    external={}
    for sheet, cols in tables.items():
        for col,items in cols.items():
            if col=='wti': continue
            # Column names in the supplied workbook are already unique.
            external[col]=asof_align(items,dates,shift_sessions=1)
    raw={c:a.copy() for c,a in external.items()}
    # Lagged WTI features; lag_0 is the last WTI close known at forecast origin t.
    feats={}
    for lag in [0,1,2,3,5,10,20]:
        arr=np.full(len(y),np.nan)
        if lag==0: arr[:]=y
        else: arr[lag:]=y[:-lag]
        feats[f'wti_lag_{lag}']=arr
    # Rolling features use observations up to and including forecast origin.
    for window in [5,10,20]:
        vals=np.full(len(y),np.nan); std=np.full(len(y),np.nan)
        for i in range(window-1,len(y)):
            block=y[i-window+1:i+1]
            vals[i]=float(np.mean(block)); std[i]=float(np.std(block,ddof=1)) if window>1 else 0.0
        feats[f'wti_roll_mean_{window}']=vals
        feats[f'wti_roll_std_{window}']=std
    # Use absolute price differences rather than percentage returns. WTI traded
    # below zero in April 2020, so ratio returns are economically ill-defined
    # around zero and can explode when prices cross zero.
    diff1=np.full(len(y),np.nan); diff5=np.full(len(y),np.nan)
    diff1[1:]=y[1:]-y[:-1]
    diff5[5:]=y[5:]-y[:-5]
    feats['wti_diff_1']=diff1; feats['wti_diff_5']=diff5
    # E2 uses WTI history features only.
    e2_names=list(feats.keys())
    # E3 adds calendar indicators and all workbook exogenous variables.
    weekday=np.array([d.weekday() for d in dates],dtype=float)
    month=np.array([d.month-1 for d in dates],dtype=float)
    feats['weekday_sin']=np.sin(2*np.pi*weekday/5.0)
    feats['weekday_cos']=np.cos(2*np.pi*weekday/5.0)
    feats['month_sin']=np.sin(2*np.pi*month/12.0)
    feats['month_cos']=np.cos(2*np.pi*month/12.0)
    for c,a in external.items(): feats[f'exog_{c}']=a
    e3_names=list(feats.keys())
    return dates,y,feats,e2_names,e3_names,raw


def family_for_feature(name):
    n=name.replace('exog_','')
    if n.startswith('wti_'): return 'WTI_history'
    if n.lower() in {'gp','coal'}: return 'Other_energy_prices'
    if n in {'TB','LTY','I','SRV','GOP','GIPIO','M2','IPI','UMP','EEPH'}: return 'Macroeconomic'
    if n in {'TEMP','co2_per_capita'}: return 'Environmental'
    if n in {'GR','EPI'}: return 'Political_policy'
    if n.endswith('LCOE') or n.startswith('AC_'): return 'Renewable_energy'
    if n in {'solarpv','solarthermal','solarpvthermalhybrid','wind','hydropower','marineandtidal','bioenergy','geothermal'}: return 'Renewable_technology_patents'
    if n.startswith(('weekday_','month_')): return 'Calendar'
    return 'Other_exogenous'


def supervised_for_horizon(dates,y,features,names,horizon):
    """Build origin-time features and future-known calendar features.

    WTI and exogenous measurements are taken only from the forecast origin.
    Calendar encodings are based on the target date, which is known in advance
    for a fixed trading-session horizon.
    """
    Xnames=list(names)
    mats=[]; ys=[]; origins=[]; target_dates=[]; origin_idx=[]
    required=[n for n in Xnames if not n.startswith('exog_')]
    calendar_names={'weekday_sin','weekday_cos','month_sin','month_cos'}
    for t in range(len(y)-horizon):
        target=t+horizon
        vals=[]
        for n in Xnames:
            if n in calendar_names:
                d=dates[target]
                if n.startswith('weekday_'):
                    value=d.weekday()
                    period=5.0
                else:
                    value=d.month-1
                    period=12.0
                angle=2*np.pi*value/period
                vals.append(float(np.sin(angle) if n.endswith('_sin') else np.cos(angle)))
            else:
                vals.append(features[n][t])
        required_vals=[features[n][t] for n in required]
        # XGBoost natively handles missing exogenous observations; no backward
        # fill is used and no future feature values enter the forecast origin.
        if not np.isfinite(y[target]) or not np.all(np.isfinite(required_vals)):
            continue
        mats.append(vals); ys.append(y[target]); origins.append(dates[t]); target_dates.append(dates[target]); origin_idx.append(t)
    return (np.asarray(mats,dtype=float), np.asarray(ys,dtype=float),
            np.array(origins,dtype=object), np.array(target_dates,dtype=object),
            np.asarray(origin_idx,dtype=int), Xnames)


def make_expanding_folds(n, n_splits=10, gap=1, initial_fraction=0.5):
    initial=max(200,int(n*initial_fraction))
    remaining=n-initial-gap*n_splits
    test_size=remaining//n_splits
    if test_size<20:
        raise ValueError(f"Không đủ dữ liệu để tạo {n_splits} folds: n={n}, test_size={test_size}")
    folds=[]
    for k in range(n_splits):
        train_end=initial+k*(test_size+gap)
        val_start=train_end+gap
        val_end=min(val_start+test_size,n)
        if val_end-val_start<10: break
        folds.append((np.arange(0,train_end),np.arange(val_start,val_end)))
    if len(folds)!=n_splits: raise ValueError(f"Chỉ tạo được {len(folds)} folds, yêu cầu {n_splits}.")
    return folds


# Wider, prespecified search space than the original two-point comparison.
# Eight candidates are evaluated with the same expanding-window folds for each
# horizon and feature set; this is a modest search, not an exhaustive optimizer.
PARAM_CANDIDATES=[
    {'n_estimators':120,'max_depth':2,'learning_rate':0.07,'min_child_weight':3,
     'subsample':0.90,'colsample_bytree':0.80,'reg_lambda':3.0,'reg_alpha':0.00},
    {'n_estimators':150,'max_depth':2,'learning_rate':0.03,'min_child_weight':5,
     'subsample':0.80,'colsample_bytree':0.80,'reg_lambda':5.0,'reg_alpha':0.10},
    {'n_estimators':250,'max_depth':2,'learning_rate':0.03,'min_child_weight':5,
     'subsample':0.90,'colsample_bytree':0.90,'reg_lambda':8.0,'reg_alpha':0.10},
    {'n_estimators':180,'max_depth':3,'learning_rate':0.03,'min_child_weight':3,
     'subsample':0.80,'colsample_bytree':0.80,'reg_lambda':5.0,'reg_alpha':0.10},
    {'n_estimators':300,'max_depth':3,'learning_rate':0.02,'min_child_weight':5,
     'subsample':0.90,'colsample_bytree':0.90,'reg_lambda':10.0,'reg_alpha':0.50},
    {'n_estimators':150,'max_depth':4,'learning_rate':0.03,'min_child_weight':5,
     'subsample':0.80,'colsample_bytree':0.90,'reg_lambda':8.0,'reg_alpha':0.20},
    {'n_estimators':250,'max_depth':4,'learning_rate':0.02,'min_child_weight':8,
     'subsample':0.90,'colsample_bytree':0.80,'reg_lambda':10.0,'reg_alpha':0.50},
    {'n_estimators':200,'max_depth':3,'learning_rate':0.05,'min_child_weight':1,
     'subsample':0.80,'colsample_bytree':0.90,'reg_lambda':3.0,'reg_alpha':0.05},
]


def new_model(params):
    return XGBRegressor(objective='reg:squarederror', eval_metric='rmse', tree_method='hist',
                        n_jobs=4, random_state=SEED, verbosity=0, **params)


def tune_xgb(X,y,horizon,label,base_out,candidates=PARAM_CANDIDATES,
             origins=None,target_dates=None,n_splits=N_FOLDS):
    folds=make_expanding_folds(len(y),n_splits,gap=horizon,initial_fraction=0.5)
    all_rows=[]; candidate_scores=[]
    for ci,params in enumerate(candidates,1):
        fold_rmse=[]; fold_mae=[]
        for fi,(itr,iva) in enumerate(folds,1):
            mdl=new_model(params)
            mdl.fit(X[itr],y[itr],verbose=False)
            pred=mdl.predict(X[iva])
            rmse=float(np.sqrt(np.mean((y[iva]-pred)**2)))
            mae=float(np.mean(np.abs(y[iva]-pred)))
            fold_rmse.append(rmse); fold_mae.append(mae)
            row={'horizon':horizon,'experiment':label,'candidate':ci,'fold':fi,
                 'n_train':len(itr),'n_validation':len(iva),'RMSE':rmse,'MAE':mae,
                 'params_json':json.dumps(params,sort_keys=True)}
            if target_dates is not None:
                row.update({'train_end_target_date':target_dates[itr[-1]],
                            'validation_start_target_date':target_dates[iva[0]],
                            'validation_end_target_date':target_dates[iva[-1]]})
            all_rows.append(row)
        candidate_scores.append((float(np.mean(fold_rmse)),ci,params,fold_rmse,fold_mae))
    candidate_scores.sort(key=lambda z:z[0])
    best=candidate_scores[0]
    cv_best_rows=[]
    for i,(itr,iva) in enumerate(folds):
        row={'horizon':horizon,'experiment':label+'_selected','fold':i+1,
             'n_train':len(itr),'n_validation':len(iva),
             'RMSE':best[3][i],'MAE':best[4][i], 'selected_candidate':best[1]}
        if target_dates is not None:
            row.update({'train_end_target_date':target_dates[itr[-1]],
                        'validation_start_target_date':target_dates[iva[0]],
                        'validation_end_target_date':target_dates[iva[-1]]})
        cv_best_rows.append(row)
    return best[2],all_rows,cv_best_rows,best[0]


def metrics(y_true,y_pred,y_origin,train_series):
    y_true=np.asarray(y_true,dtype=float); y_pred=np.asarray(y_pred,dtype=float)
    y_origin=np.asarray(y_origin,dtype=float)
    err=y_true-y_pred
    mae=float(np.mean(np.abs(err)))
    rmse=float(np.sqrt(np.mean(err**2)))
    denom=float(np.sum((y_true-np.mean(y_true))**2))
    r2=float(1-np.sum(err**2)/denom) if denom>0 else np.nan
    # MAPE is retained as a diagnostic only: negative/near-zero crude prices
    # make the usual percentage interpretation unreliable.
    mape=float(np.mean(np.abs(err)/np.maximum(np.abs(y_true),1e-8))*100)
    wape_denom=float(np.sum(np.abs(y_true)))
    wape=float(np.sum(np.abs(err))/wape_denom*100) if wape_denom>0 else np.nan
    mase_scale=float(np.mean(np.abs(np.diff(train_series)))) if len(train_series)>1 else np.nan
    mase=float(mae/mase_scale) if mase_scale and mase_scale>0 else np.nan
    actual_move=np.sign(y_true-y_origin)
    predicted_move=np.sign(y_pred-y_origin)
    da_3class=float(np.mean(predicted_move==actual_move)*100)
    moving=(actual_move!=0)
    da_moving=float(np.mean(predicted_move[moving]==actual_move[moving])*100) if np.any(moving) else np.nan
    return {'MAE':mae,'RMSE':rmse,'R2':r2,'MAPE_pct_diagnostic':mape,
            'WAPE_pct':wape,'MASE':mase,
            'Directional_Accuracy_3class_pct':da_3class,
            'Directional_Accuracy_moving_days_pct':da_moving}


def holm_adjust(pvals):
    p=np.asarray(pvals,dtype=float); m=len(p)
    order=np.argsort(p); adj=np.empty(m); running=0.0
    for rank,idx in enumerate(order):
        val=min(1.0,(m-rank)*p[idx])
        running=max(running,val)
        adj[idx]=running
    return adj


def dm_hac(y_true,pred_a,pred_b,horizon,loss='MAE',hac_lag=None):
    """Two-sided DM test with Newey-West/Bartlett HAC variance and HLN correction."""
    ya=np.asarray(y_true,dtype=float)
    ea=ya-np.asarray(pred_a,dtype=float); eb=ya-np.asarray(pred_b,dtype=float)
    d=(np.abs(ea)-np.abs(eb)) if loss=='MAE' else (ea**2-eb**2)
    n=len(d); mean=float(np.mean(d)); z=d-mean
    requested=max(horizon-1,0) if hac_lag is None else max(int(hac_lag),0)
    max_lag=min(requested,n-1)
    long_var=float(np.dot(z,z)/n)
    for lag in range(1,max_lag+1):
        gamma=float(np.dot(z[lag:],z[:-lag])/n)
        weight=1.0-lag/(max_lag+1.0)  # Bartlett/Newey-West kernel
        long_var+=2.0*weight*gamma
    long_var=max(long_var,1e-16)
    stat=mean/math.sqrt(long_var/n)
    hln_term=(n+1-2*horizon+horizon*(horizon-1)/n)/n
    if hln_term>0: stat*=math.sqrt(hln_term)
    p=float(2*stats.t.sf(abs(stat),df=max(1,n-1)))
    return {'n':n,'mean_loss_diff_A_minus_B':mean,'DM_stat':float(stat),'p_value':p,
            'loss':loss,'hac_lag':max_lag,
            'interpretation':'A worse' if mean>0 else ('A better' if mean<0 else 'Tie')}


def conformal_quantile(abs_resid, alpha=ALPHA):
    arr=np.sort(np.asarray(abs_resid,dtype=float))
    n=len(arr)
    k=int(math.ceil((n+1)*(1-alpha)))
    if k>n: return float('inf')
    return float(arr[max(0,k-1)])



def adaptive_time_series_conformal(calibration_abs_residuals,test_actual,test_prediction,
                                   horizon,alpha=ALPHA,max_window=500):
    """Prequential rolling conformal intervals with an h-step maturation delay.

    A test residual enters the calibration buffer only after its target has
    become observable, i.e. h trading sessions after the forecast origin.
    This avoids using the current or future test outcome to form its interval.
    """
    buffer=list(np.asarray(calibration_abs_residuals,dtype=float))
    actual=np.asarray(test_actual,dtype=float)
    prediction=np.asarray(test_prediction,dtype=float)
    qs=np.zeros(len(actual),dtype=float)
    lower=np.zeros(len(actual),dtype=float); upper=np.zeros(len(actual),dtype=float)
    for j in range(len(actual)):
        matured=j-horizon
        if matured>=0:
            buffer.append(float(abs(actual[matured]-prediction[matured])))
            if len(buffer)>max_window:
                buffer=buffer[-max_window:]
        q=conformal_quantile(buffer,alpha)
        qs[j]=q; lower[j]=prediction[j]-q; upper[j]=prediction[j]+q
    return lower,upper,qs


def save_csv(path, headers, rows):
    with open(path,'w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=headers,extrasaction='ignore')
        w.writeheader()
        for r in rows: w.writerow({k:(v.isoformat() if isinstance(v,(date,datetime)) else v) for k,v in r.items()})


def save_matrix_csv(path, headers, rows):
    with open(path,'w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f); w.writerow(headers); w.writerows(rows)


def create_figures(out, horizon_results, shap_info=None):
    for h, pack in horizon_results.items():
        preds=pack['predictions']
        plt.figure(figsize=(13,5))
        plt.plot(preds['target_date'],preds['actual'],label='Actual',linewidth=1.2)
        for key,label in [('persistence','Persistence'),('xgb_lag','XGBoost lags'),('xgb_full','XGBoost all features')]:
            plt.plot(preds['target_date'],preds[key],label=label,linewidth=0.9)
        plt.title(f'WTI: actual vs forecasts ({h}-trading-day horizon)')
        plt.xlabel('Target date'); plt.ylabel('WTI price (USD/barrel)'); plt.legend(); plt.grid(alpha=.2)
        plt.tight_layout(); plt.savefig(out/f'actual_vs_predicted_h{h}.png',dpi=180); plt.close()
        resid=preds['actual']-preds['xgb_full']
        plt.figure(figsize=(10,4))
        plt.plot(preds['target_date'],resid,linewidth=.8); plt.axhline(0,color='black',linewidth=.8)
        plt.title(f'XGBoost full-feature residuals ({h}-day horizon)'); plt.ylabel('Residual (USD/barrel)')
        plt.grid(alpha=.2); plt.tight_layout(); plt.savefig(out/f'residuals_h{h}.png',dpi=180); plt.close()
    if shap_info:
        # Plots are created in explain_xgb().
        pass


def permutation_importance_xgb(model,Xtest,ytest_delta,feature_names,family_map,horizon,n_repeats,seed,out):
    """Permutation feature importance, as in Hamouda, Arfaoui & Naeem (2025, The Energy Journal), Sec. IV.C.

    FI = e_perm / e_orig  (eq. 22-23), with MAE as the loss and the held-out delta-price as the target.
    FI > 1: shuffling the input worsens the forecast, i.e. the fitted model relies on it.
    FI ~ 1: no reliance.  FI < 1: shuffling happened to lower the error (noise).
    Single features are shuffled one at a time. Feature families are shuffled jointly, using ONE row
    permutation for all columns of the family so that within-family dependence is preserved.
    Every shuffle is repeated n_repeats times; the median and the 5%/95% quantiles are reported (Figure 5 style).
    This measures reliance of the fitted model on its inputs, not causal impact.
    """
    X=np.asarray(Xtest,dtype=float); y=np.asarray(ytest_delta,dtype=float); n=len(y)
    rng=np.random.default_rng(seed+int(horizon))
    e_orig=float(np.mean(np.abs(y-model.predict(X))))
    def summarise(fis):
        a=np.asarray(fis,dtype=float)
        return {'fi_median':float(np.median(a)),'fi_mean':float(a.mean()),
                'fi_q05':float(np.quantile(a,.05)),'fi_q95':float(np.quantile(a,.95)),
                'fi_std':float(a.std(ddof=1)) if len(a)>1 else 0.0}
    def repeat_shuffle(cols):
        fis=[]
        for _ in range(n_repeats):
            idx=rng.permutation(n)
            Xp=X.copy(); Xp[:,cols]=X[idx][:,cols]
            fis.append(float(np.mean(np.abs(y-model.predict(Xp))))/e_orig)
        return fis
    base={'horizon':horizon,'model':'E3_XGB_all_features','n_repeats':n_repeats,'mae_orig_delta_USD_bbl':e_orig}
    feat=[]
    for j,f in enumerate(feature_names):
        feat.append({**base,'feature':f,'family':family_map.get(f,'Other'),**summarise(repeat_shuffle([j]))})
    feat.sort(key=lambda r:r['fi_median'],reverse=True)
    for k,r in enumerate(feat,1): r['rank_median']=k
    fams=sorted({family_map.get(f,'Other') for f in feature_names})
    grp=[]
    for fam in fams:
        cols=[j for j,f in enumerate(feature_names) if family_map.get(f,'Other')==fam]
        grp.append({**base,'family':fam,'n_features':len(cols),**summarise(repeat_shuffle(cols))})
    grp.sort(key=lambda r:r['fi_median'],reverse=True)
    for k,r in enumerate(grp,1): r['rank_median']=k
    # Figure in the style of the paper's Figure 5: families (left) and top-10 single features (right)
    fig,axes=plt.subplots(1,2,figsize=(14,5.5))
    for ax,rows,lab,ttl in ((axes[0],grp,'family','Feature families (joint shuffle)'),
                            (axes[1],feat[:10],'feature','Top-10 single features')):
        rr=rows[::-1]; ypos=np.arange(len(rr))
        med=np.array([r['fi_median'] for r in rr]); lo=np.array([r['fi_q05'] for r in rr]); hi=np.array([r['fi_q95'] for r in rr])
        ax.errorbar(med,ypos,xerr=[med-lo,hi-med],fmt='o',color='black',ecolor='gray',capsize=3)
        ax.axvline(1.0,color='red',linestyle='--',linewidth=.8)
        ax.set_yticks(ypos); ax.set_yticklabels([r[lab] for r in rr]); ax.set_title(ttl)
        ax.set_xlabel('Feature importance (loss: MAE) = MAE after shuffle / original MAE'); ax.grid(alpha=.25,axis='x')
    fig.suptitle(f'Permutation feature importance, XGBoost all-features, h={horizon} holdout ({n_repeats} shuffles; median, 5-95% range)')
    fig.tight_layout(); fig.savefig(out/f'permutation_importance_h{horizon}.png',dpi=180); plt.close(fig)
    return {'features':feat,'groups':grp}


def explain_xgb(model,Xtest,feature_names,family_map,out):
    import shap
    # Use the entire held-out test set for global SHAP, not only the first 250
    # observations (which disproportionately represented the early COVID period).
    xsample=np.asarray(Xtest)
    explainer=shap.TreeExplainer(model)
    vals=np.asarray(explainer.shap_values(xsample,check_additivity=False))
    mean_abs=np.mean(np.abs(vals),axis=0)
    glob=[{'feature':f,'mean_abs_shap':float(v),'family':family_map.get(f,'Other')}
          for f,v in zip(feature_names,mean_abs)]
    glob.sort(key=lambda r:r['mean_abs_shap'],reverse=True)
    save_csv(out/'shap_global.csv',['feature','mean_abs_shap','family'],glob)
    grouped={}
    for f,v in zip(feature_names,mean_abs):
        fam=family_map.get(f,'Other'); grouped[fam]=grouped.get(fam,0.0)+float(v)
    gt=sum(grouped.values()) or 1.0
    gr=[{'family':k,'sum_mean_abs_shap':v,'share_pct':100*v/gt}
        for k,v in sorted(grouped.items(),key=lambda z:z[1],reverse=True)]
    save_csv(out/'shap_grouped.csv',['family','sum_mean_abs_shap','share_pct'],gr)
    top=glob[:20][::-1]
    plt.figure(figsize=(10,7)); plt.barh([r['feature'] for r in top],[r['mean_abs_shap'] for r in top])
    plt.title('SHAP importance for predicted WTI price change (all h=1 holdout observations)')
    plt.xlabel('Mean |SHAP value|'); plt.tight_layout()
    plt.savefig(out/'shap_global_bar.png',dpi=180); plt.close()
    try:
        shap.summary_plot(vals,xsample,feature_names=feature_names,show=False,max_display=20)
        plt.tight_layout(); plt.savefig(out/'shap_beeswarm.png',dpi=180,bbox_inches='tight'); plt.close()
    except Exception as e:
        warnings.warn(f'SHAP beeswarm skipped: {e}')
    # Deterministic, evenly spaced rows cover the complete test chronology for
    # interaction estimates while keeping the tensor's memory footprint bounded.
    inter_rows=[]
    try:
        n_inter=min(120,len(xsample))
        ids=np.unique(np.linspace(0,len(xsample)-1,n_inter,dtype=int))
        xs=xsample[ids]
        iv=np.asarray(explainer.shap_interaction_values(xs))
        if iv.ndim==4: iv=iv[0]
        absmean=np.mean(np.abs(iv),axis=0)
        for i in range(len(feature_names)):
            for j in range(i+1,len(feature_names)):
                inter_rows.append({'feature_1':feature_names[i],'feature_2':feature_names[j],
                                   'mean_abs_interaction':float(absmean[i,j]),
                                   'family_1':family_map.get(feature_names[i],'Other'),
                                   'family_2':family_map.get(feature_names[j],'Other')})
        inter_rows.sort(key=lambda r:r['mean_abs_interaction'],reverse=True)
        save_csv(out/'shap_interactions_top.csv',
                 ['feature_1','feature_2','mean_abs_interaction','family_1','family_2'],inter_rows[:100])
        topi=inter_rows[:20][::-1]
        plt.figure(figsize=(10,7))
        plt.barh([r['feature_1']+' × '+r['feature_2'] for r in topi],
                 [r['mean_abs_interaction'] for r in topi])
        plt.title('Top interactions for predicted WTI price change (120 holdout observations)')
        plt.xlabel('Mean |SHAP interaction|'); plt.tight_layout()
        plt.savefig(out/'shap_interactions_top.png',dpi=180); plt.close()
        save_csv(out/'shap_interaction_sample_indices.csv',['test_row_index'],
                 [{'test_row_index':int(i)} for i in ids])
    except Exception as e:
        save_csv(out/'shap_interactions_top.csv',
                 ['feature_1','feature_2','mean_abs_interaction','family_1','family_2'],[])
        warnings.warn(f'SHAP interactions unavailable: {e}')
    return {'global':glob,'grouped':gr,'interactions':inter_rows}



def nested_time_series_validation(X_by_experiment, y_delta, origin_prices,
                                  target_prices, origin_dates, target_dates,
                                  horizon, candidates, outer_splits=4, inner_splits=3):
    """Nested rolling-origin CV: inner folds choose parameters; outer folds assess selection."""
    outer_folds = make_expanding_folds(
        len(y_delta), n_splits=outer_splits, gap=horizon, initial_fraction=0.60
    )
    inner_rows=[]
    outer_rows=[]
    fold_rows=[]
    for outer_id, (outer_train, outer_valid) in enumerate(outer_folds, start=1):
        # Persistence is scored on the exact same outer validation observations.
        for j in outer_valid:
            outer_rows.append({
                'horizon':horizon, 'outer_fold':outer_id, 'experiment':'E1_Persistence',
                'origin_date':origin_dates[j], 'target_date':target_dates[j],
                'origin_price':float(origin_prices[j]), 'actual_price':float(target_prices[j]),
                'actual_delta':float(y_delta[j]), 'predicted_delta':0.0,
                'forecast_price':float(origin_prices[j]), 'selected_candidate':'baseline',
                'selected_params_json':'{}'
            })
        # Inner search is performed only on the prefix belonging to this outer fold.
        for experiment, X in X_by_experiment.items():
            inner_folds=make_expanding_folds(
                len(outer_train), n_splits=inner_splits, gap=horizon, initial_fraction=0.50
            )
            candidate_results=[]
            for ci, params in enumerate(candidates, start=1):
                rmses=[]; maes=[]
                for inner_id, (itr_local, iva_local) in enumerate(inner_folds, start=1):
                    itr=outer_train[itr_local]
                    iva=outer_train[iva_local]
                    model=new_model(params)
                    model.fit(X[itr], y_delta[itr], verbose=False)
                    pred_delta=model.predict(X[iva])
                    resid=y_delta[iva]-pred_delta
                    rmse=float(np.sqrt(np.mean(resid**2)))
                    mae=float(np.mean(np.abs(resid)))
                    rmses.append(rmse); maes.append(mae)
                    inner_rows.append({
                        'horizon':horizon, 'experiment':experiment,
                        'outer_fold':outer_id, 'candidate':ci, 'inner_fold':inner_id,
                        'n_train':len(itr), 'n_validation':len(iva),
                        'train_end_target_date':target_dates[itr[-1]],
                        'validation_start_target_date':target_dates[iva[0]],
                        'validation_end_target_date':target_dates[iva[-1]],
                        'RMSE_delta':rmse, 'MAE_delta':mae,
                        'params_json':json.dumps(params,sort_keys=True)
                    })
                candidate_results.append((float(np.mean(rmses)), ci, params,
                                          float(np.mean(maes))))
            candidate_results.sort(key=lambda x:x[0])
            best_rmse, best_id, best_params, best_mae=candidate_results[0]
            final_model=new_model(best_params)
            final_model.fit(X[outer_train], y_delta[outer_train], verbose=False)
            pred_delta=final_model.predict(X[outer_valid])
            pred_price=origin_prices[outer_valid]+pred_delta
            actual_price=target_prices[outer_valid]
            err=actual_price-pred_price
            fold_rows.append({
                'horizon':horizon, 'outer_fold':outer_id, 'experiment':experiment,
                'n_train':len(outer_train), 'n_validation':len(outer_valid),
                'train_end_target_date':target_dates[outer_train[-1]],
                'validation_start_target_date':target_dates[outer_valid[0]],
                'validation_end_target_date':target_dates[outer_valid[-1]],
                'MAE':float(np.mean(np.abs(err))),
                'RMSE':float(np.sqrt(np.mean(err**2))),
                'selected_candidate':best_id, 'inner_mean_RMSE_delta':best_rmse,
                'inner_mean_MAE_delta':best_mae,
                'selected_params_json':json.dumps(best_params,sort_keys=True)
            })
            for local_j, j in enumerate(outer_valid):
                outer_rows.append({
                    'horizon':horizon, 'outer_fold':outer_id, 'experiment':experiment,
                    'origin_date':origin_dates[j], 'target_date':target_dates[j],
                    'origin_price':float(origin_prices[j]), 'actual_price':float(target_prices[j]),
                    'actual_delta':float(y_delta[j]), 'predicted_delta':float(pred_delta[local_j]),
                    'forecast_price':float(pred_price[local_j]),
                    'selected_candidate':best_id,
                    'selected_params_json':json.dumps(best_params,sort_keys=True)
                })
    # Add fold-wise Persistence metrics.
    for outer_id, (outer_train, outer_valid) in enumerate(outer_folds, start=1):
        rr=[r for r in outer_rows if r['horizon']==horizon and r['outer_fold']==outer_id
            and r['experiment']=='E1_Persistence']
        actual=np.array([r['actual_price'] for r in rr],dtype=float)
        pred=np.array([r['forecast_price'] for r in rr],dtype=float)
        err=actual-pred
        fold_rows.append({
            'horizon':horizon, 'outer_fold':outer_id, 'experiment':'E1_Persistence',
            'n_train':len(outer_train), 'n_validation':len(outer_valid),
            'train_end_target_date':target_dates[outer_train[-1]],
            'validation_start_target_date':target_dates[outer_valid[0]],
            'validation_end_target_date':target_dates[outer_valid[-1]],
            'MAE':float(np.mean(np.abs(err))), 'RMSE':float(np.sqrt(np.mean(err**2))),
            'selected_candidate':'baseline', 'inner_mean_RMSE_delta':np.nan,
            'inner_mean_MAE_delta':np.nan, 'selected_params_json':'{}'
        })
    # Pooled outer-validation metrics; validation blocks are non-overlapping.
    pooled=[]
    for experiment in ['E1_Persistence']+list(X_by_experiment.keys()):
        rr=[r for r in outer_rows if r['horizon']==horizon and r['experiment']==experiment]
        actual=np.array([r['actual_price'] for r in rr],dtype=float)
        pred=np.array([r['forecast_price'] for r in rr],dtype=float)
        err=actual-pred
        denom=float(np.sum((actual-np.mean(actual))**2))
        pooled.append({
            'horizon':horizon, 'experiment':experiment, 'outer_folds':outer_splits,
            'n_outer_validation':len(rr), 'MAE':float(np.mean(np.abs(err))),
            'RMSE':float(np.sqrt(np.mean(err**2))),
            'R2':float(1-np.sum(err**2)/denom) if denom>0 else np.nan,
            'interpretation':'Pooled, non-overlapping outer validation blocks; not the final holdout.'
        })
    return inner_rows, outer_rows, fold_rows, pooled


def main(input_path, outdir, run_shap=True, check_only=False, quick_test=False, run_perm=True, perm_repeats=100):
    out=Path(outdir); out.mkdir(parents=True,exist_ok=True)
    candidates=PARAM_CANDIDATES[:2] if quick_test else PARAM_CANDIDATES
    final_cv_folds=3 if quick_test else N_FOLDS
    outer_splits=2 if quick_test else 4
    inner_splits=2 if quick_test else 3
    print('[1/9] Reading all original workbook sheets with their real dates...',flush=True)
    tables,audit=read_original_workbook(input_path)
    dates,y,features,e2_names,e3_names,raw=build_daily_frame(tables)
    print(f'      WTI observations: {len(y)} ({dates[0]} to {dates[-1]})')
    print(f'      Exogenous columns aligned as-of previous WTI session: {len(raw)}')
    if check_only:
        print('CHECK ONLY: workbook structure and WTI target are readable; no model was trained.')
        print(f'      WTI history features: {len(e2_names)} | Total features: {len(e3_names)}')
        print(f'      Output folder: {out}')
        return

    raw_headers=['date','wti']+list(raw.keys())
    raw_rows=[]
    for i,d in enumerate(dates):
        raw_rows.append([d.isoformat(),float(y[i])]+[
            None if not np.isfinite(raw[c][i]) else float(raw[c][i]) for c in raw
        ])
    save_matrix_csv(out/'original_dataset_daily_asof.csv',raw_headers,raw_rows)
    for c,a in raw.items():
        audit.append({'sheet':'aligned_feature','status':'asof_previous_session','raw_rows':'','variables':1,
                      'observations_in_study_window':int(np.isfinite(a).sum()),'columns':c})

    family_map={n:family_for_feature(n) for n in e3_names}
    summary=[]; dm=[]; dm_sensitivity=[]; cv_all=[]; conformal=[]
    predictions_all=[]; conformal_predictions_all=[]
    nested_inner_all=[]; nested_outer_all=[]; nested_fold_all=[]; nested_summary_all=[]
    horizon_results={}
    print('[2/9] Building delta-price targets and running nested + final time-series validation...',flush=True)
    for h in [1,5,20]:
        # Convert future WTI levels into a direct h-session change from the origin price.
        X3,target_prices_all,origins,target_dates,origin_idx,names3=supervised_for_horizon(
            dates,y,features,e3_names,h
        )
        origin_prices_all=np.asarray(features['wti_lag_0'][origin_idx],dtype=float)
        y_delta_all=np.asarray(target_prices_all-origin_prices_all,dtype=float)
        target_pos=origin_idx+h
        cutoff=int(math.floor(0.8*len(dates)))
        trmask=target_pos<cutoff
        # Strict rolling-origin holdout: every forecast must be issued at or
        # after the first date outside the development period. For h>1, a
        # target-date-only split would otherwise include initial test origins
        # that predate the final training labels (look-ahead at the boundary).
        temask=origin_idx>=cutoff
        if not np.any(trmask) or not np.any(temask):
            raise ValueError(f'Empty development/holdout split for horizon={h}.')
        last_train_target=int(np.max(target_pos[trmask]))
        first_test_origin=int(np.min(origin_idx[temask]))
        if last_train_target>=first_test_origin:
            raise AssertionError(
                f'Holdout boundary is not strictly chronological for h={h}: '
                f'last train target index={last_train_target}, '
                f'first test origin index={first_test_origin}'
            )
        X3dev,X3test=X3[trmask],X3[temask]
        ydev_delta,ytest_delta=y_delta_all[trmask],y_delta_all[temask]
        target_prices_dev,target_prices_test=target_prices_all[trmask],target_prices_all[temask]
        origin_prices_dev,origin_prices_test=origin_prices_all[trmask],origin_prices_all[temask]
        origins_dev,origins_test=origins[trmask],origins[temask]
        dates_test=target_dates[temask]
        target_dates_dev=target_dates[trmask]
        cal_start=int(math.floor(0.85*len(ydev_delta)))
        X3core,X3cal=X3dev[:cal_start],X3dev[cal_start:]
        ycore_delta,ycal_delta=ydev_delta[:cal_start],ydev_delta[cal_start:]
        core_origins=origins_dev[:cal_start]
        core_target_dates=target_dates_dev[:cal_start]
        core_origin_prices=origin_prices_dev[:cal_start]
        core_target_prices=target_prices_dev[:cal_start]
        e2_idx=[names3.index(n) for n in e2_names]
        X2=X3[:,e2_idx]
        X2dev,X2test=X2[trmask],X2[temask]
        X2core=X2dev[:cal_start]
        print(f'      h={h}: n={len(y_delta_all)}, development={len(ydev_delta)}, core={len(ycore_delta)}, calibration={len(ycal_delta)}, holdout={len(ytest_delta)}',flush=True)

        ni,no,nf,ns=nested_time_series_validation(
            {'E2_XGB_lags_only':X2core,'E3_XGB_all_features':X3core},
            ycore_delta,core_origin_prices,core_target_prices,core_origins,
            core_target_dates,h,candidates,
            outer_splits=outer_splits,inner_splits=inner_splits
        )
        nested_inner_all += ni
        nested_outer_all += no
        nested_fold_all += nf
        nested_summary_all += ns

        # Ten expanding folds and the same parameter grid select final holdout models.
        params2,rows2,bestcv2,cvmean2=tune_xgb(
            X2core,ycore_delta,h,'E2_XGB_lags_only',out,candidates=candidates,
            origins=core_origins,target_dates=core_target_dates,n_splits=final_cv_folds
        )
        params3,rows3,bestcv3,cvmean3=tune_xgb(
            X3core,ycore_delta,h,'E3_XGB_all_features',out,candidates=candidates,
            origins=core_origins,target_dates=core_target_dates,n_splits=final_cv_folds
        )
        cv_all += rows2+rows3
        for r in bestcv2:
            row=dict(r); row.update({'candidate':'selected','params_json':json.dumps(params2,sort_keys=True)})
            cv_all.append(row)
        for r in bestcv3:
            row=dict(r); row.update({'candidate':'selected','params_json':json.dumps(params3,sort_keys=True)})
            cv_all.append(row)
        # Persistence is also evaluated on each same final tuning fold (zero predicted change).
        fold_list=make_expanding_folds(len(ycore_delta),final_cv_folds,gap=h,initial_fraction=0.5)
        for fi,(itr,iva) in enumerate(fold_list,1):
            err=ycore_delta[iva]
            cv_all.append({
                'horizon':h,'experiment':'E1_Persistence_CV','candidate':'baseline','fold':fi,
                'n_train':len(itr),'n_validation':len(iva),
                'RMSE':float(np.sqrt(np.mean(err**2))),'MAE':float(np.mean(np.abs(err))),
                'train_end_target_date':core_target_dates[itr[-1]],
                'validation_start_target_date':core_target_dates[iva[0]],
                'validation_end_target_date':core_target_dates[iva[-1]],'params_json':'{}'
            })

        # Final holdout models predict delta; add the origin price to reconstruct WTI levels.
        mdl2=new_model(params2); mdl3=new_model(params3)
        mdl2.fit(X2dev,ydev_delta,verbose=False)
        mdl3.fit(X3dev,ydev_delta,verbose=False)
        d2=mdl2.predict(X2test)
        d3=mdl3.predict(X3test)
        p1=origin_prices_test.copy()
        p2=origin_prices_test+d2
        p3=origin_prices_test+d3
        preds={
            'target_date':dates_test,'origin_date':origins_test,
            'actual':target_prices_test,'persistence':p1,'xgb_lag':p2,'xgb_full':p3
        }
        train_series=y[:cutoff]
        for label,pred in [('E1_Persistence',p1),('E2_XGB_lags_only',p2),('E3_XGB_all_features',p3)]:
            mm=metrics(target_prices_test,pred,origin_prices_test,train_series)
            summary.append({
                'horizon':h,'experiment':label,
                'target_space':'price_level_reconstructed_from_delta',
                **mm,'n_test':len(target_prices_test),
                'best_params':json.dumps(params2 if label=='E2_XGB_lags_only' else params3 if label=='E3_XGB_all_features' else {},sort_keys=True)
            })
        for j in range(len(target_prices_test)):
            predictions_all.append({
                'horizon':h,'origin_date':origins_test[j],'target_date':dates_test[j],
                'origin_price':float(origin_prices_test[j]),
                'actual_price':float(target_prices_test[j]),'actual_delta':float(ytest_delta[j]),
                'persistence_price':float(p1[j]),
                'xgb_lag_predicted_delta':float(d2[j]),'xgb_lag_forecast_price':float(p2[j]),
                'xgb_full_predicted_delta':float(d3[j]),'xgb_full_forecast_price':float(p3[j])
            })

        model_preds={'E1_Persistence':p1,'E2_XGB_lags_only':p2,'E3_XGB_all_features':p3}
        pairs=[('E1_Persistence','E2_XGB_lags_only'),
               ('E1_Persistence','E3_XGB_all_features'),
               ('E2_XGB_lags_only','E3_XGB_all_features')]
        pending=[]
        for loss in ['MAE','MSE']:
            for a,b in pairs:
                res=dm_hac(target_prices_test,model_preds[a],model_preds[b],h,loss,
                           hac_lag=max(5,h-1))
                pending.append({'horizon':h,'model_A':a,'model_B':b,**res})
                for lag in sorted(set([max(0,h-1),5,10])):
                    sens=dm_hac(target_prices_test,model_preds[a],model_preds[b],h,loss,hac_lag=lag)
                    dm_sensitivity.append({
                        'horizon':h,'model_A':a,'model_B':b,
                        'requested_hac_lag':lag,**sens
                    })
        for r in pending:
            r['p_holm_within_group']=None
            dm.append(r)

        # Calibrate absolute residuals in delta space and translate intervals to WTI level.
        conf_model=new_model(params3)
        conf_model.fit(X3core,ycore_delta,verbose=False)
        cal_delta_pred=conf_model.predict(X3cal)
        cal_abs_resid=np.abs(ycal_delta-cal_delta_pred)
        q=conformal_quantile(cal_abs_resid,ALPHA)
        test_delta_pred=conf_model.predict(X3test)
        test_conf_price=origin_prices_test+test_delta_pred
        split_low=test_conf_price-q
        split_high=test_conf_price+q
        split_coverage=float(np.mean((target_prices_test>=split_low)&(target_prices_test<=split_high))*100)
        split_width=float(np.mean(split_high-split_low))
        adapt_low_delta,adapt_high_delta,adapt_q=adaptive_time_series_conformal(
            cal_abs_resid,ytest_delta,test_delta_pred,h,ALPHA,max_window=500
        )
        adapt_low=origin_prices_test+adapt_low_delta
        adapt_high=origin_prices_test+adapt_high_delta
        adapt_coverage=float(np.mean((target_prices_test>=adapt_low)&(target_prices_test<=adapt_high))*100)
        adapt_width=float(np.mean(adapt_high-adapt_low))
        conformal.append({
            'horizon':h,'nominal_coverage_pct':90.0,
            'target':'WTI_price_level_from_delta_model',
            'n_calibration':len(ycal_delta),'initial_q_90_USD_bbl':q,
            'n_test':len(target_prices_test),
            'split_coverage_pct':split_coverage,'split_mean_width_USD_bbl':split_width,
            'adaptive_coverage_pct':adapt_coverage,'adaptive_mean_width_USD_bbl':adapt_width,
            'adaptive_q_mean_USD_bbl':float(np.mean(adapt_q)),
            'adaptive_q_min_USD_bbl':float(np.min(adapt_q)),
            'adaptive_q_max_USD_bbl':float(np.max(adapt_q)),
            'params_json':json.dumps(params3,sort_keys=True)
        })
        for j in range(len(target_prices_test)):
            conformal_predictions_all.append({
                'horizon':h,'origin_date':origins_test[j],'target_date':dates_test[j],
                'origin_price':float(origin_prices_test[j]),'actual_price':float(target_prices_test[j]),
                'actual_delta':float(ytest_delta[j]),'predicted_delta':float(test_delta_pred[j]),
                'point_prediction_price':float(test_conf_price[j]),
                'split_lower':float(split_low[j]),'split_upper':float(split_high[j]),
                'adaptive_lower':float(adapt_low[j]),'adaptive_upper':float(adapt_high[j]),
                'adaptive_q':float(adapt_q[j])
            })
        horizon_results[h]={
            'predictions':preds,'model_lag':mdl2,'model_full':mdl3,
            'Xtest_full':X3test,'Xtest_names':names3,'ytest_delta':ytest_delta,
            'params_lag':params2,'params_full':params3,
            'cv_mean_lag':cvmean2,'cv_mean_full':cvmean3
        }
        print(
            f"      h={h}: holdout RMSE P={summary[-3]['RMSE']:.4f}, "
            f"XGB-WTI={summary[-2]['RMSE']:.4f}, XGB-all={summary[-1]['RMSE']:.4f}; "
            f"adaptive coverage={adapt_coverage:.1f}%",flush=True
        )

    # Holm adjustments for the primary DM family and the sensitivity family.
    for h in [1,5,20]:
        for loss in ['MAE','MSE']:
            ix=[i for i,r in enumerate(dm) if r['horizon']==h and r['loss']==loss]
            if ix:
                adj=holm_adjust([dm[i]['p_value'] for i in ix])
                for i,a in zip(ix,adj): dm[i]['p_holm_within_group']=float(a)
    global_adj=holm_adjust([r['p_value'] for r in dm])
    for r,a in zip(dm,global_adj): r['p_holm_global']=float(a)
    for h in [1,5,20]:
        for loss in ['MAE','MSE']:
            for lag in sorted(set([max(0,h-1),5,10])):
                ix=[i for i,r in enumerate(dm_sensitivity)
                    if r['horizon']==h and r['loss']==loss and r['hac_lag']==lag]
                if ix:
                    adj=holm_adjust([dm_sensitivity[i]['p_value'] for i in ix])
                    for i,a in zip(ix,adj): dm_sensitivity[i]['p_holm_within_group']=float(a)
    sens_global=holm_adjust([r['p_value'] for r in dm_sensitivity]) if dm_sensitivity else []
    for r,a in zip(dm_sensitivity,sens_global): r['p_holm_global']=float(a)

    perm_features=[]; perm_groups=[]
    if run_perm:
        reps=min(perm_repeats,10) if quick_test else perm_repeats
        print(f'[3a/9] Permutation feature importance for the E3 XGBoost models ({reps} shuffles per feature/family; paper eq. 22-23)...',flush=True)
        for h in [1,5,20]:
            hr=horizon_results[h]
            pi=permutation_importance_xgb(hr['model_full'],hr['Xtest_full'],hr['ytest_delta'],hr['Xtest_names'],family_map,h,reps,SEED,out)
            perm_features+=pi['features']; perm_groups+=pi['groups']
        _pc=['horizon','model','n_repeats','mae_orig_delta_USD_bbl','fi_median','fi_mean','fi_q05','fi_q95','fi_std','rank_median']
        save_csv(out/'permutation_importance_features.csv',['horizon','model','feature','family']+_pc[2:],perm_features)
        save_csv(out/'permutation_importance_groups.csv',['horizon','model','family','n_features']+_pc[2:],perm_groups)
    else:
        print('[3a/9] Permutation importance skipped by user option.',flush=True)

    shap_rows=[]; shap_grouped=[]; shap_interactions=[]
    if run_shap:
        print('[3b/9] Generating SHAP explanations for the h=1 delta-price model...',flush=True)
        h1=horizon_results[1]
        shap_info=explain_xgb(h1['model_full'],h1['Xtest_full'],h1['Xtest_names'],family_map,out)
        shap_rows=shap_info['global']; shap_grouped=shap_info['grouped']
        shap_interactions=shap_info['interactions']
        try:
            import shap
            expl=shap.TreeExplainer(h1['model_full'])
            pp=h1['predictions']
            err=np.abs(pp['actual']-pp['xgb_full'])
            ids=np.argsort(err)[-5:][::-1]
            localX=h1['Xtest_full'][ids]
            localvals=np.asarray(expl.shap_values(localX,check_additivity=False))
            local_delta=h1['model_full'].predict(localX)
            local_rows=[]
            for kk,idx in enumerate(ids):
                contributions=localvals[kk]
                order=np.argsort(np.abs(contributions))[::-1][:15]
                for fi in order:
                    local_rows.append({
                        'case_rank':kk+1,'origin_date':pp['origin_date'][idx],
                        'target_date':pp['target_date'][idx],
                        'origin_price':float(pp['persistence'][idx]),
                        'actual_price':float(pp['actual'][idx]),
                        'forecast_price':float(pp['xgb_full'][idx]),
                        'predicted_delta':float(local_delta[kk]),
                        'feature':h1['Xtest_names'][fi],
                        'shap_value_delta_USD_bbl':float(contributions[fi])
                    })
            save_csv(out/'shap_local_top_errors.csv',
                     ['case_rank','origin_date','target_date','origin_price','actual_price',
                      'forecast_price','predicted_delta','feature','shap_value_delta_USD_bbl'],local_rows)
        except Exception as e:
            warnings.warn(f'Local SHAP failed: {e}')
    else:
        print('[3b/9] SHAP skipped by user option.',flush=True)

    print('[4/9] Finalizing DM and Holm-adjusted p-values...')
    print('[5/9] Saving plots, tables, audit and nested-CV outputs...')
    create_figures(out,horizon_results)
    save_csv(out/'metrics_all_experiments.csv',
             ['horizon','experiment','target_space','MAE','RMSE','R2','MAPE_pct_diagnostic',
              'WAPE_pct','MASE','Directional_Accuracy_3class_pct',
              'Directional_Accuracy_moving_days_pct','n_test','best_params'],summary)
    save_csv(out/'diebold_mariano_tests.csv',
             ['horizon','model_A','model_B','loss','n','mean_loss_diff_A_minus_B','DM_stat',
              'p_value','p_holm_within_group','p_holm_global','hac_lag','interpretation'],dm)
    save_csv(out/'dm_hac_sensitivity.csv',
             ['horizon','model_A','model_B','loss','n','requested_hac_lag','hac_lag',
              'mean_loss_diff_A_minus_B','DM_stat','p_value','p_holm_within_group',
              'p_holm_global','interpretation'],dm_sensitivity)
    save_csv(out/'cv_final_tuning_all_candidates.csv',
             ['horizon','experiment','candidate','fold','n_train','n_validation',
              'train_end_target_date','validation_start_target_date','validation_end_target_date',
              'RMSE','MAE','params_json','selected_candidate'],cv_all)
    save_csv(out/'nested_cv_inner_search.csv',
             ['horizon','experiment','outer_fold','candidate','inner_fold','n_train','n_validation',
              'train_end_target_date','validation_start_target_date','validation_end_target_date',
              'RMSE_delta','MAE_delta','params_json'],nested_inner_all)
    save_csv(out/'nested_cv_outer_predictions.csv',
             ['horizon','outer_fold','experiment','origin_date','target_date','origin_price',
              'actual_price','actual_delta','predicted_delta','forecast_price',
              'selected_candidate','selected_params_json'],nested_outer_all)
    save_csv(out/'nested_cv_outer_fold_metrics.csv',
             ['horizon','outer_fold','experiment','n_train','n_validation','train_end_target_date',
              'validation_start_target_date','validation_end_target_date','MAE','RMSE',
              'selected_candidate','inner_mean_RMSE_delta','inner_mean_MAE_delta',
              'selected_params_json'],nested_fold_all)
    save_csv(out/'nested_cv_summary.csv',
             ['horizon','experiment','outer_folds','n_outer_validation','MAE','RMSE','R2','interpretation'],
             nested_summary_all)
    save_csv(out/'conformal_90_results.csv',
             ['horizon','nominal_coverage_pct','target','n_calibration','initial_q_90_USD_bbl',
              'n_test','split_coverage_pct','split_mean_width_USD_bbl','adaptive_coverage_pct',
              'adaptive_mean_width_USD_bbl','adaptive_q_mean_USD_bbl','adaptive_q_min_USD_bbl',
              'adaptive_q_max_USD_bbl','params_json'],conformal)
    save_csv(out/'conformal_rolling_predictions.csv',
             ['horizon','origin_date','target_date','origin_price','actual_price','actual_delta',
              'predicted_delta','point_prediction_price','split_lower','split_upper',
              'adaptive_lower','adaptive_upper','adaptive_q'],conformal_predictions_all)
    save_csv(out/'data_audit.csv',
             ['sheet','status','raw_rows','variables','observations_in_study_window','columns'],audit)
    save_csv(out/'shap_global.csv',['feature','mean_abs_shap','family'],shap_rows)
    save_csv(out/'shap_grouped.csv',['family','sum_mean_abs_shap','share_pct'],shap_grouped)
    save_csv(out/'shap_interactions_top.csv',
             ['feature_1','feature_2','mean_abs_interaction','family_1','family_2'],shap_interactions[:100])
    save_csv(out/'test_predictions_all_horizons.csv',
             ['horizon','origin_date','target_date','origin_price','actual_price','actual_delta',
              'persistence_price','xgb_lag_predicted_delta','xgb_lag_forecast_price',
              'xgb_full_predicted_delta','xgb_full_forecast_price'],predictions_all)

    cv_summary=[]
    for h in [1,5,20]:
        for experiment in ['E1_Persistence_CV','E2_XGB_lags_only_selected','E3_XGB_all_features_selected']:
            rr=[r for r in cv_all if r.get('horizon')==h and r.get('experiment')==experiment]
            vals=np.array([float(r['RMSE']) for r in rr],dtype=float)
            cv_summary.append({
                'horizon':h,'experiment':experiment,'n_folds':len(vals),
                'mean_fold_RMSE_delta':float(vals.mean()) if len(vals) else np.nan,
                'sd_fold_RMSE_delta':float(vals.std(ddof=1)) if len(vals)>1 else np.nan,
                'min_fold_RMSE_delta':float(vals.min()) if len(vals) else np.nan,
                'max_fold_RMSE_delta':float(vals.max()) if len(vals) else np.nan
            })
    save_csv(out/'cv_final_tuning_stability_summary.csv',
             ['horizon','experiment','n_folds','mean_fold_RMSE_delta',
              'sd_fold_RMSE_delta','min_fold_RMSE_delta','max_fold_RMSE_delta'],cv_summary)

    notes=f'''# WTI V3.1: direct price-change forecasting with strict rolling-origin holdout

## Data
- Source: original workbook `dataset(1).xlsx`; the normalized `dataused.xlsx` is not used.
- Target source: daily WTI from sheet `crude oil`, {len(y)} observations, {dates[0]} to {dates[-1]}.
- Exogenous columns aligned: {len(raw)}. Values are the last recorded observation on or before the previous WTI session. No backward fill is used.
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
- Nested validation uses {outer_splits} outer expanding-window folds and {inner_splits} inner expanding-window folds. Inner folds select hyperparameters; each outer validation block assesses the selection procedure and is not used to tune its own model.
- For the final holdout models, the prespecified grid has {len(candidates)} candidates and {final_cv_folds} expanding-window folds. The selected configuration is refit on the full development period, whose latest target is before the first holdout forecast origin.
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
'''
    (out/'methods_and_results_vi.md').write_text(notes,encoding='utf-8')
    print('[6/9] Writing methodology and interpretation notes...')
    print('[7/9] All tables and figures have been saved.')
    print('[8/9] Nested validation and final holdout evaluation completed.')
    print('[9/9] Done.')
    print('\nHOLDOUT SUMMARY (price-level forecasts reconstructed from predicted deltas)')
    for r in summary:
        print(r['horizon'],r['experiment'],f"MAE={r['MAE']:.4f}",f"RMSE={r['RMSE']:.4f}",f"R2={r['R2']:.4f}")
    print('\nNESTED CV SUMMARY (pooled outer validation blocks)')
    for r in nested_summary_all:
        print(r['horizon'],r['experiment'],f"MAE={r['MAE']:.4f}",f"RMSE={r['RMSE']:.4f}")
    print('\nDM significant after global Holm < .05:')
    for r in dm:
        if r['p_holm_global']<.05:
            print(r['horizon'],r['model_A'],'vs',r['model_B'],r['loss'],
                  f"p={r['p_value']:.4g}",f"Holm={r['p_holm_global']:.4g}",r['interpretation'])
    print('\nOutputs:',out)


if __name__=='__main__':
    import argparse
    PROJECT_ROOT=Path(__file__).resolve().parents[2]  # [merge] src/core/ -> gốc dự án
    ap=argparse.ArgumentParser(description='WTI V3.1: XGBoost delta-price forecasting with strict rolling-origin holdout')
    ap.add_argument('--input',default=str(PROJECT_ROOT / 'data' / 'raw' / 'dataset.xlsx'),help='Path to original multi-sheet workbook')
    ap.add_argument('--output',default=str(PROJECT_ROOT / 'experiments' / '01_point_forecast_v31' / 'results_new_run'),help='Output directory')
    ap.add_argument('--skip-shap',action='store_true',help='Skip SHAP for a quicker run')
    ap.add_argument('--skip-perm',action='store_true',help='Skip permutation feature importance (paper Sec. IV.C)')
    ap.add_argument('--perm-repeats',type=int,default=100,help='Shuffles per feature/family for permutation importance (capped at 10 with --quick-test)')
    ap.add_argument('--check-only',action='store_true',help='Read and audit source workbook without model fitting')
    ap.add_argument('--quick-test',action='store_true',help='Small smoke test only; not final research results')
    args=ap.parse_args()
    main(args.input,args.output,run_shap=not args.skip_shap,
         check_only=args.check_only,quick_test=args.quick_test,
         run_perm=not args.skip_perm,perm_repeats=args.perm_repeats)
