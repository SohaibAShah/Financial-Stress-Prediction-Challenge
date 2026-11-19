import time
import pandas as pd
import numpy as np
from catboost import CatBoostClassifier
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from src.features_v5 import create_features_v5
from src.utils import evaluate_metrics

print("Loading data...", flush=True)
train = pd.read_csv("data/raw/Train.csv")
y = train["liquidity_stress_next_30d"].values

print("Creating v5 features...", flush=True)
t0 = time.time()
tr_feat = create_features_v5(train)
print(f"Features v5 shape: {tr_feat.shape} in {time.time()-t0:.1f}s", flush=True)

cats = ["gender", "region", "smartphone", "segment", "earning_pattern"]
cols = [c for c in tr_feat.columns if c not in ("ID", "liquidity_stress_next_30d")]

X_cb = tr_feat[cols].copy()
for c in cats:
    X_cb[c] = X_cb[c].astype(str).fillna("missing")

X_lgb = tr_feat[cols].copy()
for c in cats:
    cat_dtype = pd.Categorical(train[c]).categories
    X_lgb[c] = pd.Categorical(X_lgb[c], categories=cat_dtype)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for tr_i, va_i in skf.split(X_cb, y):
    y_tr, y_va = y[tr_i], y[va_i]
    
    # 1. CatBoost Fold 1
    t0 = time.time()
    cb = CatBoostClassifier(
        iterations=1600,
        learning_rate=0.04,
        depth=6,
        l2_leaf_reg=3.0,
        loss_function='Logloss',
        eval_metric='Logloss',
        early_stopping_rounds=80,
        random_seed=42,
        thread_count=3,
        verbose=False
    )
    cb.fit(X_cb.iloc[tr_i], y_tr, eval_set=(X_cb.iloc[va_i], y_va), cat_features=cats, use_best_model=True)
    p_cb = cb.predict_proba(X_cb.iloc[va_i])[:, 1]
    ll_cb, auc_cb = evaluate_metrics(y_va, p_cb)
    proxy_cb = 0.6 * (1 - ll_cb / 0.595) + 0.4 * auc_cb
    print(f"CatBoost v5 Fold 1: LogLoss {ll_cb:.5f} | ROC-AUC {auc_cb:.5f} | Proxy {proxy_cb:.5f} | Iter {cb.get_best_iteration()} ({time.time()-t0:.1f}s)", flush=True)
    
    # 2. LightGBM Fold 1
    t0 = time.time()
    lgbm = lgb.LGBMClassifier(
        n_estimators=1600,
        learning_rate=0.03,
        num_leaves=24,
        min_child_samples=50,
        subsample=0.8,
        colsample_bytree=0.6,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=3,
        verbose=-1
    )
    lgbm.fit(X_lgb.iloc[tr_i], y_tr, eval_set=[(X_lgb.iloc[va_i], y_va)], callbacks=[lgb.early_stopping(80, verbose=False)])
    p_lgb = lgbm.predict_proba(X_lgb.iloc[va_i])[:, 1]
    ll_lgb, auc_lgb = evaluate_metrics(y_va, p_lgb)
    proxy_lgb = 0.6 * (1 - ll_lgb / 0.595) + 0.4 * auc_lgb
    print(f"LightGBM v5 Fold 1: LogLoss {ll_lgb:.5f} | ROC-AUC {auc_lgb:.5f} | Proxy {proxy_lgb:.5f} | Iter {lgbm.best_iteration_} ({time.time()-t0:.1f}s)", flush=True)
    
    # Blend Fold 1
    p_blend = 0.60 * p_cb + 0.40 * p_lgb
    ll_bl, auc_bl = evaluate_metrics(y_va, p_blend)
    proxy_bl = 0.6 * (1 - ll_bl / 0.595) + 0.4 * auc_bl
    print(f"Blend v5 Fold 1   : LogLoss {ll_bl:.5f} | ROC-AUC {auc_bl:.5f} | Proxy {proxy_bl:.5f}", flush=True)
    break
