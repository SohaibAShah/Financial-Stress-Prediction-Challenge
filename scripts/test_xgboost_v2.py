import time
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold
from src.features_v2 import create_features_v2
from src.utils import evaluate_metrics

print("Loading data...", flush=True)
train = pd.read_csv("data/raw/Train.csv")
y = train["liquidity_stress_next_30d"].values

print("Creating v2 features...", flush=True)
tr_feat = create_features_v2(train)
cats = ["gender", "region", "smartphone", "segment", "earning_pattern"]
cols = [c for c in tr_feat.columns if c not in ("ID", "liquidity_stress_next_30d")]

X = tr_feat[cols].copy()
for c in cats:
    X[c] = X[c].astype("category")

print(f"X shape: {X.shape}. Running 1 fold of XGBoost...", flush=True)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for tr_i, va_i in skf.split(X, y):
    X_tr, y_tr = X.iloc[tr_i], y[tr_i]
    X_va, y_va = X.iloc[va_i], y[va_i]
    
    t0 = time.time()
    model = xgb.XGBClassifier(
        n_estimators=1500,
        learning_rate=0.04,
        max_depth=5,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.6,
        tree_method="hist",
        device="cpu",
        enable_categorical=True,
        early_stopping_rounds=80,
        eval_metric="logloss",
        n_jobs=3,
        random_state=42
    )
    model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    val_preds = model.predict_proba(X_va)[:, 1]
    loss, auc = evaluate_metrics(y_va, val_preds)
    proxy = 0.6 * (1 - loss / 0.595) + 0.4 * auc
    print(f"XGBoost Fold 1 done in {time.time()-t0:.1f}s! LogLoss: {loss:.5f}, ROC-AUC: {auc:.5f}, Proxy: {proxy:.5f}, Best iter: {model.best_iteration}", flush=True)
    break
