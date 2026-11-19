import time
import pandas as pd
import numpy as np
from catboost import CatBoostClassifier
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
    X[c] = X[c].astype(str).fillna("missing")

print(f"X shape: {X.shape}. Running 1 fold of CatBoost...", flush=True)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for tr_i, va_i in skf.split(X, y):
    X_tr, y_tr = X.iloc[tr_i], y[tr_i]
    X_va, y_va = X.iloc[va_i], y[va_i]
    
    t0 = time.time()
    cb = CatBoostClassifier(
        iterations=1500,
        learning_rate=0.05,
        depth=6,
        l2_leaf_reg=3.0,
        loss_function='Logloss',
        eval_metric='Logloss',
        early_stopping_rounds=80,
        random_seed=42,
        thread_count=3,
        verbose=100
    )
    cb.fit(X_tr, y_tr, eval_set=(X_va, y_va), cat_features=cats, use_best_model=True)
    val_preds = cb.predict_proba(X_va)[:, 1]
    loss, auc = evaluate_metrics(y_va, val_preds)
    proxy = 0.6 * (1 - loss / 0.595) + 0.4 * auc
    print(f"CatBoost Fold 1 done in {time.time()-t0:.1f}s! LogLoss: {loss:.5f}, ROC-AUC: {auc:.5f}, Proxy: {proxy:.5f}, Best iter: {cb.get_best_iteration()}", flush=True)
    break
