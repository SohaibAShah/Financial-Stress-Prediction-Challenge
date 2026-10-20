import time
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold
from src.features import prepare_datasets
from src.utils import evaluate_metrics

print("Loading full datasets...", flush=True)
train = pd.read_csv("data/raw/Train.csv")
test = pd.read_csv("data/raw/Test.csv")

y = train["liquidity_stress_next_30d"].copy()
train_feat, test_feat, cat_cols = prepare_datasets(train, test)

feature_cols = [c for c in train_feat.columns if c not in ["ID", "liquidity_stress_next_30d"]]
X = train_feat[feature_cols].copy()
X_test = test_feat[feature_cols].copy()

# Convert categorical columns to category dtypes for XGBoost
for col in cat_cols:
    X[col] = X[col].astype("category")
    X_test[col] = X_test[col].astype("category")

print(f"X shape: {X.shape}, starting 1-fold XGBoost GPU test...", flush=True)
t0 = time.time()

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for fold, (trn_idx, val_idx) in enumerate(skf.split(X, y)):
    X_tr, y_tr = X.iloc[trn_idx], y.iloc[trn_idx]
    X_va, y_va = X.iloc[val_idx], y.iloc[val_idx]
    
    xgb_model = xgb.XGBClassifier(
        tree_method="hist",
        device="cuda",
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.7,
        enable_categorical=True,
        early_stopping_rounds=60,
        eval_metric="logloss"
    )
    xgb_model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    preds = xgb_model.predict_proba(X_va)[:, 1]
    loss, auc = evaluate_metrics(y_va, preds)
    print(f"Fold 1 finished in {time.time()-t0:.2f}s! LogLoss: {loss:.5f}, ROC-AUC: {auc:.5f}, Best iter: {xgb_model.best_iteration}", flush=True)
    break
