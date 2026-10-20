import time
import pandas as pd
import numpy as np
import xgboost as xgb
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import StratifiedKFold
from src.features import prepare_datasets
from src.utils import evaluate_metrics

print("Loading data sample...")
train = pd.read_csv("data/raw/Train.csv", nrows=5000)
test = pd.read_csv("data/raw/Test.csv", nrows=1000)

y = train["liquidity_stress_next_30d"].copy()
train_feat, test_feat, cat_cols = prepare_datasets(train, test)

feature_cols = [c for c in train_feat.columns if c not in ["ID", "liquidity_stress_next_30d"]]
X = train_feat[feature_cols].copy()
X_test = test_feat[feature_cols].copy()

# Test XGBoost GPU
print("\nTesting XGBoost on GPU...")
t0 = time.time()
xgb_model = xgb.XGBClassifier(
    tree_method="hist",
    device="cuda",
    n_estimators=300,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.7,
    enable_categorical=True,
    early_stopping_rounds=50,
    eval_metric="logloss"
)
X_tr, y_tr = X.iloc[:4000], y.iloc[:4000]
X_va, y_va = X.iloc[4000:], y.iloc[4000:]
xgb_model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
preds = xgb_model.predict_proba(X_va)[:, 1]
loss, auc = evaluate_metrics(y_va, preds)
print(f"XGBoost GPU finished in {time.time()-t0:.2f}s! LogLoss: {loss:.5f}, AUC: {auc:.5f}")

# Test CatBoost GPU
print("\nTesting CatBoost on GPU...")
t0 = time.time()
X_cb_tr = X_tr.copy()
X_cb_va = X_va.copy()
for col in cat_cols:
    X_cb_tr[col] = X_cb_tr[col].astype(str)
    X_cb_va[col] = X_cb_va[col].astype(str)

cb_model = CatBoostClassifier(
    iterations=300,
    learning_rate=0.06,
    depth=6,
    task_type="GPU",
    loss_function="Logloss",
    eval_metric="Logloss",
    early_stopping_rounds=50,
    verbose=False
)
cb_model.fit(X_cb_tr, y_tr, eval_set=(X_cb_va, y_va), cat_features=cat_cols)
cb_preds = cb_model.predict_proba(X_cb_va)[:, 1]
loss, auc = evaluate_metrics(y_va, cb_preds)
print(f"CatBoost GPU finished in {time.time()-t0:.2f}s! LogLoss: {loss:.5f}, AUC: {auc:.5f}")

print("\nBOTH GPU MODELS RAN LIGHTNING FAST!")
