import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pandas as pd
import numpy as np
from src.features import prepare_datasets
from src.models import train_lgb_cv, train_catboost_cv, train_xgb_cv

train = pd.read_csv("data/raw/Train.csv", nrows=1000)
test = pd.read_csv("data/raw/Test.csv", nrows=300)

target_col = "liquidity_stress_next_30d"
id_col = "ID"

y = train[target_col].copy()
test_ids = test[id_col].copy()

train_feat, test_feat, cat_cols = prepare_datasets(train, test)

drop_cols = [id_col, target_col]
feature_cols = [c for c in train_feat.columns if c not in drop_cols]

X = train_feat[feature_cols].copy()
X_test = test_feat[feature_cols].copy()

print(f"X shape: {X.shape}, X_test shape: {X_test.shape}")
print(f"Cat cols: {cat_cols}")

print("Testing LightGBM...")
lgb_oof, lgb_test, lgb_auc, _ = train_lgb_cv(X, y, X_test, cat_cols, n_splits=2)
print("LightGBM test OK!")

print("Testing CatBoost...")
cb_oof, cb_test, cb_auc = train_catboost_cv(X, y, X_test, cat_cols, n_splits=2)
print("CatBoost test OK!")

print("Testing XGBoost...")
xgb_oof, xgb_test, xgb_auc = train_xgb_cv(X, y, X_test, cat_cols, n_splits=2)
print("XGBoost test OK!")

print("ALL QUICK TESTS PASSED!")
