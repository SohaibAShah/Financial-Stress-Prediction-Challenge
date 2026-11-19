import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import log_loss, roc_auc_score
from pathlib import Path
import sys

ROOT = Path("/home/syed/PhD/Zindigi_Financial_Stress")
sys.path.insert(0, str(ROOT))
train = pd.read_csv(ROOT / "data/raw/Train.csv")
from src.features_v11 import create_features_v11

df_feats = create_features_v11(train)
drop_cols = ["ID", "liquidity_stress_next_30d"]
feature_cols = [c for c in df_feats.columns if c not in drop_cols]
cats = ["gender", "region", "smartphone", "segment", "earning_pattern", "seg_x_earn", "reg_x_seg"]

X = df_feats[feature_cols].copy()
y = train["liquidity_stress_next_30d"].values

# Quick baseline CB to get top 250 features
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
trn_idx, val_idx = next(skf.split(X, y))

for c in cats:
    X[c] = X[c].astype(str).fillna("missing")

cb_pilot = CatBoostClassifier(iterations=400, depth=6, l2_leaf_reg=4.0, learning_rate=0.05, random_seed=42, verbose=False)
cb_pilot.fit(X.iloc[trn_idx], y[trn_idx], eval_set=(X.iloc[val_idx], y[val_idx]), cat_features=cats, early_stopping_rounds=40)
imp = pd.Series(cb_pilot.get_feature_importance(), index=feature_cols).sort_values(ascending=False)
top250_cols = imp.head(250).index.tolist()
top250_cats = [c for c in cats if c in top250_cols]

print(f"Top 250 features selected. Testing on Fold 1...")

# 1. CatBoost Depth 6 on Top 250
cb_d6 = CatBoostClassifier(iterations=1200, depth=6, l2_leaf_reg=4.0, learning_rate=0.035, random_seed=42, verbose=False)
cb_d6.fit(X.iloc[trn_idx][top250_cols], y[trn_idx], eval_set=(X.iloc[val_idx][top250_cols], y[val_idx]), cat_features=top250_cats, early_stopping_rounds=60)
p_cb = cb_d6.predict_proba(X.iloc[val_idx][top250_cols])[:, 1]
ll_cb = log_loss(y[val_idx], p_cb)
auc_cb = roc_auc_score(y[val_idx], p_cb)
print(f"CatBoost D6 Top250 -> LogLoss: {ll_cb:.5f} | AUC: {auc_cb:.5f} | Proxy: {0.6*(1-ll_cb/0.595)+0.4*auc_cb:.5f}")

# 2. LightGBM on Top 250
X_lgb = X[top250_cols].copy()
for c in top250_cats:
    X_lgb[c] = pd.Categorical(X_lgb[c]).codes

lgb = LGBMClassifier(n_estimators=1200, learning_rate=0.035, num_leaves=35, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_alpha=2.0, reg_lambda=8.0, verbose=-1, random_state=42)
lgb.fit(X_lgb.iloc[trn_idx], y[trn_idx], eval_set=[(X_lgb.iloc[val_idx], y[val_idx])], callbacks=[])
p_lgb = lgb.predict_proba(X_lgb.iloc[val_idx])[:, 1]
ll_lgb = log_loss(y[val_idx], p_lgb)
auc_lgb = roc_auc_score(y[val_idx], p_lgb)
print(f"LightGBM    Top250 -> LogLoss: {ll_lgb:.5f} | AUC: {auc_lgb:.5f} | Proxy: {0.6*(1-ll_lgb/0.595)+0.4*auc_lgb:.5f}")

# 3. XGBoost on Top 250
xgb = XGBClassifier(n_estimators=1200, learning_rate=0.035, max_depth=5, subsample=0.8, colsample_bytree=0.8, reg_alpha=2.0, reg_lambda=8.0, tree_method="hist", random_state=42)
xgb.fit(X_lgb.iloc[trn_idx], y[trn_idx], eval_set=[(X_lgb.iloc[val_idx], y[val_idx])], verbose=False)
p_xgb = xgb.predict_proba(X_lgb.iloc[val_idx])[:, 1]
ll_xgb = log_loss(y[val_idx], p_xgb)
auc_xgb = roc_auc_score(y[val_idx], p_xgb)
print(f"XGBoost     Top250 -> LogLoss: {ll_xgb:.5f} | AUC: {auc_xgb:.5f} | Proxy: {0.6*(1-ll_xgb/0.595)+0.4*auc_xgb:.5f}")

# 4. Multi-Model Blend on Fold 1
for w_cb, w_lgb, w_xgb in [(0.6, 0.25, 0.15), (0.5, 0.3, 0.2), (0.7, 0.2, 0.1)]:
    p_blend = w_cb * p_cb + w_lgb * p_lgb + w_xgb * p_xgb
    ll_b = log_loss(y[val_idx], p_blend)
    auc_b = roc_auc_score(y[val_idx], p_blend)
    print(f"Blend ({w_cb:.2f}/{w_lgb:.2f}/{w_xgb:.2f}) -> LogLoss: {ll_b:.5f} | AUC: {auc_b:.5f} | Proxy: {0.6*(1-ll_b/0.595)+0.4*auc_b:.5f}")
