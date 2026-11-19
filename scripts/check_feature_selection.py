import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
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
for c in cats:
    X[c] = X[c].astype(str).fillna("missing")
y = train["liquidity_stress_next_30d"].values

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
trn_idx, val_idx = next(skf.split(X, y))

cb = CatBoostClassifier(iterations=600, depth=6, l2_leaf_reg=4.0, learning_rate=0.04, random_seed=42, verbose=False)
cb.fit(X.iloc[trn_idx], y[trn_idx], eval_set=(X.iloc[val_idx], y[val_idx]), cat_features=cats, early_stopping_rounds=50)

imp = cb.get_feature_importance()
imp_df = pd.DataFrame({"feature": feature_cols, "importance": imp}).sort_values("importance", ascending=False)

zero_imp = (imp_df["importance"] == 0).sum()
low_imp = (imp_df["importance"] < 0.05).sum()
print(f"Total features: {len(feature_cols)}")
print(f"Features with 0 importance: {zero_imp}")
print(f"Features with < 0.05 importance: {low_imp}")

print("\nTop 20 Features:")
print(imp_df.head(20).to_string(index=False))

# What happens if we train on ONLY the top N features? (e.g. top 150, 250, 350)
for top_n in [100, 180, 250, 350, len(feature_cols)]:
    sel_cols = imp_df.head(top_n)["feature"].tolist()
    sel_cats = [c for c in cats if c in sel_cols]
    cb_sel = CatBoostClassifier(iterations=600, depth=6, l2_leaf_reg=4.0, learning_rate=0.04, random_seed=42, verbose=False)
    cb_sel.fit(X.iloc[trn_idx][sel_cols], y[trn_idx], eval_set=(X.iloc[val_idx][sel_cols], y[val_idx]), cat_features=sel_cats, early_stopping_rounds=50)
    pred = cb_sel.predict_proba(X.iloc[val_idx][sel_cols])[:, 1]
    ll = log_loss(y[val_idx], pred)
    auc = roc_auc_score(y[val_idx], pred)
    score = 0.6 * (1.0 - ll / 0.595) + 0.4 * auc
    print(f"Top {top_n:3d} Features -> LogLoss: {ll:.5f} | AUC: {auc:.5f} | Proxy Score: {score:.5f}")
