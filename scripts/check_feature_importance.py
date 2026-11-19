import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from pathlib import Path

ROOT = Path("/home/syed/PhD/Zindigi_Financial_Stress")
import sys
sys.path.insert(0, str(ROOT))
train = pd.read_csv(ROOT / "data/raw/Train.csv")
from src.features_v10 import create_features_v10

df_feats = create_features_v10(train)
drop_cols = ["ID", "liquidity_stress_next_30d"]
feature_cols = [c for c in df_feats.columns if c not in drop_cols]
X = df_feats[feature_cols].copy()
y = train["liquidity_stress_next_30d"].values

# Quick check on CatBoost feature importance
cats = ["gender", "region", "smartphone", "segment", "earning_pattern", "seg_x_earn", "reg_x_seg"]
for c in cats:
    X[c] = X[c].astype(str).fillna("missing")

cb = CatBoostClassifier(iterations=300, depth=5, learning_rate=0.08, verbose=0, random_seed=42, cat_features=cats)
cb.fit(X.iloc[:32000], y[:32000], eval_set=(X.iloc[32000:], y[32000:]), early_stopping_rounds=30)
importances = cb.get_feature_importance()
top_idx = np.argsort(importances)[::-1][:35]

print("Top 35 Most Important Features in Feature Set v10:")
for rank, idx in enumerate(top_idx, 1):
    print(f"  {rank:2d}. {feature_cols[idx]:40s}: {importances[idx]:.4f}")
