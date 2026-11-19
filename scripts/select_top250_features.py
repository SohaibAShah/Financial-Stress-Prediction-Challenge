import pandas as pd
import numpy as np
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold
from pathlib import Path
import sys

ROOT = Path("/home/syed/PhD/Zindigi_Financial_Stress")
sys.path.insert(0, str(ROOT))
train = pd.read_csv(ROOT / "data/raw/Train.csv")
from src.features_v11 import create_features_v11

print("Computing full Feature Set v11 on Train...")
df_feats = create_features_v11(train)
drop_cols = ["ID", "liquidity_stress_next_30d"]
feature_cols = [c for c in df_feats.columns if c not in drop_cols]
cats = ["gender", "region", "smartphone", "segment", "earning_pattern", "seg_x_earn", "reg_x_seg"]

X = df_feats[feature_cols].copy()
for c in cats:
    X[c] = X[c].astype(str).fillna("missing")
y = train["liquidity_stress_next_30d"].values

# 5-Fold feature importance averaging
print("Averaging feature importance across 5 folds to select Top 250 pristine features...")
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
total_imp = np.zeros(len(feature_cols))

for fold, (trn_idx, val_idx) in enumerate(skf.split(X, y)):
    cb = CatBoostClassifier(iterations=350, depth=6, l2_leaf_reg=4.0, learning_rate=0.06, random_seed=42 + fold, verbose=False)
    cb.fit(X.iloc[trn_idx], y[trn_idx], eval_set=(X.iloc[val_idx], y[val_idx]), cat_features=cats, early_stopping_rounds=40)
    total_imp += cb.get_feature_importance() / 5.0
    print(f"  Fold {fold+1} done.")

imp_df = pd.DataFrame({"feature": feature_cols, "importance": total_imp}).sort_values("importance", ascending=False)
top250 = imp_df.head(250)["feature"].tolist()

out_file = ROOT / "src/top250_features.json"
import json
out_file.write_text(json.dumps(top250, indent=2))
print(f"Saved {len(top250)} features to {out_file}")
print("Top 15 Features:")
for i, f in enumerate(top250[:15], 1):
    print(f"  {i:2d}. {f:40s}: {imp_df.loc[imp_df['feature']==f, 'importance'].values[0]:.4f}")
