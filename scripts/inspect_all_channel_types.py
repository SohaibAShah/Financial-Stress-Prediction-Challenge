import sys
sys.path.insert(0, ".")
import pandas as pd

train = pd.read_csv("data/raw/Train.csv")
target = "liquidity_stress_next_30d"

# Extract all distinct transaction prefixes from m1 columns
m1_cols = [c for c in train.columns if c.startswith("m1_")]
prefixes = set(["_".join(c.replace("m1_", "").split("_")[:-1]) for c in m1_cols if "_" in c.replace("m1_", "")])
print("All channel actions in m1:", sorted(prefixes))

# Find the highest feature importances from our best CatBoost model
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold
import numpy as np

# Load Feature Set v7
from src.features_v7 import create_features_v7
test_df = pd.read_csv("data/raw/Test.csv")
full_df = pd.concat([train, test_df], axis=0, ignore_index=True)
v7 = create_features_v7(train, ref_df=full_df)

cats = ["gender", "region", "smartphone", "segment", "earning_pattern", "seg_x_earn", "reg_x_seg"]
feature_cols = [c for c in v7.columns if c not in ("ID", target)]
for c in cats:
    v7[c] = v7[c].astype(str).fillna("missing")

cb = CatBoostClassifier(iterations=600, learning_rate=0.04, depth=5, l2_leaf_reg=8.0, verbose=False, random_seed=42)
cb.fit(v7[feature_cols], train[target], cat_features=cats)
imp = pd.Series(cb.get_feature_importance(), index=feature_cols).sort_values(ascending=False)

print("\n--- TOP 30 MOST IMPORTANT FEATURES IN OPTIMAL REGULARIZED CATBOOST ---")
print(imp.head(30))
