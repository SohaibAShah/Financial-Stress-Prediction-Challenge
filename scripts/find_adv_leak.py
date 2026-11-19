import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from pathlib import Path
import sys

ROOT = Path("/home/syed/PhD/Zindigi_Financial_Stress")
sys.path.insert(0, str(ROOT))
train = pd.read_csv(ROOT / "data/raw/Train.csv")
test = pd.read_csv(ROOT / "data/raw/Test.csv")
from src.features_v11 import create_features_v11

full_train = create_features_v11(train.iloc[:5000])
full_test = create_features_v11(test.iloc[:5000])

drop_cols = ["ID", "liquidity_stress_next_30d"]
feature_cols = [c for c in full_train.columns if c not in drop_cols]
cats = ["gender", "region", "smartphone", "segment", "earning_pattern", "seg_x_earn", "reg_x_seg"]

X_tr = full_train[feature_cols].copy()
X_te = full_test[feature_cols].copy()

for c in cats:
    X_tr[c] = pd.Categorical(X_tr[c]).codes
    X_te[c] = pd.Categorical(X_te[c]).codes

X = pd.concat([X_tr, X_te], ignore_index=True)
y_adv = np.array([0] * len(X_tr) + [1] * len(X_te))

lgb = LGBMClassifier(n_estimators=100, learning_rate=0.05, num_leaves=31, verbose=-1, random_state=42)
lgb.fit(X, y_adv)

imp = pd.DataFrame({"feature": feature_cols, "importance": lgb.feature_importances_}).sort_values("importance", ascending=False)
print("Top 20 Features Causing Adversarial Shift:")
print(imp.head(20).to_string(index=False))
