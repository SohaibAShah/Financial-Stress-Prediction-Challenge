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

# Sample randomly
tr_s = train.sample(5000, random_state=42)
te_s = test.sample(5000, random_state=42)
full_df = pd.concat([train.drop(columns=["liquidity_stress_next_30d"]), test], ignore_index=True)

ftr = create_features_v11(tr_s, ref_df=full_df)
fte = create_features_v11(te_s, ref_df=full_df)

drop_cols = ["ID", "liquidity_stress_next_30d"]
feature_cols = [c for c in ftr.columns if c not in drop_cols]
cats = ["gender", "region", "smartphone", "segment", "earning_pattern", "seg_x_earn", "reg_x_seg"]

X_tr = ftr[feature_cols].copy()
X_te = fte[feature_cols].copy()

for c in cats:
    X_tr[c] = pd.Categorical(X_tr[c]).codes
    X_te[c] = pd.Categorical(X_te[c]).codes

X = pd.concat([X_tr, X_te], ignore_index=True)
y_adv = np.array([0] * len(X_tr) + [1] * len(X_te))

lgb = LGBMClassifier(n_estimators=100, learning_rate=0.05, num_leaves=31, verbose=-1, random_state=42)
skf = StratifiedKFold(3, shuffle=True, random_state=42)
aucs = []
for tr, va in skf.split(X, y_adv):
    lgb.fit(X.iloc[tr], y_adv[tr])
    aucs.append(roc_auc_score(y_adv[va], lgb.predict_proba(X.iloc[va])[:, 1]))
print(f"Correct Adversarial AUC on Feature Set v11: {np.mean(aucs):.4f} (Ideal: 0.5000)")
