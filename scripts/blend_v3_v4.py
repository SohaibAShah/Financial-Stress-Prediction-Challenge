import pandas as pd
import numpy as np
from sklearn.metrics import log_loss, roc_auc_score

# Check test submissions
s3 = pd.read_csv("submissions/sub_ensemble_v3_calibrated.csv")
s4 = pd.read_csv("submissions/sub_ensemble_v4_calibrated.csv")
s2 = pd.read_csv("submissions/sub_ensemble_v2_calibrated.csv")

corr_34 = s3["Target"].corr(s4["Target"])
corr_23 = s2["Target"].corr(s3["Target"])
print(f"Correlation v3 vs v4: {corr_34:.5f}")
print(f"Correlation v2 vs v3: {corr_23:.5f}")

# Check OOF blends
train = pd.read_csv("data/raw/Train.csv")
y = train["liquidity_stress_next_30d"].values

# Load OOFs
oof_cb_v3 = np.load("oof_v3/oof_cb.npy")
oof_lgb_v3 = np.load("oof_v3/oof_lgb.npy")
oof_cb_v4 = np.load("oof_v4/oof_cb.npy")
oof_lgb_v4 = np.load("oof_v4/oof_lgb.npy")

oof_v3 = 0.744 * oof_cb_v3 + 0.256 * oof_lgb_v3
oof_v4 = 0.861 * oof_cb_v4 + 0.139 * oof_lgb_v4

proxy = lambda ll, auc: 0.6 * (1 - ll / 0.595) + 0.4 * auc

for w in [0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0]:
    b = w * oof_v4 + (1 - w) * oof_v3
    ll = log_loss(y, b)
    auc = roc_auc_score(y, b)
    print(f"Weight v4={w:.1f}, v3={1-w:.1f} -> OOF LogLoss: {ll:.5f} | ROC-AUC: {auc:.5f} | Proxy: {proxy(ll, auc):.5f}")
