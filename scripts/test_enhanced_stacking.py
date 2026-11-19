import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import log_loss, roc_auc_score
from scipy.special import logit, expit
from pathlib import Path

ROOT = Path("/home/syed/PhD/Zindigi_Financial_Stress")
train = pd.read_csv(ROOT / "data/raw/Train.csv")
y_true = train["liquidity_stress_next_30d"].values

# Load OOFs
oof_v12_cb_d6 = np.load(ROOT / "oof_v12/oof_cb_d6.npy")
oof_v12_cb_d5 = np.load(ROOT / "oof_v12/oof_cb_d5.npy")
oof_v12_lgb   = np.load(ROOT / "oof_v12/oof_lgb.npy")
oof_v12_xgb   = np.load(ROOT / "oof_v12/oof_xgb.npy")
oof_v11_cb_d6 = np.load(ROOT / "oof_v11/oof_cb_d6.npy")
oof_v10_cb    = np.load(ROOT / "oof_v10/oof_cb_3seed.npy")
oof_v9_cb     = np.load(ROOT / "oof_v9/oof_cb_avg.npy")

CLIP = 1e-5
oof_list = [oof_v12_cb_d6, oof_v12_cb_d5, oof_v12_lgb, oof_v12_xgb, oof_v11_cb_d6, oof_v10_cb, oof_v9_cb]
X_meta = np.column_stack([logit(np.clip(p, CLIP, 1 - CLIP)) for p in oof_list])

# Add segment one-hot and normalized ARPU and activity rate
seg_dummies = pd.get_dummies(train["segment"], drop_first=True, dtype=float).values
arpu_norm = (np.log1p(train["arpu"].values) - 9.0) / 2.0
act_norm = train["x_90_d_activity_rate"].values

X_meta_enhanced = np.column_stack([X_meta, seg_dummies, arpu_norm, act_norm])
print(f"Enhanced Meta-features shape: {X_meta_enhanced.shape}")

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for C in [0.01, 0.05, 0.1, 0.5, 1.0, 2.0]:
    oof_stack = np.zeros(len(y_true))
    for tr, va in skf.split(X_meta_enhanced, y_true):
        clf = LogisticRegression(C=C, max_iter=500, solver="lbfgs")
        clf.fit(X_meta_enhanced[tr], y_true[tr])
        oof_stack[va] = clf.predict_proba(X_meta_enhanced[va])[:, 1]
    
    ll = log_loss(y_true, oof_stack)
    auc = roc_auc_score(y_true, oof_stack)
    proxy = 0.6 * (1.0 - ll / 0.595) + 0.4 * auc
    print(f"Enhanced Stacking C={C:6.3f} -> LogLoss: {ll:.5f} | AUC: {auc:.5f} | Proxy: {proxy:.5f}")
