import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, RidgeClassifier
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

test_v12_cb_d6 = np.load(ROOT / "oof_v12/test_cb_d6.npy")
test_v12_cb_d5 = np.load(ROOT / "oof_v12/test_cb_d5.npy")
test_v12_lgb   = np.load(ROOT / "oof_v12/test_lgb.npy")
test_v12_xgb   = np.load(ROOT / "oof_v12/test_xgb.npy")
test_v11_cb_d6 = np.load(ROOT / "oof_v11/test_cb_d6.npy")
test_v10_cb    = np.load(ROOT / "oof_v10/test_cb_3seed.npy")
test_v9_cb     = np.load(ROOT / "oof_v9/test_cb_avg.npy")

# Convert OOFs to log-odds
CLIP = 1e-5
oof_list = [oof_v12_cb_d6, oof_v12_cb_d5, oof_v12_lgb, oof_v12_xgb, oof_v11_cb_d6, oof_v10_cb, oof_v9_cb]
test_list = [test_v12_cb_d6, test_v12_cb_d5, test_v12_lgb, test_v12_xgb, test_v11_cb_d6, test_v10_cb, test_v9_cb]

X_meta_oof = np.column_stack([logit(np.clip(p, CLIP, 1 - CLIP)) for p in oof_list])
X_meta_test = np.column_stack([logit(np.clip(p, CLIP, 1 - CLIP)) for p in test_list])

print(f"Meta-features matrix shape: {X_meta_oof.shape}")

# Test Stacking with regularized Logistic Regression across different C values
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for C in [0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0]:
    oof_stack = np.zeros(len(y_true))
    for tr, va in skf.split(X_meta_oof, y_true):
        clf = LogisticRegression(C=C, max_iter=500, solver="lbfgs")
        clf.fit(X_meta_oof[tr], y_true[tr])
        oof_stack[va] = clf.predict_proba(X_meta_oof[va])[:, 1]
    
    ll = log_loss(y_true, oof_stack)
    auc = roc_auc_score(y_true, oof_stack)
    proxy = 0.6 * (1.0 - ll / 0.595) + 0.4 * auc
    print(f"Stacking LogReg C={C:6.3f} -> LogLoss: {ll:.5f} | AUC: {auc:.5f} | Proxy: {proxy:.5f}")
