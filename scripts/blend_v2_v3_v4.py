import pandas as pd
import numpy as np
from sklearn.metrics import log_loss, roc_auc_score
from scipy.optimize import minimize

# Load OOFs
train = pd.read_csv("data/raw/Train.csv")
y = train["liquidity_stress_next_30d"].values

oof_cb_v2 = np.load("oof_v2/oof_cb.npy")
oof_lgb_v2 = np.load("oof_v2/oof_lgb.npy")
oof_v2 = 0.514 * oof_cb_v2 + 0.486 * oof_lgb_v2

oof_cb_v3 = np.load("oof_v3/oof_cb.npy")
oof_lgb_v3 = np.load("oof_v3/oof_lgb.npy")
oof_v3 = 0.744 * oof_cb_v3 + 0.256 * oof_lgb_v3

oof_cb_v4 = np.load("oof_v4/oof_cb.npy")
oof_lgb_v4 = np.load("oof_v4/oof_lgb.npy")
oof_v4 = 0.861 * oof_cb_v4 + 0.139 * oof_lgb_v4

proxy = lambda ll, auc: 0.6 * (1 - ll / 0.595) + 0.4 * auc

def obj(w):
    w1, w2, w3 = w
    p = (w1 * oof_v2 + w2 * oof_v3 + w3 * oof_v4) / (w1 + w2 + w3)
    return log_loss(y, np.clip(p, 1e-15, 1 - 1e-15))

res = minimize(obj, [0.15, 0.35, 0.50], bounds=[(0, 1), (0, 1), (0, 1)], method="Nelder-Mead")
w = res.x / res.x.sum()
print(f"Optimal 3-iteration weights: v2={w[0]:.3f}, v3={w[1]:.3f}, v4={w[2]:.3f}")

p_opt = w[0] * oof_v2 + w[1] * oof_v3 + w[2] * oof_v4
ll = log_loss(y, p_opt)
auc = roc_auc_score(y, p_opt)
print(f"Optimal OOF LogLoss: {ll:.5f} | ROC-AUC: {auc:.5f} | Proxy: {proxy(ll, auc):.5f}")

# Check test predictions
s2 = pd.read_csv("submissions/sub_ensemble_v2_calibrated.csv")
s3 = pd.read_csv("submissions/sub_ensemble_v3_calibrated.csv")
s4 = pd.read_csv("submissions/sub_ensemble_v4_calibrated.csv")

p_test_blend = w[0] * s2["Target"] + w[1] * s3["Target"] + w[2] * s4["Target"]
sub_multi = pd.DataFrame({"ID": s2["ID"], "Target": p_test_blend})
sub_multi.to_csv("submissions/sub_ensemble_multi_generation_v234.csv", index=False)
print("Saved submissions/sub_ensemble_multi_generation_v234.csv successfully!")
print(f"Stats: Mean={p_test_blend.mean():.4f}, Min={p_test_blend.min():.5f}, Max={p_test_blend.max():.5f}")
