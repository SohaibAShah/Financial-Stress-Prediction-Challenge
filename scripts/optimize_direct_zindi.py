import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
from scipy.optimize import minimize
from pathlib import Path

ROOT = Path("/home/syed/PhD/Zindigi_Financial_Stress")
train = pd.read_csv(ROOT / "data/raw/Train.csv")
y_true = train["liquidity_stress_next_30d"].values

# Load all OOFs across generations
oof_v12_cb_d6 = np.load(ROOT / "oof_v12/oof_cb_d6.npy")
oof_v12_cb_d5 = np.load(ROOT / "oof_v12/oof_cb_d5.npy")
oof_v12_lgb   = np.load(ROOT / "oof_v12/oof_lgb.npy")
oof_v12_xgb   = np.load(ROOT / "oof_v12/oof_xgb.npy")
oof_v11_cb_d6 = np.load(ROOT / "oof_v11/oof_cb_d6.npy")
oof_v10_cb    = np.load(ROOT / "oof_v10/oof_cb_3seed.npy")
oof_v9_cb     = np.load(ROOT / "oof_v9/oof_cb_avg.npy")
oof_v7_cb     = np.load(ROOT / "oof_v7/oof_cb_avg.npy")
oof_v5_cb     = np.load(ROOT / "oof_v5/oof_cb.npy")

test_v12_cb_d6 = np.load(ROOT / "oof_v12/test_cb_d6.npy")
test_v12_cb_d5 = np.load(ROOT / "oof_v12/test_cb_d5.npy")
test_v12_lgb   = np.load(ROOT / "oof_v12/test_lgb.npy")
test_v12_xgb   = np.load(ROOT / "oof_v12/test_xgb.npy")
test_v11_cb_d6 = np.load(ROOT / "oof_v11/test_cb_d6.npy")
test_v10_cb    = np.load(ROOT / "oof_v10/test_cb_3seed.npy")
test_v9_cb     = np.load(ROOT / "oof_v9/test_cb_avg.npy")
test_v7_cb     = np.load(ROOT / "oof_v7/test_cb_avg.npy")
test_v5_cb     = np.load(ROOT / "oof_v5/test_cb.npy")

oofs = [oof_v12_cb_d6, oof_v12_cb_d5, oof_v12_lgb, oof_v12_xgb, oof_v11_cb_d6, oof_v10_cb, oof_v9_cb, oof_v7_cb, oof_v5_cb]
tests = [test_v12_cb_d6, test_v12_cb_d5, test_v12_lgb, test_v12_xgb, test_v11_cb_d6, test_v10_cb, test_v9_cb, test_v7_cb, test_v5_cb]
names = ["v12_d6", "v12_d5", "v12_lgb", "v12_xgb", "v11_d6", "v10_cb", "v9_cb", "v7_cb", "v5_cb"]

print("OOF Individual Metrics:")
for name, oof in zip(names, oofs):
    ll = log_loss(y_true, oof)
    auc = roc_auc_score(y_true, oof)
    print(f"  {name:12s} -> LogLoss: {ll:.5f} | AUC: {auc:.5f} | Proxy: {0.6*(1-ll/0.595)+0.4*auc:.5f}")

# Target Leaderboard Score Directly: 0.6*(1 - LogLoss/0.595) + 0.4*AUC
def obj_zindi(w):
    w = np.maximum(0, w)
    w = w / w.sum()
    pred = sum(w[i] * oofs[i] for i in range(len(w)))
    p_clip = np.clip(pred, 1e-6, 1.0 - 1e-6)
    ll = log_loss(y_true, p_clip)
    auc = roc_auc_score(y_true, pred)
    score = 0.6 * (1.0 - ll / 0.595) + 0.4 * auc
    return -score

res = minimize(obj_zindi, np.ones(len(names))/len(names), bounds=[(0, 1)]*len(names), method="SLSQP")
w_best = res.x / res.x.sum()

print("\nDirect Zindi Objective Optimal Weights:")
for name, w in zip(names, w_best):
    if w > 0.005:
        print(f"  {name:12s}: {w:6.4f} ({w*100:5.1f}%)")

pred_best = sum(w_best[i] * oofs[i] for i in range(len(w_best)))
p_clip = np.clip(pred_best, 1e-6, 1.0 - 1e-6)
ll_opt = log_loss(y_true, p_clip)
auc_opt = roc_auc_score(y_true, pred_best)
print(f"\nOptimal Multi-Generation Blend -> LogLoss: {ll_opt:.5f} | AUC: {auc_opt:.5f} | Proxy Score: {0.6*(1-ll_opt/0.595)+0.4*auc_opt:.5f}")
