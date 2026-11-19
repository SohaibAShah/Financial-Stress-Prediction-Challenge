import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
from scipy.optimize import minimize
from pathlib import Path

ROOT = Path("/home/syed/PhD/Zindigi_Financial_Stress")
train = pd.read_csv(ROOT / "data/raw/Train.csv")
y_true = train["liquidity_stress_next_30d"].values

def proxy(ll, auc):
    return 0.6 * (1.0 - ll / 0.595) + 0.4 * auc

candidates = {
    # v10
    "v10_cb_3seed": (np.load(ROOT / "oof_v10/oof_cb_3seed.npy"), np.load(ROOT / "oof_v10/test_cb_3seed.npy")),
    "v10_lgb":      (np.load(ROOT / "oof_v10/oof_lgb.npy"),      np.load(ROOT / "oof_v10/test_lgb.npy")),
    "v10_xgb":      (np.load(ROOT / "oof_v10/oof_xgb.npy"),      np.load(ROOT / "oof_v10/test_xgb.npy")),
    # v9
    "v9_cb_avg":    (np.load(ROOT / "oof_v9/oof_cb_avg.npy"),    np.load(ROOT / "oof_v9/test_cb_avg.npy")),
    "v9_lgb":       (np.load(ROOT / "oof_v9/oof_lgb.npy"),       np.load(ROOT / "oof_v9/test_lgb.npy")),
    "v9_xgb":       (np.load(ROOT / "oof_v9/oof_xgb.npy"),       np.load(ROOT / "oof_v9/test_xgb.npy")),
    # v8
    "v8_cb_avg":    (np.load(ROOT / "oof_v8/oof_cb_avg.npy"),    np.load(ROOT / "oof_v8/test_cb_avg.npy")),
    "v8_xgb":       (np.load(ROOT / "oof_v8/oof_xgb.npy"),       np.load(ROOT / "oof_v8/test_xgb.npy")),
    # v7
    "v7_cb_avg":    (np.load(ROOT / "oof_v7/oof_cb_avg.npy"),    np.load(ROOT / "oof_v7/test_cb_avg.npy")),
    "v7_lgb":       (np.load(ROOT / "oof_v7/oof_lgb.npy"),       np.load(ROOT / "oof_v7/test_lgb.npy")),
    "v7_xgb":       (np.load(ROOT / "oof_v7/oof_xgb.npy"),       np.load(ROOT / "oof_v7/test_xgb.npy")),
    # v6
    "v6_cb":        (np.load(ROOT / "oof_v6/oof_cb.npy"),        np.load(ROOT / "oof_v6/test_cb.npy")),
    # v5
    "v5_cb":        (np.load(ROOT / "oof_v5/oof_cb.npy"),        np.load(ROOT / "oof_v5/test_cb.npy")),
    "v5_lgb":       (np.load(ROOT / "oof_v5/oof_lgb.npy"),       np.load(ROOT / "oof_v5/test_lgb.npy")),
    "v5_xgb":       (np.load(ROOT / "oof_v5/oof_xgb.npy"),       np.load(ROOT / "oof_v5/test_xgb.npy")),
}

print("Individual Model Standalone Scores:")
for name, (oof, _) in candidates.items():
    ll = log_loss(y_true, np.clip(oof, 1e-15, 1 - 1e-15))
    auc = roc_auc_score(y_true, oof)
    print(f"  {name:15s} -> LogLoss: {ll:.5f} | AUC: {auc:.5f} | Proxy: {proxy(ll, auc):.5f}")

# Optimize weights across all candidates directly for PROXY SCORE (LogLoss + AUC)
keys = list(candidates.keys())
n = len(keys)
oof_matrix = np.column_stack([candidates[k][0] for k in keys])
test_matrix = np.column_stack([candidates[k][1] for k in keys])

def loss_func(w):
    w = np.maximum(0, w)
    if w.sum() == 0:
        return 999.0
    w = w / w.sum()
    pred = oof_matrix @ w
    p_clip = np.clip(pred, 1e-15, 1 - 1e-15)
    ll = log_loss(y_true, p_clip)
    auc = roc_auc_score(y_true, pred)
    # Target our exact solved leaderboard metric to maximize score!
    score = proxy(ll, auc)
    return -score

init_w = np.ones(n) / n
res = minimize(loss_func, init_w, bounds=[(0, 1)] * n, method="SLSQP")
w_opt = np.maximum(0, res.x)
w_opt /= w_opt.sum()

print("\nOptimized Proxy Weights:")
for k, w in zip(keys, w_opt):
    if w > 0.005:
        print(f"  {k:15s}: {w:6.4f} ({w*100:5.1f}%)")

pred_opt = oof_matrix @ w_opt
p_clip = np.clip(pred_opt, 1e-15, 1 - 1e-15)
ll_opt = log_loss(y_true, p_clip)
auc_opt = roc_auc_score(y_true, pred_opt)
print(f"\nOptimal Ensemble -> LogLoss: {ll_opt:.5f} | AUC: {auc_opt:.5f} | Proxy: {proxy(ll_opt, auc_opt):.5f}")
