import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
from scipy.optimize import minimize
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
train = pd.read_csv(ROOT / "data/raw/Train.csv")
y = train["liquidity_stress_next_30d"].values

proxy = lambda ll, auc: 0.6 * (1 - ll / 0.595) + 0.4 * auc

# Load our best OOF predictions
oof_v4_cb = np.load(ROOT / "oof_v4/oof_cb.npy")
oof_v5_cb = np.load(ROOT / "oof_v5/oof_cb.npy")
oof_v6_cb = np.load(ROOT / "oof_v6/oof_cb.npy")
oof_v7_cb = np.load(ROOT / "oof_v7/oof_cb_avg.npy")
oof_v7_lgb = np.load(ROOT / "oof_v7/oof_lgb.npy")

# Optimal uncalibrated blend
weights = [0.1057, 0.1491, 0.0840, 0.6208, 0.0403]
oof_blend = (
    weights[0] * oof_v4_cb +
    weights[1] * oof_v5_cb +
    weights[2] * oof_v6_cb +
    weights[3] * oof_v7_cb +
    weights[4] * oof_v7_lgb
)

ll_raw = log_loss(y, np.clip(oof_blend, 1e-15, 1 - 1e-15))
auc_raw = roc_auc_score(y, oof_blend)
print(f"Raw OOF Blend: LogLoss {ll_raw:.5f} | AUC {auc_raw:.5f} | Proxy: {proxy(ll_raw, auc_raw):.5f}")

# 1. Test different Platt scaling forms
from sklearn.linear_model import LogisticRegression
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))

cal = LogisticRegression(C=1e6).fit(logit(oof_blend)[:, None], y)
oof_platt = cal.predict_proba(logit(oof_blend)[:, None])[:, 1]
ll_platt = log_loss(y, np.clip(oof_platt, 1e-15, 1 - 1e-15))
print(f"Standard Platt Scaling: LogLoss {ll_platt:.5f} | AUC {roc_auc_score(y, oof_platt):.5f} | Proxy: {proxy(ll_platt, auc_raw):.5f}")

# 2. Test temperature scaling (optimizing T directly on logit)
def obj_temp(T):
    scaled_logit = logit(oof_blend) / T[0]
    p = 1.0 / (1.0 + np.exp(-scaled_logit))
    return log_loss(y, np.clip(p, 1e-15, 1 - 1e-15))

res_t = minimize(obj_temp, [1.0], bounds=[(0.5, 2.0)])
opt_t = res_t.x[0]
p_temp = 1.0 / (1.0 + np.exp(-logit(oof_blend) / opt_t))
ll_temp = log_loss(y, np.clip(p_temp, 1e-15, 1 - 1e-15))
print(f"Temperature Scaling (T={opt_t:.4f}): LogLoss {ll_temp:.5f} | Proxy: {proxy(ll_temp, auc_raw):.5f}")

# 3. Test 2-parameter affine calibration: logit_new = a * logit + b
def obj_affine(params):
    a, b = params
    p = 1.0 / (1.0 + np.exp(-(a * logit(oof_blend) + b)))
    return log_loss(y, np.clip(p, 1e-15, 1 - 1e-15))

res_aff = minimize(obj_affine, [1.0, 0.0], method="Nelder-Mead")
a_opt, b_opt = res_aff.x
p_aff = 1.0 / (1.0 + np.exp(-(a_opt * logit(oof_blend) + b_opt)))
ll_aff = log_loss(y, np.clip(p_aff, 1e-15, 1 - 1e-15))
print(f"Affine Logit (a={a_opt:.4f}, b={b_opt:.4f}): LogLoss {ll_aff:.5f} | Proxy: {proxy(ll_aff, auc_raw):.5f}")

# 4. Optimal Clipping Epsilon
eps_list = [1e-6, 1e-5, 1e-4, 5e-4, 1e-3, 2e-3, 5e-3]
print("\n--- Clipping Epsilon Impact on Log Loss ---")
for eps in eps_list:
    p_clipped = np.clip(p_aff, eps, 1.0 - eps)
    ll_clip = log_loss(y, p_clipped)
    print(f"  Epsilon {eps:8.1e} -> LogLoss: {ll_clip:.6f}")
