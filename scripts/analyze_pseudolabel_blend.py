import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
from scipy.optimize import minimize
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
train_df = pd.read_csv(ROOT / "data/raw/Train.csv")
y = train_df["liquidity_stress_next_30d"].values

proxy = lambda ll, auc: 0.6 * (1 - ll / 0.595) + 0.4 * auc
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))

oof_v3_cb = np.load(ROOT / "oof_v3/oof_cb.npy")
oof_v4_cb = np.load(ROOT / "oof_v4/oof_cb.npy")
oof_v5_cb = np.load(ROOT / "oof_v5/oof_cb.npy")
oof_pl_cb = np.load(ROOT / "oof_pl/oof_cb.npy")

test_v3_cb = np.load(ROOT / "oof_v3/test_cb.npy")
test_v4_cb = np.load(ROOT / "oof_v4/test_cb.npy")
test_v5_cb = np.load(ROOT / "oof_v5/test_cb.npy")
test_pl_cb = np.load(ROOT / "oof_pl/test_cb.npy")

oof_v4_lgb = np.load(ROOT / "oof_v4/oof_lgb.npy")
test_v4_lgb = np.load(ROOT / "oof_v4/test_lgb.npy")

oof_pl_lgb = np.load(ROOT / "oof_pl/oof_lgb.npy")
test_pl_lgb = np.load(ROOT / "oof_pl/test_lgb.npy")

print("--- Individual OOF Performance ---")
for name, arr in [("v3 CB", oof_v3_cb), ("v4 CB", oof_v4_cb), ("v5 CB", oof_v5_cb), ("PL CB", oof_pl_cb), ("v4 LGB", oof_v4_lgb), ("PL LGB", oof_pl_lgb)]:
    ll = log_loss(y, np.clip(arr, 1e-15, 1 - 1e-15))
    auc = roc_auc_score(y, arr)
    print(f"  {name:10s} -> LogLoss: {ll:.5f} | AUC: {auc:.5f} | Proxy: {proxy(ll, auc):.5f}")

# Check correlation matrix
models = {
    "v3_cb": oof_v3_cb,
    "v4_cb": oof_v4_cb,
    "v5_cb": oof_v5_cb,
    "pl_cb": oof_pl_cb,
    "pl_lgb": oof_pl_lgb
}
corr_df = pd.DataFrame({k: v for k, v in models.items()}).corr()
print("\n--- Correlation Matrix ---")
print(corr_df.round(4))

# Optimize multi-generation blend including PL
oofs = [oof_v3_cb, oof_v4_cb, oof_v5_cb, oof_pl_cb, oof_pl_lgb]
tests = [test_v3_cb, test_v4_cb, test_v5_cb, test_pl_cb, test_pl_lgb]

def obj(w):
    w = np.array(w)
    w = w / np.sum(w)
    pred = sum(w[i] * oofs[i] for i in range(len(w)))
    return log_loss(y, np.clip(pred, 1e-15, 1 - 1e-15))

init_w = [0.15, 0.35, 0.25, 0.20, 0.05]
bounds = [(0, 1)] * len(init_w)
res = minimize(obj, init_w, bounds=bounds, method="Nelder-Mead")
opt_w = res.x / np.sum(res.x)

print("\n--- Optimal Multi-Generation PL Blend Weights ---")
for name, w in zip(["v3_cb", "v4_cb", "v5_cb", "pl_cb", "pl_lgb"], opt_w):
    print(f"  {name:10s}: {w:.4f}")

oof_blend = sum(opt_w[i] * oofs[i] for i in range(len(opt_w)))
test_blend = sum(opt_w[i] * tests[i] for i in range(len(opt_w)))

ll_raw = log_loss(y, np.clip(oof_blend, 1e-15, 1 - 1e-15))
auc_raw = roc_auc_score(y, oof_blend)
print(f"\nRaw Blend OOF: LogLoss {ll_raw:.5f} | AUC {auc_raw:.5f} | Proxy: {proxy(ll_raw, auc_raw):.5f}")

# Cross-fitted Platt Calibration
cf = np.zeros(len(y))
skf = StratifiedKFold(5, shuffle=True, random_state=42)
for tr, va in skf.split(oof_blend, y):
    c = LogisticRegression(C=1e6).fit(logit(oof_blend[tr])[:, None], y[tr])
    cf[va] = c.predict_proba(logit(oof_blend[va])[:, None])[:, 1]

cal = LogisticRegression(C=1e6).fit(logit(oof_blend)[:, None], y)
test_cal = np.clip(cal.predict_proba(logit(test_blend)[:, None])[:, 1], 1e-4, 1 - 1e-4)

ll_cal = log_loss(y, np.clip(cf, 1e-15, 1 - 1e-15))
auc_cal = roc_auc_score(y, cf)
print(f"Calibrated Blend OOF: LogLoss {ll_cal:.5f} | AUC {auc_cal:.5f} | Proxy: {proxy(ll_cal, auc_cal):.5f}")
print(f"Platt Calibrator: Slope {cal.coef_[0,0]:.4f}, Intercept {cal.intercept_[0]:.4f}")
