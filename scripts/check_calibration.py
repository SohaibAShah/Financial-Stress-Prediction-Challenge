import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
from scipy.special import logit, expit
from scipy.optimize import minimize
from pathlib import Path

ROOT = Path("/home/syed/PhD/Zindigi_Financial_Stress")
train = pd.read_csv(ROOT / "data/raw/Train.csv")
y_true = train["liquidity_stress_next_30d"].values

oof_cb = np.load(ROOT / "oof_v10/oof_cb_3seed.npy")
oof_lgb = np.load(ROOT / "oof_v10/oof_lgb.npy")
oof_xgb = np.load(ROOT / "oof_v10/oof_xgb.npy")

oof_v5 = np.load(ROOT / "oof_v5/oof_cb.npy")
oof_v7 = np.load(ROOT / "oof_v7/oof_cb_avg.npy")
oof_v9 = np.load(ROOT / "oof_v9/oof_cb_avg.npy")

print(f"Train positive rate: {y_true.mean():.6f}")

w_m = [0.0944, 0.0130, 0.3948, 0.4395, 0.0584]
oof_raw_ensemble = w_m[0]*oof_v5 + w_m[1]*oof_v7 + w_m[2]*oof_v9 + w_m[3]*oof_cb + w_m[4]*oof_lgb

print(f"Raw Ensemble  -> LogLoss: {log_loss(y_true, oof_raw_ensemble):.5f} | AUC: {roc_auc_score(y_true, oof_raw_ensemble):.5f} | Mean: {oof_raw_ensemble.mean():.5f}")

# Temperature scaling: p_scaled = expit(logit(p) / T)
def temp_opt(T):
    p = expit(logit(oof_raw_ensemble) / T[0])
    return log_loss(y_true, p)

res_temp = minimize(temp_opt, [1.0], method="Nelder-Mead")
best_T = res_temp.x[0]
p_temp = expit(logit(oof_raw_ensemble) / best_T)
print(f"Optimal Temperature T: {best_T:.4f} -> LogLoss: {log_loss(y_true, p_temp):.5f}")

# Prior shift / bias correction: logit(p) + bias
def bias_opt(b):
    p = expit(logit(oof_raw_ensemble) + b[0])
    return log_loss(y_true, p)

res_bias = minimize(bias_opt, [0.0], method="Nelder-Mead")
best_b = res_bias.x[0]
p_bias = expit(logit(oof_raw_ensemble) + best_b)
print(f"Optimal Bias shift b: {best_b:.5f} -> LogLoss: {log_loss(y_true, p_bias):.5f}")

# Combined 2-parameter affine scaling: logit(p)*a + b
def affine_opt(params):
    a, b = params
    p = expit(logit(oof_raw_ensemble)*a + b)
    return log_loss(y_true, p)

res_aff = minimize(affine_opt, [1.0, 0.0], method="Nelder-Mead")
a_opt, b_opt = res_aff.x
p_aff = expit(logit(oof_raw_ensemble)*a_opt + b_opt)
print(f"Optimal Affine (a={a_opt:.4f}, b={b_opt:.5f}) -> LogLoss: {log_loss(y_true, p_aff):.5f}")
