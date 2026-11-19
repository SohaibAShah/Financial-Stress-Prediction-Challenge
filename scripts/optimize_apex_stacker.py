import glob
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logit, expit
from sklearn.linear_model import LogisticRegression, RidgeClassifier, Ridge
from sklearn.metrics import log_loss, roc_auc_score

df = pd.read_csv('data/raw/Train.csv', usecols=['liquidity_stress_next_30d'])
y = df['liquidity_stress_next_30d'].values

def comp_score(y_true, y_pred):
    y_pred = np.clip(y_pred, 1e-15, 1 - 1e-15)
    ll = log_loss(y_true, y_pred)
    auc = roc_auc_score(y_true, y_pred)
    score = 0.6 * (1.0 - ll / 0.595) + 0.4 * auc
    return score, ll, auc

model_names = [
    'oof_v18_grand_neural_meta',
    'oof_v24_te_catboost',
    'oof_v19_cb_multicat_3seed',
    'oof_v34_cb6',
    'oof_v34_cb5',
    'oof_v33_cb_shocks',
    'oof_v27_cust_panel_cb',
    'oof_v18_cb_d7',
    'oof_v21_cb_temporal',
    'oof_v24_te_xgb',
    'oof_v24_te_lgb',
    'oof_v34_xgb',
    'oof_v18_xgb_gpu',
    'oof_v29_xgb_shocks',
    'oof_v34_lgb'
]

X_oof = []
valid_names = []
for name in model_names:
    fname = f"{name}.npy"
    if glob.glob(fname):
        arr = np.load(fname)
        X_oof.append(arr)
        valid_names.append(name)

X_oof = np.column_stack(X_oof)
N_models = X_oof.shape[1]

# 1. Smooth LogLoss Optimization of Simplex Weights (Nelder-Mead & SLSQP)
def ll_loss(weights):
    w = np.array(weights)
    w = np.maximum(w, 0)
    w = w / np.sum(w)
    pred = np.clip(X_oof @ w, 1e-15, 1 - 1e-15)
    return log_loss(y, pred)

w0 = np.ones(N_models) / N_models
bounds = [(0, 1) for _ in range(N_models)]
res = minimize(ll_loss, w0, method='SLSQP', bounds=bounds, constraints={'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0})
opt_w = np.maximum(res.x, 0)
opt_w = opt_w / np.sum(opt_w)

blend_pred = X_oof @ opt_w
s_opt, ll_opt, auc_opt = comp_score(y, blend_pred)
print(f"SLSQP LogLoss-Optimal Blend: Score={s_opt:.5f} | LogLoss={ll_opt:.5f} | AUC={auc_opt:.5f}")

print("Active Weights (>1%):")
for name, w in zip(valid_names, opt_w):
    if w > 0.01:
        print(f"  {name:30s}: {w*100:5.2f}%")

# Post-calibration
blend_logits = logit(np.clip(blend_pred, 1e-6, 1 - 1e-6))
def cal_loss(params):
    s, b = params
    p = expit(s * blend_logits + b)
    return log_loss(y, p)

r_cal = minimize(cal_loss, [1.0, 0.0], method='Nelder-Mead')
s_b, b_b = r_cal.x
p_cal = expit(s_b * blend_logits + b_b)
s_c, ll_c, auc_c = comp_score(y, p_cal)
print(f"Calibrated Simplex Blend: Score={s_c:.5f} | LogLoss={ll_c:.5f} | AUC={auc_c:.5f}")
print(f"Calibration: s={s_b:.4f}, b={b_b:.4f}")

# 2. Out-of-fold L2 Logit Stacker (Ridge/ElasticNet on Logits)
X_logits = logit(np.clip(X_oof, 1e-6, 1 - 1e-6))
for C in [0.001, 0.01, 0.1, 0.5, 1.0, 5.0, 10.0]:
    lr = LogisticRegression(C=C, solver='lbfgs', max_iter=1000)
    lr.fit(X_logits, y)
    p_lr = lr.predict_proba(X_logits)[:, 1]
    s_lr, ll_lr, a_lr = comp_score(y, p_lr)
    print(f"LogisticRegression(C={C:6.3f}): Score={s_lr:.5f} | LogLoss={ll_lr:.5f} | AUC={a_lr:.5f}")
