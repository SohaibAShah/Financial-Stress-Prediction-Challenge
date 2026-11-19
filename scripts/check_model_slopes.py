import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from scipy.special import logit, expit

train = pd.read_csv('data/raw/Train.csv')
y = train['liquidity_stress_next_30d'].values

models = {
    'v18_grand_neural': np.load('oof_v18_grand_neural_meta.npy'),
    'v25_cb_d6': np.load('oof_v25/oof_cb_d6.npy'),
    'v25_cb_d5': np.load('oof_v25/oof_cb_d5.npy'),
    'v24_cb': np.load('oof_v24_te_catboost.npy'),
    'v19_multicat': np.load('oof_v19_cb_multicat_3seed.npy'),
    'v12_cb_d6': np.load('oof_v12/oof_cb_d6.npy'),
    'v12_lgb': np.load('oof_v12/oof_lgb.npy'),
    'v12_xgb': np.load('oof_v12/oof_xgb.npy'),
}

print("=== LOGIT SLOPE (CALIBRATION SHARPNESS) ON 40,000 OOF LABELS ===")
print(f"{'Model':25s} | {'LogLoss':8s} | {'AUC':7s} | {'Mean':7s} | {'Logit Slope':12s} | {'Intercept':10s}")
print("-" * 80)

CLIP = 1e-6
for name, p in models.items():
    z = logit(np.clip(p, CLIP, 1 - CLIP)).reshape(-1, 1)
    lr = LogisticRegression(C=1e5, solver='lbfgs')
    lr.fit(z, y)
    slope = lr.coef_[0, 0]
    intercept = lr.intercept_[0]
    ll = log_loss(y, p)
    auc = roc_auc_score(y, p)
    print(f"{name:25s} | {ll:.5f}  | {auc:.5f} | {p.mean():.4f}  | {slope:10.4f}   | {intercept:8.4f}")
