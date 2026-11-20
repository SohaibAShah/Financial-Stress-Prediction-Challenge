import numpy as np
import pandas as pd
from scipy.special import logit, expit
from scipy.optimize import root_scalar
from sklearn.metrics import log_loss, roc_auc_score

df = pd.read_csv('data/raw/Train.csv', usecols=['liquidity_stress_next_30d'])
y = df['liquidity_stress_next_30d'].values

oof_nn = np.load('oof_v18_grand_neural_meta.npy')
oof_cb = np.load('oof_v19_cb_multicat_3seed.npy')
oof_te = np.load('oof_v24_te_catboost.npy')

blend = 0.57 * oof_nn + 0.24 * oof_cb + 0.19 * oof_te
z = logit(np.clip(blend, 1e-6, 1 - 1e-6))

print("Testing Logit Slope (Confidence Sharpening) on OOF:")
print(f"{'Slope s':>8} | {'LogLoss':>8} | {'ROC-AUC':>8} | {'CompScore':>10}")
print("-" * 42)
for s in [0.90, 0.95, 1.00, 1.02, 1.05, 1.08, 1.10, 1.15, 1.20]:
    def fn(b):
        return expit(s * z + b).mean() - 0.150
    res = root_scalar(fn, bracket=[-1.0, 1.0])
    p_s = expit(s * z + res.root)
    ll = log_loss(y, p_s)
    auc = roc_auc_score(y, p_s)
    score = 0.6 * (1.0 - ll / 0.595) + 0.4 * auc
    print(f"{s:8.2f} | {ll:8.5f} | {auc:8.5f} | {score:10.5f}")
