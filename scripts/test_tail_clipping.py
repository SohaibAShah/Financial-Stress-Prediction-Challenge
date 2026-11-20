import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

df = pd.read_csv('data/raw/Train.csv', usecols=['liquidity_stress_next_30d'])
y = df['liquidity_stress_next_30d'].values

oof_nn = np.load('oof_v18_grand_neural_meta.npy')
oof_cb = np.load('oof_v19_cb_multicat_3seed.npy')
oof_te = np.load('oof_v24_te_catboost.npy')

blend = 0.57 * oof_nn + 0.24 * oof_cb + 0.19 * oof_te

print("Testing Tail Floor/Ceiling Clipping on OOF:")
print(f"{'eps':>8} | {'LogLoss':>8} | {'ROC-AUC':>8} | {'CompScore':>10}")
print("-" * 42)
for eps in [1e-6, 1e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2]:
    p_clip = np.clip(blend, eps, 1.0 - eps)
    ll = log_loss(y, p_clip)
    auc = roc_auc_score(y, p_clip)
    score = 0.6 * (1.0 - ll / 0.595) + 0.4 * auc
    print(f"{eps:8.1e} | {ll:8.5f} | {auc:8.5f} | {score:10.5f}")
