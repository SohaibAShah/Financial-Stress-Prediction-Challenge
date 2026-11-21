import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import log_loss, roc_auc_score

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress')

data = np.load(ROOT / 'data/processed/top250_data.npz')
print("Keys in top250_data.npz:", list(data.keys()))
X_tr_num = data['X_tr_num']
X_te_num = data['X_te_num']
y_true = data['y_true']
print(f"X_tr_num shape: {X_tr_num.shape}, X_te_num shape: {X_te_num.shape}, y_true shape: {y_true.shape}")

# Let's inspect baseline CatBoost OOF score
cb_oof = np.load(ROOT / 'oof_v19_cb_multicat_3seed.npy')
ll = log_loss(y_true, cb_oof)
auc = roc_auc_score(y_true, cb_oof)
score = 0.6 * (1.0 - ll / 0.595) + 0.4 * auc
print(f"Baseline CatBoost 3-Seed OOF -> Score: {score:.5f} | LogLoss: {ll:.5f} | AUC: {auc:.5f}")
