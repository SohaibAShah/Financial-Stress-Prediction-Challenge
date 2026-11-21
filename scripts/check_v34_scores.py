import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
from scipy.special import logit, expit
from scipy.optimize import root_scalar

y_true = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Train.csv')['liquidity_stress_next_30d'].values

for m in ['cb6', 'cb5', 'lgb', 'xgb']:
    oof = np.load(f'/home/syed/PhD/Zindigi_Financial_Stress/oof_v34_{m}.npy')
    ll = log_loss(y_true, np.clip(oof, 1e-6, 1-1e-6))
    auc = roc_auc_score(y_true, oof)
    sc = 0.6 * (1.0 - ll / 0.595) + 0.4 * auc
    print(f"V34 {m:5s} -> LogLoss: {ll:.5f} | AUC: {auc:.5f} | Score: {sc:.5f}")
