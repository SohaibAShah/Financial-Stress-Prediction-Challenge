import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import log_loss, roc_auc_score

train = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Train.csv')
y_true = train['liquidity_stress_next_30d'].values

oof_neural = np.load('/home/syed/PhD/Zindigi_Financial_Stress/oof_v18_grand_neural_meta.npy')
oof_v19 = np.load('/home/syed/PhD/Zindigi_Financial_Stress/oof_v19_cb_multicat_3seed.npy')
oof_v24_cb = np.load('/home/syed/PhD/Zindigi_Financial_Stress/oof_v24_te_catboost.npy')
oof_v27 = np.load('/home/syed/PhD/Zindigi_Financial_Stress/oof_v27_cust_panel_cb.npy')

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for fold, (trn_idx, val_idx) in enumerate(skf.split(train, y_true)):
    y_val = y_true[val_idx]
    
    # Check each model on this fold
    sc_nn = 0.6 * (1 - log_loss(y_val, oof_neural[val_idx]) / 0.595) + 0.4 * roc_auc_score(y_val, oof_neural[val_idx])
    sc_v19 = 0.6 * (1 - log_loss(y_val, oof_v19[val_idx]) / 0.595) + 0.4 * roc_auc_score(y_val, oof_v19[val_idx])
    sc_v24 = 0.6 * (1 - log_loss(y_val, oof_v24_cb[val_idx]) / 0.595) + 0.4 * roc_auc_score(y_val, oof_v24_cb[val_idx])
    sc_v27 = 0.6 * (1 - log_loss(y_val, oof_v27[val_idx]) / 0.595) + 0.4 * roc_auc_score(y_val, oof_v27[val_idx])
    
    print(f"Fold {fold+1}: Target Mean={y_val.mean():.4f} | Neural: {sc_nn:.5f} | v19: {sc_v19:.5f} | v24: {sc_v24:.5f} | v27: {sc_v27:.5f}")
