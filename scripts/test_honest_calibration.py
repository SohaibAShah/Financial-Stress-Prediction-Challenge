import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from scipy.special import logit, expit
from scipy.optimize import minimize, root_scalar

ROOT = '/home/syed/PhD/Zindigi_Financial_Stress'

train = pd.read_csv(f'{ROOT}/data/raw/Train.csv')
y_true = train['liquidity_stress_next_30d'].values

oof_neural = np.load(f'{ROOT}/oof_v18_grand_neural_meta.npy')
oof_v24_cb = np.load(f'{ROOT}/oof_v24_te_catboost.npy')
oof_v19 = np.load(f'{ROOT}/oof_v19_cb_multicat_3seed.npy')
oof_v12_cb = np.load(f'{ROOT}/oof_v12/oof_cb_d6.npy')
oof_v25_cb = np.load(f'{ROOT}/oof_v25/oof_cb_d5.npy')

# OOF approximation of champion v22
oof_champ = 0.35 * oof_neural + 0.35 * oof_v19 + 0.30 * oof_v24_cb

CLIP = 1e-6
z_champ = logit(np.clip(oof_champ, CLIP, 1.0 - CLIP))

lr = LogisticRegression(C=1e5, solver='lbfgs')
lr.fit(z_champ.reshape(-1, 1), y_true)

slope = lr.coef_[0, 0]
intercept = lr.intercept_[0]

print(f"Champion OOF raw -> LogLoss: {log_loss(y_true, oof_champ):.6f} | AUC: {roc_auc_score(y_true, oof_champ):.6f}")
print(f"Logistic Regression Fit: Slope = {slope:.5f}, Intercept = {intercept:.5f}")

# What happens if we apply this exact Platt scaling to OOF?
z_platt = slope * z_champ + intercept
p_platt = expit(z_platt)

ll_platt = log_loss(y_true, p_platt)
auc_platt = roc_auc_score(y_true, p_platt)
sc_platt = 0.6 * (1.0 - ll_platt / 0.595) + 0.4 * auc_platt
sc_raw = 0.6 * (1.0 - log_loss(y_true, oof_champ) / 0.595) + 0.4 * roc_auc_score(y_true, oof_champ)

print(f"Platt Calibrated OOF -> LogLoss: {ll_platt:.6f} | AUC: {auc_platt:.6f} | Score: {sc_platt:.6f} (Gain: {sc_platt - sc_raw:+.6f})")

# Now let's test a 5-fold cross-fitted calibration on OOF to be 100% honest and prevent any leakage!
from sklearn.model_selection import StratifiedKFold
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

oof_cross_cal = np.zeros_like(oof_champ)
for trn_idx, val_idx in skf.split(z_champ, y_true):
    lr_fold = LogisticRegression(C=1e5, solver='lbfgs')
    lr_fold.fit(z_champ[trn_idx].reshape(-1, 1), y_true[trn_idx])
    oof_cross_cal[val_idx] = expit(lr_fold.predict_proba(z_champ[val_idx].reshape(-1, 1))[:, 1] if False else lr_fold.decision_function(z_champ[val_idx].reshape(-1, 1)))

ll_cross = log_loss(y_true, oof_cross_cal)
auc_cross = roc_auc_score(y_true, oof_cross_cal)
sc_cross = 0.6 * (1.0 - ll_cross / 0.595) + 0.4 * auc_cross
print(f"Cross-Fitted Platt OOF -> LogLoss: {ll_cross:.6f} | AUC: {auc_cross:.6f} | Score: {sc_cross:.6f} (Honest Gain: {sc_cross - sc_raw:+.6f})")
