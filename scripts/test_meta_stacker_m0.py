import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from scipy.special import logit, expit
import lightgbm as lgb
import time

ROOT = '/home/syed/PhD/Zindigi_Financial_Stress'

print("=== TESTING META-STACKER WITH MONTH-7 PREDICTED FEATURES ===")
train = pd.read_csv(f'{ROOT}/data/raw/Train.csv')
y_true = train['liquidity_stress_next_30d'].values

# Load base model OOFs
oof_models = {
    'v18_grand_neural': np.load(f'{ROOT}/oof_v18_grand_neural_meta.npy'),
    'v24_cb': np.load(f'{ROOT}/oof_v24_te_catboost.npy'),
    'v19_multicat': np.load(f'{ROOT}/oof_v19_cb_multicat_3seed.npy'),
    'v25_cb_d5': np.load(f'{ROOT}/oof_v25/oof_cb_d5.npy'),
    'v12_cb_d6': np.load(f'{ROOT}/oof_v12/oof_cb_d6.npy'),
    'v12_lgb': np.load(f'{ROOT}/oof_v12/oof_lgb.npy'),
}

CLIP = 1e-6
X_base_logits = np.column_stack([logit(np.clip(p, CLIP, 1.0 - CLIP)) for p in oof_models.values()])

# Domain features
seg_cats = ['HVC', 'LVC', 'MVC']
seg_dummies = pd.get_dummies(pd.Categorical(train['segment'], categories=seg_cats), drop_first=True, dtype=float).values
med_arpu = train['arpu'].median()
arpu_scaled = (np.log1p(train['arpu'].fillna(med_arpu).values) - 9.0) / 2.0
act_scaled = train['x_90_d_activity_rate'].fillna(0).values

# Structural flows
in_ch = ("deposit", "received", "transfer_from_bank")
out_ch = ("withdraw", "paybill", "merchantpay", "mm_send")
f = lambda c: train[c].fillna(0).values.astype(float)

in_rec3 = (sum(f(f"m1_{c}_total_value") for c in in_ch) + 
           sum(f(f"m2_{c}_total_value") for c in in_ch) + 
           sum(f(f"m3_{c}_total_value") for c in in_ch)) / 3.0
out_rec3 = (sum(f(f"m1_{c}_total_value") for c in out_ch) + 
            sum(f(f"m2_{c}_total_value") for c in out_ch) + 
            sum(f(f"m3_{c}_total_value") for c in out_ch)) / 3.0
burn_rec3 = np.log1p((out_rec3 + 1.0) / (in_rec3 + 1.0))

bal_m1 = f("m1_daily_avg_bal")
bal_m6 = f("m6_daily_avg_bal")
bal_drain = np.log1p(bal_m6) - np.log1p(bal_m1)
runway_m1 = np.log1p(bal_m1 + 1.0) - np.log1p(out_rec3 + 1.0)

# Build feature matrix without m0 features
X_meta_std = np.column_stack([X_base_logits, seg_dummies, arpu_scaled, act_scaled, burn_rec3, bal_drain, runway_m1])

# Baseline: Logistic Regression (L2) with non-negative constraints on model weights
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

oof_std = np.zeros(len(y_true))
for trn_idx, val_idx in skf.split(X_meta_std, y_true):
    clf = LogisticRegression(C=1.0, max_iter=1000)
    clf.fit(X_meta_std[trn_idx], y_true[trn_idx])
    oof_std[val_idx] = clf.predict_proba(X_meta_std[val_idx])[:, 1]

ll_std = log_loss(y_true, oof_std)
auc_std = roc_auc_score(y_true, oof_std)
sc_std = 0.6 * (1.0 - ll_std / 0.595) + 0.4 * auc_std

print(f"Standard Meta-Stacker OOF -> LogLoss: {ll_std:.5f} | AUC: {auc_std:.5f} | Score: {sc_std:.5f}")
