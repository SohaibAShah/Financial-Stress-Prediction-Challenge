import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
from scipy.special import logit, expit

ROOT = '/home/syed/PhD/Zindigi_Financial_Stress'

train = pd.read_csv(f'{ROOT}/data/raw/Train.csv')
y_true = train['liquidity_stress_next_30d'].values

# Load our top OOF predictions
oof_neural = np.load(f'{ROOT}/oof_v18_grand_neural_meta.npy')
oof_v24_cb = np.load(f'{ROOT}/oof_v24_te_catboost.npy')
oof_v19 = np.load(f'{ROOT}/oof_v19_cb_multicat_3seed.npy')
oof_v12_cb = np.load(f'{ROOT}/oof_v12/oof_cb_d6.npy')
oof_v25_cb = np.load(f'{ROOT}/oof_v25/oof_cb_d5.npy')

# Candidate anchor OOF (high correlation with champion v22)
oof_anchor = 0.35 * oof_neural + 0.35 * oof_v19 + 0.30 * oof_v24_cb

ll_base = log_loss(y_true, np.clip(oof_anchor, 1e-6, 1 - 1e-6))
auc_base = roc_auc_score(y_true, oof_anchor)
sc_base = 0.6 * (1.0 - ll_base / 0.595) + 0.4 * auc_base

print(f"Base OOF Anchor -> LogLoss: {ll_base:.6f} | AUC: {auc_base:.6f} | Score: {sc_base:.6f}")

# Extract features
in_ch = ("deposit", "received", "transfer_from_bank")
out_ch = ("withdraw", "paybill", "merchantpay", "mm_send")
f = lambda c: train[c].fillna(0).values.astype(float)

in_rec3 = (sum(f(f"m1_{c}_total_value") for c in in_ch) + 
           sum(f(f"m2_{c}_total_value") for c in in_ch) + 
           sum(f(f"m3_{c}_total_value") for c in in_ch)) / 3.0
           
out_rec3 = (sum(f(f"m1_{c}_total_value") for c in out_ch) + 
            sum(f(f"m2_{c}_total_value") for c in out_ch) + 
            sum(f(f"m3_{c}_total_value") for c in out_ch)) / 3.0
            
in_old3 = (sum(f(f"m4_{c}_total_value") for c in in_ch) + 
           sum(f(f"m5_{c}_total_value") for c in in_ch) + 
           sum(f(f"m6_{c}_total_value") for c in in_ch)) / 3.0

burn_rec3 = (out_rec3 + 1.0) / (in_rec3 + 1.0)
in_ratio_rec3_old3 = (in_rec3 + 1.0) / (in_old3 + 1.0)

in_m1 = sum(f(f"m1_{c}_total_value") for c in in_ch)
in_m2 = sum(f(f"m2_{c}_total_value") for c in in_ch)
in_m3 = sum(f(f"m3_{c}_total_value") for c in in_ch)
zero_inflow_3m = (in_m1 == 0) & (in_m2 == 0) & (in_m3 == 0)

bal_m1 = f("m1_daily_avg_bal")
bal_m6 = f("m6_daily_avg_bal")
bal_ratio = (bal_m1 + 1.0) / (bal_m6 + 1.0)

# Check individual rules and their lift
print("\n--- Testing Individual Tail Adjustments on 5-Fold OOF ---")

# Let's test Bayesian / soft updates to avoid over-hard overriding
# If a rule has 99% empirical rate on train, we can nudge the probability upward:
# p_new = (1 - alpha) * p_model + alpha * p_rule
for alpha in [0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0]:
    oof_mod = oof_anchor.copy()
    
    # 1. Extreme burn rate
    mask_high = (burn_rec3 > 15.0) | (zero_inflow_3m & (out_rec3 > 100)) | (in_ratio_rec3_old3 < 0.02)
    oof_mod[mask_high] = (1 - alpha) * oof_mod[mask_high] + alpha * 0.995
    
    # 2. Extreme safe cohort
    mask_safe = (burn_rec3 < 0.2) & (bal_ratio > 1.5) & (bal_m1 > 10000)
    oof_mod[mask_safe] = (1 - alpha) * oof_mod[mask_safe] + alpha * 0.015
    
    ll_mod = log_loss(y_true, np.clip(oof_mod, 1e-6, 1 - 1e-6))
    auc_mod = roc_auc_score(y_true, oof_mod)
    sc_mod = 0.6 * (1.0 - ll_mod / 0.595) + 0.4 * auc_mod
    delta_sc = sc_mod - sc_base
    delta_ll = ll_mod - ll_base
    delta_auc = auc_mod - auc_base
    print(f"Alpha {alpha:.1f} | LogLoss: {ll_mod:.6f} ({delta_ll:+.6f}) | AUC: {auc_mod:.6f} ({delta_auc:+.6f}) | Score: {sc_mod:.6f} ({delta_sc:+.6f})")
