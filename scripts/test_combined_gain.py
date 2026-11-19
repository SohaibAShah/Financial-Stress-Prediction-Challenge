import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from scipy.special import logit, expit

ROOT = '/home/syed/PhD/Zindigi_Financial_Stress'
train = pd.read_csv(f'{ROOT}/data/raw/Train.csv')
y_true = train['liquidity_stress_next_30d'].values

oof_neural = np.load(f'{ROOT}/oof_v18_grand_neural_meta.npy')
oof_v24_cb = np.load(f'{ROOT}/oof_v24_te_catboost.npy')
oof_v19 = np.load(f'{ROOT}/oof_v19_cb_multicat_3seed.npy')

oof_champ = 0.35 * oof_neural + 0.35 * oof_v19 + 0.30 * oof_v24_cb

ll_base = log_loss(y_true, oof_champ)
auc_base = roc_auc_score(y_true, oof_champ)
sc_base = 0.6 * (1.0 - ll_base / 0.595) + 0.4 * auc_base

# Step 1: Platt Scaling (slope ~ 1.05)
z_champ = logit(np.clip(oof_champ, 1e-6, 1.0 - 1e-6))
z_sharp = 1.05058 * z_champ + 0.06010
p_sharp = expit(z_sharp)

# Step 2: High purity tail adjustment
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

p_combined = p_sharp.copy()
mask_high = (burn_rec3 > 15.0) | (zero_inflow_3m & (out_rec3 > 100)) | (in_ratio_rec3_old3 < 0.02)
p_combined[mask_high] = 0.5 * p_combined[mask_high] + 0.5 * 0.995

mask_safe = (burn_rec3 < 0.2) & (bal_ratio > 1.5) & (bal_m1 > 10000)
p_combined[mask_safe] = 0.5 * p_combined[mask_safe] + 0.5 * 0.015

ll_comb = log_loss(y_true, np.clip(p_combined, 1e-6, 1 - 1e-6))
auc_comb = roc_auc_score(y_true, p_combined)
sc_comb = 0.6 * (1.0 - ll_comb / 0.595) + 0.4 * auc_comb

print("=== OOF RESULTS SUMMARY ===")
print(f"Base Champion OOF        : LL = {ll_base:.6f} | AUC = {auc_base:.6f} | Score = {sc_base:.6f}")
print(f"Platt Sharpened          : LL = {log_loss(y_true, p_sharp):.6f} | AUC = {roc_auc_score(y_true, p_sharp):.6f} | Score = {0.6*(1.0-log_loss(y_true, p_sharp)/0.595)+0.4*roc_auc_score(y_true, p_sharp):.6f}")
print(f"Platt + Purity Tails     : LL = {ll_comb:.6f} | AUC = {auc_comb:.6f} | Score = {sc_comb:.6f}")
print(f"Total OOF Score Gain     : {sc_comb - sc_base:+.6f}")
print(f"Total OOF LogLoss Drop   : {ll_comb - ll_base:+.6f}")
