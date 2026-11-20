import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

print("Evaluating Extreme Purity Cohorts on 40,000 Train rows...")
train = pd.read_csv('data/raw/Train.csv')
y = train['liquidity_stress_next_30d'].values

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

# 1. Test High Distress Masks
mask_high_1 = (burn_rec3 > 20.0) & (bal_m1 < 500)
print(f"Mask High 1: {mask_high_1.sum()} rows | Positive Rate: {y[mask_high_1].mean():.4f}")

mask_high_2 = zero_inflow_3m & (out_rec3 > 500) & (bal_m1 < 200)
print(f"Mask High 2: {mask_high_2.sum()} rows | Positive Rate: {y[mask_high_2].mean():.4f}")

mask_high_3 = (in_ratio_rec3_old3 < 0.01) & (out_rec3 > 1000) & (bal_m1 < 100)
print(f"Mask High 3: {mask_high_3.sum()} rows | Positive Rate: {y[mask_high_3].mean():.4f}")

# 2. Test Ultra-Safe Masks
mask_safe_1 = (burn_rec3 < 0.1) & (bal_m1 > 20000) & (bal_ratio > 1.2)
print(f"Mask Safe 1: {mask_safe_1.sum()} rows | Positive Rate: {y[mask_safe_1].mean():.4f}")

mask_safe_2 = (burn_rec3 < 0.05) & (bal_m1 > 50000)
print(f"Mask Safe 2: {mask_safe_2.sum()} rows | Positive Rate: {y[mask_safe_2].mean():.4f}")

# Overall Train Rate
print(f"Overall Train Positive Rate: {y.mean():.4f}")
