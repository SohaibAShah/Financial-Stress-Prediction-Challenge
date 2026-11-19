import pandas as pd
import numpy as np

train = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Train.csv')
test = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Test.csv')
y_true = train['liquidity_stress_next_30d'].values

in_ch = ("deposit", "received", "transfer_from_bank")
out_ch = ("withdraw", "paybill", "merchantpay", "mm_send")
f_tr = lambda c: train[c].fillna(0).values.astype(float)
f_te = lambda c: test[c].fillna(0).values.astype(float)

in_tr = (sum(f_tr(f"m1_{c}_total_value") for c in in_ch) + 
         sum(f_tr(f"m2_{c}_total_value") for c in in_ch) + 
         sum(f_tr(f"m3_{c}_total_value") for c in in_ch)) / 3.0
out_tr = (sum(f_tr(f"m1_{c}_total_value") for c in out_ch) + 
          sum(f_tr(f"m2_{c}_total_value") for c in out_ch) + 
          sum(f_tr(f"m3_{c}_total_value") for c in out_ch)) / 3.0
burn_tr = (out_tr + 1.0) / (in_tr + 1.0)
bal_m1_tr = f_tr("m1_daily_avg_bal")
bal_m6_tr = f_tr("m6_daily_avg_bal")
bal_ratio_tr = (bal_m1_tr + 1.0) / (bal_m6_tr + 1.0)
runway_tr = (bal_m1_tr + 1.0) / (out_tr + 1.0)

in_te = (sum(f_te(f"m1_{c}_total_value") for c in in_ch) + 
         sum(f_te(f"m2_{c}_total_value") for c in in_ch) + 
         sum(f_te(f"m3_{c}_total_value") for c in in_ch)) / 3.0
out_te = (sum(f_te(f"m1_{c}_total_value") for c in out_ch) + 
          sum(f_te(f"m2_{c}_total_value") for c in out_ch) + 
          sum(f_te(f"m3_{c}_total_value") for c in out_ch)) / 3.0
burn_te = (out_te + 1.0) / (in_te + 1.0)
bal_m1_te = f_te("m1_daily_avg_bal")
bal_m6_te = f_te("m6_daily_avg_bal")
bal_ratio_te = (bal_m1_te + 1.0) / (bal_m6_te + 1.0)
runway_te = (bal_m1_te + 1.0) / (out_te + 1.0)

safe_mask_tr = (runway_tr > 3.0) & (burn_tr < 0.3) & (bal_ratio_tr > 1.2)
safe_mask_te = (runway_te > 3.0) & (burn_te < 0.3) & (bal_ratio_te > 1.2)

print(f"Safe Cohort Train: N = {safe_mask_tr.sum()}, Stress Rate = {y_true[safe_mask_tr].mean():.4f}")
print(f"Safe Cohort Test : N = {safe_mask_te.sum()} rows out of 30,000")
