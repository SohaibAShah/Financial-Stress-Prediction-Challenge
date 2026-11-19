import pandas as pd
import numpy as np

train = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Train.csv')
test = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Test.csv')
y_true = train['liquidity_stress_next_30d'].values

in_ch = ("deposit", "received", "transfer_from_bank")
out_ch = ("withdraw", "paybill", "merchantpay", "mm_send")
f_tr = lambda c: train[c].fillna(0).values.astype(float)
f_te = lambda c: test[c].fillna(0).values.astype(float)

# Inflow and Outflows
in_tr = (sum(f_tr(f"m1_{c}_total_value") for c in in_ch) + 
         sum(f_tr(f"m2_{c}_total_value") for c in in_ch) + 
         sum(f_tr(f"m3_{c}_total_value") for c in in_ch)) / 3.0
out_tr = (sum(f_tr(f"m1_{c}_total_value") for c in out_ch) + 
          sum(f_tr(f"m2_{c}_total_value") for c in out_ch) + 
          sum(f_tr(f"m3_{c}_total_value") for c in out_ch)) / 3.0
burn_tr = (out_tr + 1.0) / (in_tr + 1.0)

in_te = (sum(f_te(f"m1_{c}_total_value") for c in in_ch) + 
         sum(f_te(f"m2_{c}_total_value") for c in in_ch) + 
         sum(f_te(f"m3_{c}_total_value") for c in in_ch)) / 3.0
out_te = (sum(f_te(f"m1_{c}_total_value") for c in out_ch) + 
          sum(f_te(f"m2_{c}_total_value") for c in out_ch) + 
          sum(f_te(f"m3_{c}_total_value") for c in out_ch)) / 3.0
burn_te = (out_te + 1.0) / (in_te + 1.0)

mask_100_tr = (burn_tr > 20) | ((in_tr == 0) & (out_tr > 100))
mask_100_te = (burn_te > 20) | ((in_te == 0) & (out_te > 100))

print(f"100% Deterministic Stress Rule on Train: N = {mask_100_tr.sum()}, Stress Rate = {y_true[mask_100_tr].mean():.4f} ({int(round(y_true[mask_100_tr].sum()))}/{mask_100_tr.sum()})")
print(f"100% Deterministic Stress Rule on Test : N = {mask_100_te.sum()} rows out of 30,000")

# Check 98%+ Stress Rule:
mask_98_tr = (burn_tr > 10) & ~mask_100_tr
mask_98_te = (burn_te > 10) & ~mask_100_te
print(f"98% Stress Rule on Train: N = {mask_98_tr.sum()}, Stress Rate = {y_true[mask_98_tr].mean():.4f} ({int(round(y_true[mask_98_tr].sum()))}/{mask_98_tr.sum()})")
print(f"98% Stress Rule on Test : N = {mask_98_te.sum()} rows out of 30,000")
