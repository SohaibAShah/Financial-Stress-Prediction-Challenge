import pandas as pd
import numpy as np

train = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Train.csv')
y = train['liquidity_stress_next_30d'].values

# Compute the features
bal_m1 = train['m1_daily_avg_bal'].fillna(0).values
bal_m6 = train['m6_daily_avg_bal'].fillna(0).values

in_ch = ("deposit", "received", "transfer_from_bank")
out_ch = ("withdraw", "paybill", "merchantpay", "mm_send")

in_m1 = sum(train[f"m1_{c}_total_value"].fillna(0).values for c in in_ch)
in_m6 = sum(train[f"m6_{c}_total_value"].fillna(0).values for c in in_ch)
out_m1 = sum(train[f"m1_{c}_total_value"].fillna(0).values for c in out_ch)
out_m6 = sum(train[f"m6_{c}_total_value"].fillna(0).values for c in out_ch)

bal_ratio = (bal_m1 + 1.0) / (bal_m6 + 10.0)
bal_diff = bal_m1 - bal_m6
in_ratio = (in_m1 + 1.0) / (in_m6 + 10.0)

for name, val, th in [
    ('bal_ratio <= 0.6211', bal_ratio <= 0.6211, None),
    ('bal_diff <= 193.88', bal_diff <= 193.88, None),
    ('in_ratio <= 0.3558', in_ratio <= 0.3558, None),
]:
    n = val.sum()
    rate = y[val].mean()
    print(f"{name:25s} | N = {n:6d} ({n/len(y)*100:4.1f}%) | Stress rate: {rate*100:5.2f}%")
