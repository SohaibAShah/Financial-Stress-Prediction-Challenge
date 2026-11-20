import numpy as np
import pandas as pd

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

bal_m1 = f("m1_daily_avg_bal")
bal_m6 = f("m6_daily_avg_bal")

print("Broadening search for high-purity cohorts:")
for burn_thresh in [5.0, 8.0, 10.0, 12.0, 15.0]:
    for bal_thresh in [500, 1000, 2000]:
        m = (burn_rec3 > burn_thresh) & (bal_m1 < bal_thresh)
        if m.sum() > 30:
            print(f"Burn > {burn_thresh:4.1f} & Bal < {bal_thresh:4d}: N={m.sum():4d} | PosRate={y[m].mean():.4f}")

print("\nUltra-safe cohorts:")
for burn_safe in [0.1, 0.2, 0.3]:
    for bal_safe in [5000, 10000, 15000]:
        m = (burn_rec3 < burn_safe) & (bal_m1 > bal_safe)
        if m.sum() > 30:
            print(f"Burn < {burn_safe:4.2f} & Bal > {bal_safe:5d}: N={m.sum():4d} | PosRate={y[m].mean():.4f}")
