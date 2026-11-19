import pandas as pd
import numpy as np

train = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Train.csv')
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
bal_m1 = f("m1_daily_avg_bal")
bal_m6 = f("m6_daily_avg_bal")
bal_ratio = (bal_m1 + 1.0) / (bal_m6 + 1.0)
runway = (bal_m1 + 1.0) / (out_rec3 + 1.0)

print("High Stress Purity Tests:")
for b_th in [8.0, 10.0, 12.0, 15.0, 20.0]:
    mask = (burn_rec3 > b_th)
    n = mask.sum()
    p = y[mask].mean()
    print(f"  burn_rec3 > {b_th:4.1f}: N = {n:4d}, Stress = {p:6.2%} ({int(round(n*p))}/{n})")

print("\nLow Stress Purity Tests:")
for r_th in [1.0, 2.0, 5.0, 10.0]:
    mask = (runway > r_th) & (bal_ratio > 1.0) & (burn_rec3 < 0.5)
    n = mask.sum()
    p = y[mask].mean()
    print(f"  runway > {r_th:4.1f} & bal_ratio > 1 & burn < 0.5: N = {n:5d}, Stress = {p:5.2%} ({int(round(n*p))}/{n})")
