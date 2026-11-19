import pandas as pd
import numpy as np

train = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Train.csv')
y_true = train['liquidity_stress_next_30d'].values

in_ch = ("deposit", "received", "transfer_from_bank")
out_ch = ("withdraw", "paybill", "merchantpay", "mm_send")
f = lambda c: train[c].fillna(0).values.astype(float)

in_rec3 = (sum(f(f"m1_{c}_total_value") for c in in_ch) + 
           sum(f(f"m2_{c}_total_value") for c in in_ch) + 
           sum(f(f"m3_{c}_total_value") for c in in_ch)) / 3.0
out_rec3 = (sum(f(f"m1_{c}_total_value") for c in out_ch) + 
            sum(f(f"m2_{c}_total_value") for c in out_ch) + 
            sum(f(f"m3_{c}_total_value") for c in out_ch)) / 3.0

in_m1 = sum(f(f"m1_{c}_total_value") for c in in_ch)
out_m1 = sum(f(f"m1_{c}_total_value") for c in out_ch)
bal_m1 = f("m1_daily_avg_bal")
bal_m2 = f("m2_daily_avg_bal")
bal_m3 = f("m3_daily_avg_bal")
bal_m6 = f("m6_daily_avg_bal")

zero_inflow_3m = (in_rec3 == 0)
zero_inflow_m1 = (in_m1 == 0)

tests = [
    ("zero_inflow_3m & out_rec3 > 500", zero_inflow_3m & (out_rec3 > 500)),
    ("zero_inflow_3m & out_rec3 > 100", zero_inflow_3m & (out_rec3 > 100)),
    ("zero_inflow_m1 & out_m1 > 1000", zero_inflow_m1 & (out_m1 > 1000)),
    ("bal_m1 < 100 & out_rec3 > 1000", (bal_m1 < 100) & (out_rec3 > 1000)),
    ("bal_m1 < 500 & out_m1 > 2000 & in_m1 < 500", (bal_m1 < 500) & (out_m1 > 2000) & (in_m1 < 500)),
    ("bal_m1 > 50000 & bal_m2 > 50000 & out_rec3 < 10000", (bal_m1 > 50000) & (bal_m2 > 50000) & (out_rec3 < 10000)),
    ("bal_m1 > 100000 & out_rec3 < 20000", (bal_m1 > 100000) & (out_rec3 < 20000)),
    ("in_rec3 > 50000 & bal_m1 > 50000 & out_rec3 < in_rec3 * 0.3", (in_rec3 > 50000) & (bal_m1 > 50000) & (out_rec3 < in_rec3 * 0.3)),
]

print(f"{'Condition':60s} | {'N':5s} | {'Stress Rate':12s} | {'Count':10s}")
print("-" * 90)
for name, mask in tests:
    n = mask.sum()
    if n > 0:
        p = y_true[mask].mean()
        print(f"{name:60s} | {n:5d} | {p:12.2%} | {int(round(n*p)):4d} / {n}")
