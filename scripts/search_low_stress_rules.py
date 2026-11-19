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
net_rec3 = in_rec3 - out_rec3

print("Low Stress Pattern Search:")
# Let's test combinations of:
# high runway, low burn, high net_rec3, high balance
candidates = [
    ("burn < 0.2 & runway > 1", (burn_rec3 < 0.2) & (runway > 1.0)),
    ("burn < 0.1 & runway > 1", (burn_rec3 < 0.1) & (runway > 1.0)),
    ("burn < 0.05 & runway > 2", (burn_rec3 < 0.05) & (runway > 2.0)),
    ("burn < 0.2 & bal_m1 > 20000 & bal_ratio > 1", (burn_rec3 < 0.2) & (bal_m1 > 20000) & (bal_ratio > 1.0)),
    ("net_rec3 > 50000 & burn < 0.3", (net_rec3 > 50000) & (burn_rec3 < 0.3)),
    ("runway > 5 & bal_m1 > 10000", (runway > 5.0) & (bal_m1 > 10000)),
    ("runway > 3 & burn < 0.3 & bal_ratio > 1.2", (runway > 3.0) & (burn_rec3 < 0.3) & (bal_ratio > 1.2)),
    ("bal_m1 > 50000 & burn < 0.5 & bal_ratio > 1.0", (bal_m1 > 50000) & (burn_rec3 < 0.5) & (bal_ratio > 1.0)),
    ("bal_m1 > 100000 & runway > 1", (bal_m1 > 100000) & (runway > 1.0)),
    ("in_ratio_rec_old > 2.0 & burn < 0.5 & bal_m1 > 10000", ((in_rec3 + 1) / (in_old3 + 1) > 2.0) & (burn_rec3 < 0.5) & (bal_m1 > 10000))
]

for name, mask in candidates:
    n = mask.sum()
    if n > 0:
        p = y[mask].mean()
        print(f"  {name:50s}: N = {n:5d}, Stress = {p:6.3%} ({int(round(n*p))}/{n})")
