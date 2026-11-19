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

for b_th in [0.2, 0.3, 0.4, 0.5]:
    for r_th in [0.5, 1.0, 1.5, 2.0]:
        mask = (burn_tr < b_th) & (runway_tr > r_th) & (bal_ratio_tr > 1.0)
        n = mask.sum()
        p = y_true[mask].mean()
        if n >= 100:
            print(f"burn < {b_th} & runway > {r_th:3.1f} & bal_ratio > 1 -> N = {n:5d}, Stress = {p:6.3%} ({int(round(n*p))}/{n})")
