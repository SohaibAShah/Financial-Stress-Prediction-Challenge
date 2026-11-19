import pandas as pd
import numpy as np
from sklearn.metrics import log_loss

train = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Train.csv')
y_true = train['liquidity_stress_next_30d'].values

oof_neural = np.load('/home/syed/PhD/Zindigi_Financial_Stress/oof_v18_grand_neural_meta.npy')
oof_v19 = np.load('/home/syed/PhD/Zindigi_Financial_Stress/oof_v19_cb_multicat_3seed.npy')
oof_v24_cb = np.load('/home/syed/PhD/Zindigi_Financial_Stress/oof_v24_te_catboost.npy')
oof_champ = 0.35 * oof_neural + 0.35 * oof_v19 + 0.30 * oof_v24_cb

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
in_ratio = (in_rec3 + 1.0) / (in_old3 + 1.0)

# Cohort analysis:
bins = [
    ("burn > 20", burn_rec3 > 20),
    ("burn 10..20", (burn_rec3 > 10) & (burn_rec3 <= 20)),
    ("burn 5..10", (burn_rec3 > 5) & (burn_rec3 <= 10)),
    ("burn 2..5", (burn_rec3 > 2) & (burn_rec3 <= 5)),
    ("burn 1..2", (burn_rec3 > 1) & (burn_rec3 <= 2)),
    ("burn 0.5..1", (burn_rec3 > 0.5) & (burn_rec3 <= 1)),
    ("burn < 0.5 & bal_ratio > 1", (burn_rec3 < 0.5) & (bal_ratio > 1.0)),
    ("burn < 0.5 & bal_ratio <= 1", (burn_rec3 < 0.5) & (bal_ratio <= 1.0)),
]

print(f"{'Cohort':30s} | {'N':5s} | {'True Rate':10s} | {'Pred Mean':10s} | {'Log Loss':10s}")
print("-" * 75)
for name, mask in bins:
    n = mask.sum()
    y_m = y_true[mask]
    p_m = oof_champ[mask]
    ll = log_loss(y_m, p_m, labels=[0, 1])
    print(f"{name:30s} | {n:5d} | {y_m.mean():10.4f} | {p_m.mean():10.4f} | {ll:10.5f}")
