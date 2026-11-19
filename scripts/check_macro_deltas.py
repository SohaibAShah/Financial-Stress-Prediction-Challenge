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
out_old3 = (sum(f(f"m4_{c}_total_value") for c in out_ch) + 
            sum(f(f"m5_{c}_total_value") for c in out_ch) + 
            sum(f(f"m6_{c}_total_value") for c in out_ch)) / 3.0

bal_rec3 = (f("m1_daily_avg_bal") + f("m2_daily_avg_bal") + f("m3_daily_avg_bal")) / 3.0
bal_old3 = (f("m4_daily_avg_bal") + f("m5_daily_avg_bal") + f("m6_daily_avg_bal")) / 3.0

burn_rec3 = (out_rec3 + 1.0) / (in_rec3 + 1.0)
burn_old3 = (out_old3 + 1.0) / (in_old3 + 1.0)

delta_log_in = np.log1p(np.maximum(0, in_rec3)) - np.log1p(np.maximum(0, in_old3))
delta_log_out = np.log1p(np.maximum(0, out_rec3)) - np.log1p(np.maximum(0, out_old3))
delta_log_bal = np.log1p(np.maximum(0, bal_rec3)) - np.log1p(np.maximum(0, bal_old3))
delta_burn = burn_rec3 - burn_old3
burn_ratio = (burn_rec3 + 0.1) / (burn_old3 + 0.1)

# Acceleration: 2nd derivative of balance!
acc_bal = (f("m1_daily_avg_bal") - 2 * f("m2_daily_avg_bal") + f("m3_daily_avg_bal"))

print("3-Month Aggregated Macro Shifts vs Target:")
print(f"  delta_log_bal (rec3 vs old3): {np.corrcoef(delta_log_bal, y)[0, 1]:.5f}")
print(f"  delta_log_in  (rec3 vs old3): {np.corrcoef(delta_log_in, y)[0, 1]:.5f}")
print(f"  delta_log_out (rec3 vs old3): {np.corrcoef(delta_log_out, y)[0, 1]:.5f}")
print(f"  delta_burn    (rec3 vs old3): {np.corrcoef(delta_burn, y)[0, 1]:.5f}")
print(f"  burn_ratio    (rec3 vs old3): {np.corrcoef(burn_ratio, y)[0, 1]:.5f}")
print(f"  burn_rec3 (raw)             : {np.corrcoef(burn_rec3, y)[0, 1]:.5f}")
