import numpy as np
import pandas as pd
from scipy.stats import pearsonr

print("Loading Train.csv to test advanced acceleration, composition, and velocity signals...")
train = pd.read_csv('data/raw/Train.csv')
y = train['liquidity_stress_next_30d'].values

# 1. Acceleration / Curvature of Balances
bal1 = train['m1_daily_avg_bal'].values
bal2 = train['m2_daily_avg_bal'].values
bal3 = train['m3_daily_avg_bal'].values
bal4 = train['m4_daily_avg_bal'].values
bal5 = train['m5_daily_avg_bal'].values
bal6 = train['m6_daily_avg_bal'].values

bal_accel_recent = (bal1 - 2*bal2 + bal3) / (np.abs(bal2) + 1.0)
bal_accel_log = np.log1p(np.maximum(bal1, 0)) - 2*np.log1p(np.maximum(bal2, 0)) + np.log1p(np.maximum(bal3, 0))

# 2. Composition shifts: Emergency Outflows vs Discretionary Outflows
# Emergency: cash withdrawals (withdraw_total_value)
# Discretionary: paybill + merchantpay + mm_send
w_m1 = train['m1_withdraw_total_value'].values
w_m2 = train['m2_withdraw_total_value'].values
w_m3 = train['m3_withdraw_total_value'].values

pb_m1 = train['m1_paybill_total_value'].values
pb_m2 = train['m2_paybill_total_value'].values
pb_m3 = train['m3_paybill_total_value'].values

mp_m1 = train['m1_merchantpay_total_value'].values
mp_m2 = train['m2_merchantpay_total_value'].values
mp_m3 = train['m3_merchantpay_total_value'].values

disc_m1 = pb_m1 + mp_m1
disc_m2 = pb_m2 + mp_m2
disc_m3 = pb_m3 + mp_m3

emergency_ratio_m1 = w_m1 / (disc_m1 + 1.0)
emergency_ratio_diff = (w_m1 / (disc_m1 + 1.0)) - (w_m3 / (disc_m3 + 1.0))

# 3. Balance Runway / Depletion Time
# Daily outflow ~ (withdraw + paybill + merchantpay + mm_send) / 30
send_m1 = train['m1_mm_send_total_value'].values
total_outflow_m1 = w_m1 + pb_m1 + mp_m1 + send_m1
runway_days_m1 = bal1 / ((total_outflow_m1 / 30.0) + 1.0)
runway_log_m1 = np.log1p(np.maximum(bal1, 0)) - np.log1p(total_outflow_m1 / 30.0)

# 4. Total Inflows
dep_m1 = train['m1_deposit_total_value'].values
rec_m1 = train['m1_received_total_value'].values
bank_m1 = train['m1_transfer_from_bank_total_value'].values
total_inflow_m1 = dep_m1 + rec_m1 + bank_m1

# Net cash flow m1
net_cashflow_m1 = total_inflow_m1 - total_outflow_m1
net_cashflow_ratio_m1 = (total_inflow_m1 - total_outflow_m1) / (total_inflow_m1 + total_outflow_m1 + 1.0)

# 5. Volatility of Balance (Coefficient of Variation)
bal_matrix = np.column_stack([bal1, bal2, bal3, bal4, bal5, bal6])
bal_mean = np.mean(bal_matrix, axis=1)
bal_std = np.std(bal_matrix, axis=1)
bal_cv = bal_std / (np.abs(bal_mean) + 1.0)

# Inflow Matrix
in_m1 = dep_m1 + rec_m1 + bank_m1
in_m2 = train['m2_deposit_total_value'].values + train['m2_received_total_value'].values + train['m2_transfer_from_bank_total_value'].values
in_m3 = train['m3_deposit_total_value'].values + train['m3_received_total_value'].values + train['m3_transfer_from_bank_total_value'].values
in_m4 = train['m4_deposit_total_value'].values + train['m4_received_total_value'].values + train['m4_transfer_from_bank_total_value'].values
in_m5 = train['m5_deposit_total_value'].values + train['m5_received_total_value'].values + train['m5_transfer_from_bank_total_value'].values
in_m6 = train['m6_deposit_total_value'].values + train['m6_received_total_value'].values + train['m6_transfer_from_bank_total_value'].values

in_matrix = np.column_stack([in_m1, in_m2, in_m3, in_m4, in_m5, in_m6])
in_mean = np.mean(in_matrix, axis=1)
in_std = np.std(in_matrix, axis=1)
in_cv = in_std / (np.abs(in_mean) + 1.0)

# 6. Consecutive balance drop count
drop_m1_m2 = (bal1 < bal2).astype(float)
drop_m2_m3 = (bal2 < bal3).astype(float)
drop_m3_m4 = (bal3 < bal4).astype(float)
drop_m4_m5 = (bal4 < bal5).astype(float)
drop_m5_m6 = (bal5 < bal6).astype(float)
consecutive_drops = drop_m1_m2 * (1 + drop_m2_m3 * (1 + drop_m3_m4))

# Check correlations
new_feats = {
    'bal_accel_recent': bal_accel_recent,
    'bal_accel_log': bal_accel_log,
    'emergency_ratio_m1': emergency_ratio_m1,
    'emergency_ratio_diff': emergency_ratio_diff,
    'runway_days_m1': runway_days_m1,
    'runway_log_m1': runway_log_m1,
    'net_cashflow_m1': net_cashflow_m1,
    'net_cashflow_ratio_m1': net_cashflow_ratio_m1,
    'bal_cv': bal_cv,
    'in_cv': in_cv,
    'consecutive_drops': consecutive_drops,
}

print("\n=== CORRELATION OF CANDIDATE FEATURES WITH TARGET (N=40,000) ===")
print(f"{'Feature Name':25s} | {'Pearson r':10s} | {'p-value':10s}")
print("-" * 52)
for name, arr in new_feats.items():
    clean_arr = np.nan_to_num(arr, nan=0.0, posinf=1e6, neginf=-1e6)
    r, p = pearsonr(clean_arr, y)
    print(f"  {name:25s}: r = {r:+8.5f} | p = {p:.2e}")
