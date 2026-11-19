import pandas as pd
import numpy as np

train = pd.read_csv("data/raw/Train.csv")
target = "liquidity_stress_next_30d"

f = lambda c: train[c].values.astype(float)
v10_f = {}

# 1. Cash Buffer Coverage in Months of Living Expenses
exp_m1 = f("m1_merchantpay_total_value") + f("m1_paybill_total_value")
bal_m1 = f("m1_daily_avg_bal")
v10_f["cash_buffer_living_exp_months"] = (bal_m1 + 1.0) / (exp_m1 + 10.0)

# Buffer coverage across recent 3 months
exp_3m = sum(f(f"m{m}_merchantpay_total_value") + f(f"m{m}_paybill_total_value") for m in [1, 2, 3]) / 3.0
bal_3m = (f("m1_daily_avg_bal") + f("m2_daily_avg_bal") + f("m3_daily_avg_bal")) / 3.0
v10_f["cash_buffer_3m_living_exp_months"] = (bal_3m + 1.0) / (exp_3m + 10.0)

# 2. Income / Deposit Volatility across 6 months
dep_matrix = np.column_stack([f(f"m{m}_deposit_total_value") for m in range(1, 7)])
dep_mean = dep_matrix.mean(axis=1)
dep_std = dep_matrix.std(axis=1)
v10_f["deposit_volatility_coef"] = dep_std / (dep_mean + 10.0)

# 3. Withdraw Volatility
wdr_matrix = np.column_stack([f(f"m{m}_withdraw_total_value") for m in range(1, 7)])
wdr_mean = wdr_matrix.mean(axis=1)
wdr_std = wdr_matrix.std(axis=1)
v10_f["withdraw_volatility_coef"] = wdr_std / (wdr_mean + 10.0)

# 4. Activity intensity: Transactions per active day
tot_vol_recent = sum(f(f"m{m}_deposit_volume") + f(f"m{m}_withdraw_volume") + f(f"m{m}_paybill_volume") + f(f"m{m}_merchantpay_volume") for m in [1, 2, 3])
v10_f["tx_per_active_day_90d"] = tot_vol_recent / (f("x_90_d_activity_rate") * 90.0 + 1.0)

# 5. P2P Dependence: Received money / Total Inflow
recv_3m = sum(f(f"m{m}_received_total_value") for m in [1, 2, 3])
dep_3m = sum(f(f"m{m}_deposit_total_value") for m in [1, 2, 3])
v10_f["p2p_dependency_ratio"] = recv_3m / (recv_3m + dep_3m + 10.0)

df_v10 = pd.DataFrame(v10_f)
print("--- CANDIDATE V10 CORRELATIONS WITH TARGET ---")
for col in df_v10.columns:
    corr = df_v10[col].corr(train[target])
    print(f"  {col:35s}: {corr:+.5f}")
