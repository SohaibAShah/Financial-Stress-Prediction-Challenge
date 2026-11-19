import pandas as pd
import numpy as np

train = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Train.csv')
test = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Test.csv')

profile_cols = ['age', 'gender', 'region', 'smartphone', 'segment', 'earning_pattern', 'arpu', 'x_90_d_activity_rate']

train['is_train'] = 1
test['is_train'] = 0
test['liquidity_stress_next_30d'] = np.nan

full = pd.concat([train, test], ignore_index=True)
full['customer_id'] = full.groupby(profile_cols).ngroup()

# Inspect customer 0
c0 = full[full['customer_id'] == 0].copy()
print(f"Customer 0 has {len(c0)} rows:")
print("is_train:", c0['is_train'].tolist())
print("liquidity_stress_next_30d:", c0['liquidity_stress_next_30d'].tolist())
print("m1_daily_avg_bal:", c0['m1_daily_avg_bal'].tolist())
print("m2_daily_avg_bal:", c0['m2_daily_avg_bal'].tolist())
print("m3_daily_avg_bal:", c0['m3_daily_avg_bal'].tolist())
print("m4_daily_avg_bal:", c0['m4_daily_avg_bal'].tolist())
print("m5_daily_avg_bal:", c0['m5_daily_avg_bal'].tolist())
print("m6_daily_avg_bal:", c0['m6_daily_avg_bal'].tolist())
