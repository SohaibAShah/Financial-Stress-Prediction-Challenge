import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress')

train = pd.read_csv(ROOT / 'data/raw/Train.csv')
test = pd.read_csv(ROOT / 'data/raw/Test.csv')

train['cust_id'] = np.repeat(np.arange(10000), 4)
train['t_step'] = np.tile(np.arange(4), 10000)

test['cust_id'] = np.repeat(np.arange(10000), 3)
test['t_step'] = np.tile(np.arange(3), 10000)

# Let's inspect customer 0
print("--- Customer 0 in Train (4 snapshots) ---")
c0_tr = train[train['cust_id'] == 0][['m1_daily_avg_bal', 'm2_daily_avg_bal', 'm3_daily_avg_bal', 'm4_daily_avg_bal', 'm5_daily_avg_bal', 'm6_daily_avg_bal', 'liquidity_stress_next_30d', 'arpu', 'x_90_d_activity_rate']]
print(c0_tr)

print("\n--- Customer 0 in Test (3 snapshots) ---")
c0_te = test[test['cust_id'] == 0][['m1_daily_avg_bal', 'm2_daily_avg_bal', 'm3_daily_avg_bal', 'm4_daily_avg_bal', 'm5_daily_avg_bal', 'm6_daily_avg_bal', 'arpu', 'x_90_d_activity_rate']]
print(c0_te)

# Check target rate per step in train:
print("\nTarget rate by t_step in train:")
print(train.groupby('t_step')['liquidity_stress_next_30d'].agg(['count', 'mean']))

# Check customer-level target frequency:
# How many customers have 0 stresses, 1 stress, 2, 3, 4 stresses across their 4 train observations?
cust_stress_sum = train.groupby('cust_id')['liquidity_stress_next_30d'].sum()
print("\nCustomer stress count distribution (out of 4 train months):")
print(cust_stress_sum.value_counts(normalize=True).sort_index())
