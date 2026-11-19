import pandas as pd
import numpy as np

train = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Train.csv')
test = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Test.csv')

profile_cols = ['age', 'gender', 'region', 'smartphone', 'segment', 'earning_pattern', 'arpu', 'x_90_d_activity_rate']

full = pd.concat([train.assign(is_train=1), test.assign(is_train=0, liquidity_stress_next_30d=np.nan)], ignore_index=True)
full['customer_id'] = full.groupby(profile_cols).ngroup()

# Inspect customer 0 all monthly balances
c0 = full[full['customer_id'] == 0].copy()
bal_cols = [f'm{m}_daily_avg_bal' for m in range(1, 7)]
print("Customer 0 - 7 rows of 6 monthly balances (m1 is col 0, m6 is col 5):")
print(c0[['is_train'] + bal_cols])

# Also check deposit totals
dep_cols = [f'm{m}_deposit_total_value' for m in range(1, 7)]
print("\nCustomer 0 - deposits:")
print(c0[['is_train'] + dep_cols])
