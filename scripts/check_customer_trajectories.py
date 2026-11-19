import pandas as pd
import numpy as np

train = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Train.csv')
test = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Test.csv')

# Look at multiple customers and all numerical columns
# Check if any value in row k appears in row k+1!
cols_to_check = [c for c in train.columns if c not in ['ID', 'liquidity_stress_next_30d', 'age', 'gender', 'region', 'smartphone', 'segment', 'earning_pattern', 'arpu', 'x_90_d_activity_rate']]

print(f"Total dynamic columns: {len(cols_to_check)}")

# For first 5 customers, check if any values in row 0 appear in row 1, 2, 3
for cust in range(5):
    sub_tr = train.iloc[cust*4 : (cust+1)*4][cols_to_check]
    print(f"\n--- Customer {cust} Train (4 rows) ---")
    # Check paybill, deposit, withdraw, daily_avg_bal
    for col_prefix in ['daily_avg_bal', 'withdraw_volume', 'deposit_volume']:
        cols = [f'm{m}_{col_prefix}' for m in range(1, 7)]
        print(f"  {col_prefix}:")
        for r in range(4):
            vals = [f"{v:.1f}" for v in sub_tr.iloc[r][cols].values]
            target = train.iloc[cust*4 + r]['liquidity_stress_next_30d']
            print(f"    row {r} (y={target}): {vals}")
