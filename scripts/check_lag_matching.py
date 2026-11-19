import pandas as pd
import numpy as np

train = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Train.csv')
test = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Test.csv')

profile_cols = ['age', 'gender', 'region', 'smartphone', 'segment', 'earning_pattern', 'arpu', 'x_90_d_activity_rate']

full = pd.concat([train.assign(is_train=1), test.assign(is_train=0, liquidity_stress_next_30d=np.nan)], ignore_index=True)
full['customer_id'] = full.groupby(profile_cols).ngroup()

# Let's inspect 5 customers to see if any month's balance matches another row's balance
for cid in range(5):
    c = full[full['customer_id'] == cid].copy()
    bals = c[[f'm{m}_daily_avg_bal' for m in range(1, 7)]].values
    print(f"\n--- Customer {cid} (is_train={c['is_train'].tolist()}) ---")
    for r in range(len(bals)):
        print(f"Row {r} (y={c['liquidity_stress_next_30d'].iloc[r]}): " + ", ".join(f"{b:8.2f}" for b in bals[r]))
