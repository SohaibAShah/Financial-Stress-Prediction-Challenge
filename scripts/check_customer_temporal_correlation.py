import pandas as pd
import numpy as np

train = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Train.csv')
test = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Test.csv')

profile_cols = ['age', 'gender', 'region', 'smartphone', 'segment', 'earning_pattern', 'arpu', 'x_90_d_activity_rate']

train['customer_id'] = train.groupby(profile_cols).ngroup()

# Assign snapshot index 0, 1, 2, 3 within customer
train['snap_idx'] = train.groupby('customer_id').cumcount()

# Pivot target to wide format: 1 row per customer, columns snap_0, snap_1, snap_2, snap_3
piv = train.pivot(index='customer_id', columns='snap_idx', values='liquidity_stress_next_30d')

print("Correlation matrix of target across the 4 snapshots:")
print(piv.corr())

# What is the probability of stress in snap 3 given stress in snap 0, 1, 2?
for k in range(4):
    subset = piv[piv[[0, 1, 2]].sum(axis=1) == k]
    print(f"Customer had {k} stress events in first 3 snapshots -> Stress rate in 4th snapshot: {subset[3].mean():.4f} (N={len(subset)})")
