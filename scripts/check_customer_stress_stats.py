import pandas as pd
import numpy as np

train = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Train.csv')
test = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Test.csv')

profile_cols = ['age', 'gender', 'region', 'smartphone', 'segment', 'earning_pattern', 'arpu', 'x_90_d_activity_rate']

full = pd.concat([train.assign(is_train=1), test.assign(is_train=0, liquidity_stress_next_30d=np.nan)], ignore_index=True)
full['customer_id'] = full.groupby(profile_cols).ngroup()

# Check customer historical stress rate
train_summary = train.groupby(profile_cols)['liquidity_stress_next_30d'].agg(
    n_train='count',
    stress_sum='sum',
    stress_mean='mean'
).reset_index()

print("Distribution of customer stress_sum across 4 train snapshots:")
print(train_summary['stress_sum'].value_counts(normalize=True).sort_index())

print("\nDistribution of customer stress_mean across 4 train snapshots:")
print(train_summary['stress_mean'].value_counts(normalize=True).sort_index())
