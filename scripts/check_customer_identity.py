import pandas as pd
import numpy as np

train = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Train.csv')
test = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Test.csv')

profile_cols = ['age', 'gender', 'region', 'smartphone', 'segment', 'earning_pattern', 'arpu', 'x_90_d_activity_rate']

train['profile_id'] = train.groupby(profile_cols).ngroup()

# Check how many times each profile appears in Train
counts_tr = train['profile_id'].value_counts()
print("Distribution of occurrences per profile in Train (40,000 rows):")
print(counts_tr.value_counts())

# Now let's combine Train and Test and check profile grouping
full = pd.concat([train.assign(is_train=1), test.assign(is_train=0, liquidity_stress_next_30d=np.nan)], ignore_index=True)
full['global_profile_id'] = full.groupby(profile_cols).ngroup()

print(f"\nTotal rows in full: {len(full)}")
print(f"Total unique global profiles: {full['global_profile_id'].nunique()}")

prof_summary = full.groupby('global_profile_id').agg(
    n_total=('is_train', 'count'),
    n_train=('is_train', 'sum'),
    n_test=('is_train', lambda s: (s==0).sum()),
    target_mean=('liquidity_stress_next_30d', 'mean'),
    target_std=('liquidity_stress_next_30d', 'std'),
    target_sum=('liquidity_stress_next_30d', 'sum')
)

print("\nSummary of global profiles:")
print(prof_summary.head(20))
print("\nProfile target consistency (target_std distribution for profiles with multiple train rows):")
multi_tr = prof_summary[prof_summary['n_train'] >= 2]
print(f"Profiles with >= 2 train rows: {len(multi_tr)}")
print(f"Mean target std within profile: {multi_tr['target_std'].mean():.4f}")
print(f"Profiles where target is 100% constant (std == 0): {(multi_tr['target_std'] == 0).sum()} / {len(multi_tr)} ({(multi_tr['target_std'] == 0).mean()*100:.2f}%)")
