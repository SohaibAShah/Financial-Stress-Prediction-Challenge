import pandas as pd
import numpy as np

train = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Train.csv')
test = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Test.csv')

features = [c for c in test.columns if c != 'ID']
print(f"Total features: {len(features)}")

# Check exact matches across all features
tr_tuples = set(map(tuple, train[features].values))
te_tuples = set(map(tuple, test[features].values))
exact_overlap = tr_tuples.intersection(te_tuples)
print(f"Exact feature matches between train and test: {len(exact_overlap)}")

# Check matches on key demographic + activity profile
profile_cols = ['age', 'gender', 'region', 'smartphone', 'segment', 'earning_pattern', 'arpu', 'x_90_d_activity_rate']
tr_prof = set(map(tuple, train[profile_cols].values))
te_prof = set(map(tuple, test[profile_cols].values))
print(f"Unique profiles in train: {len(tr_prof)} / {len(train)}")
print(f"Unique profiles in test:  {len(te_prof)} / {len(test)}")
print(f"Profile overlap: {len(tr_prof.intersection(te_prof))}")
