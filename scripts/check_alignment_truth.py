import pandas as pd
import numpy as np

train = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Train.csv')
test = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Test.csv')

profile_cols = ['age', 'gender', 'region', 'smartphone', 'segment', 'earning_pattern', 'arpu', 'x_90_d_activity_rate']

# Compare row 0 of train and row 0 of test
print("Train row 0 profile:")
print(train.iloc[0][profile_cols].to_dict())

print("\nTest row 0 profile:")
print(test.iloc[0][profile_cols].to_dict())

# Check how many of the 10,000 blocks actually match between train.iloc[i*4] and test.iloc[i*3]
matches = 0
for i in range(10000):
    p_tr = tuple(train.iloc[i*4][profile_cols].values)
    p_te = tuple(test.iloc[i*3][profile_cols].values)
    if p_tr == p_te:
        matches += 1

print(f"\nExact matches between Train block i and Test block i: {matches} / 10000")
