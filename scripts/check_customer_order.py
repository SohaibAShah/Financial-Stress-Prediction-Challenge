import pandas as pd
import numpy as np

train = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Train.csv')
test = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Test.csv')

profile_cols = ['age', 'gender', 'region', 'smartphone', 'segment', 'earning_pattern', 'arpu', 'x_90_d_activity_rate']

train['customer_id'] = train.groupby(profile_cols).ngroup()
test['customer_id'] = test.groupby(profile_cols).ngroup()

# Extract the customer_id for each block of 4 in train and block of 3 in test
train_cids = train['customer_id'].iloc[::4].values
test_cids = test['customer_id'].iloc[::3].values

print(f"Number of customers in train: {len(train_cids)}")
print(f"Number of customers in test:  {len(test_cids)}")
print(f"First 10 train cids: {train_cids[:10]}")
print(f"First 10 test cids:  {test_cids[:10]}")
print(f"Are train and test customers in the exact same order? {np.array_equal(train_cids, test_cids)}")

if not np.array_equal(train_cids, test_cids):
    print("Overlap between train and test cids:", len(set(train_cids).intersection(set(test_cids))))
