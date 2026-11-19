import pandas as pd
import numpy as np

train = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Train.csv')
test = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Test.csv')

profile_cols = ['age', 'gender', 'region', 'smartphone', 'segment', 'earning_pattern', 'arpu', 'x_90_d_activity_rate']

train['customer_id'] = train.groupby(profile_cols).ngroup()
test['customer_id'] = test.groupby(profile_cols).ngroup()

# Check if train rows are in consecutive blocks of 4
cid_diff_tr = (train['customer_id'].diff() != 0).cumsum()
print("Train blocks of consecutive identical customer_id:")
print(cid_diff_tr.value_counts().value_counts())

cid_diff_te = (test['customer_id'].diff() != 0).cumsum()
print("Test blocks of consecutive identical customer_id:")
print(cid_diff_te.value_counts().value_counts())
