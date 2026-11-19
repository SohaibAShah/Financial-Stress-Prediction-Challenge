import pandas as pd
import numpy as np

train = pd.read_csv('data/raw/Train.csv')
test = pd.read_csv('data/raw/Test.csv')

print(f"Train shape: {train.shape}, Test shape: {test.shape}")
print(f"Train customer block size: {len(train)} / 10000 = {len(train)/10000}")
print(f"Test customer block size: {len(test)} / 10000 = {len(test)/10000}")

# Check customer ID or matching demographics
demo_cols = ['age', 'gender', 'region', 'smartphone', 'segment', 'earning_pattern']

# Are rows 0, 10000, 20000, 30000 in train the exact same customer?
cust0_train = train.iloc[[0, 10000, 20000, 30000]][demo_cols]
print("\nCustomer 0 in Train across 4 blocks:")
print(cust0_train)

cust0_test = test.iloc[[0, 10000, 20000]][demo_cols]
print("\nCustomer 0 in Test across 3 blocks:")
print(cust0_test)

# Check balances across the 4 train blocks + 3 test blocks for customer 0
bals_train = [train.iloc[i * 10000]['m1_daily_avg_bal'] for i in range(4)]
bals_test = [test.iloc[i * 10000]['m1_daily_avg_bal'] for i in range(3)]
print(f"\nCustomer 0 m1_daily_avg_bal across 7 snapshots:")
print(f"Train: {bals_train} -> Test: {bals_test}")
