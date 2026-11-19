import pandas as pd
import numpy as np

train = pd.read_csv('data/raw/Train.csv')
test = pd.read_csv('data/raw/Test.csv')

demo_cols = ['age', 'gender', 'region', 'smartphone', 'segment', 'earning_pattern']

print("Comparing row i in Train (0..9999) with row i in Test (0..9999):")
matches = (train.iloc[:10000][demo_cols].reset_index(drop=True) == test.iloc[:10000][demo_cols].reset_index(drop=True)).all(axis=1)
print(f"Match percentage for first 10,000 rows: {matches.mean() * 100:.2f}%")

print("\nLet's check if the 10,000 rows in test are identical customers to train rows 0..9999:")
for col in demo_cols:
    match_col = (train.iloc[:10000][col].values == test.iloc[:10000][col].values).mean()
    print(f"  {col:16s}: {match_col*100:.2f}% identical")
