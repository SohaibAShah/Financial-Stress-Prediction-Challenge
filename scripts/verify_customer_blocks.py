import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress')

train = pd.read_csv(ROOT / 'data/raw/Train.csv')
test = pd.read_csv(ROOT / 'data/raw/Test.csv')

train['block4'] = np.repeat(np.arange(10000), 4)
print("TRAIN DEMOGRAPHICS CONSISTENCY IN BLOCKS OF 4:")
for col in ['age', 'gender', 'region', 'smartphone', 'segment', 'earning_pattern']:
    nunique = train.groupby('block4')[col].nunique(dropna=False)
    print(f"  {col:16s}: max nunique = {nunique.max()}, min nunique = {nunique.min()}, pct all-same = {(nunique == 1).mean():.4f}")

test['block3'] = np.repeat(np.arange(10000), 3)
print("\nTEST DEMOGRAPHICS CONSISTENCY IN BLOCKS OF 3:")
for col in ['age', 'gender', 'region', 'smartphone', 'segment', 'earning_pattern']:
    nunique = test.groupby('block3')[col].nunique(dropna=False)
    print(f"  {col:16s}: max nunique = {nunique.max()}, min nunique = {nunique.min()}, pct all-same = {(nunique == 1).mean():.4f}")

# Now check if customer i in train is customer i in test!
print("\nCHECKING IF CUSTOMER i IN TRAIN MATCHES CUSTOMER i IN TEST:")
train_first = train.groupby('block4').first()
test_first = test.groupby('block3').first()

for col in ['age', 'gender', 'region', 'smartphone', 'segment', 'earning_pattern']:
    match_pct = (train_first[col].fillna('MISS') == test_first[col].fillna('MISS')).mean()
    print(f"  {col:16s} match between train block i and test block i: {match_pct:.4f}")
