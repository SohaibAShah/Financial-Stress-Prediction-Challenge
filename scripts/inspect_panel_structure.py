import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress')

train = pd.read_csv(ROOT / 'data/raw/Train.csv')
test = pd.read_csv(ROOT / 'data/raw/Test.csv')

print("Train shape:", train.shape)
print("Test shape:", test.shape)
print("Train target rate:", train['liquidity_stress_next_30d'].mean())

# Look at customer panel structure
print("\nUnique IDs in Train:", train['ID'].nunique())
print("Unique IDs in Test:", test['ID'].nunique())

# Check how ID is constructed or if there is customer_id
cols = list(train.columns)
print("\nFirst 20 columns:", cols[:20])
print("\nLast 20 columns:", cols[-20:])
print("\nCategorical columns and value counts:")
for c in train.select_dtypes(include=['object']).columns:
    print(c, train[c].nunique(), train[c].unique()[:5])
