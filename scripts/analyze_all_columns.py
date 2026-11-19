import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress')

train = pd.read_csv(ROOT / 'data/raw/Train.csv')
print("Total columns in raw Train.csv:", len(train.columns))

# Let's inspect the column groups:
cols = train.columns.tolist()

# Group by prefix/pattern
prefixes = {}
for c in cols:
    prefix = c.split('_')[0]
    prefixes.setdefault(prefix, []).append(c)

print("\nColumn prefix groups:")
for p, clist in prefixes.items():
    print(f"  {p:15s}: {len(clist)} columns -> example: {clist[:3]}")

# Look at non-m columns
meta_cols = [c for c in cols if not c.startswith('m1_') and not c.startswith('m2_') and not c.startswith('m3_') and not c.startswith('m4_') and not c.startswith('m5_') and not c.startswith('m6_')]
print(f"\nNon-monthly metadata columns ({len(meta_cols)}):")
print(meta_cols)

# Check missing values across columns
missing = train.isnull().mean()
missing_cols = missing[missing > 0]
print(f"\nColumns with missing values: {len(missing_cols)}")
print(missing_cols.describe())
