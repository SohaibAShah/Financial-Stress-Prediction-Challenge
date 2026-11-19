import pandas as pd
from pathlib import Path

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress')

train = pd.read_csv(ROOT / 'data/raw/Train.csv')
m1_cols = [c for c in train.columns if c.startswith('m1_')]
print("29 features in month 1:")
for c in m1_cols:
    suffix = c[3:]
    print(f"  {suffix:30s} | min={train[c].min():10.2f} | max={train[c].max():12.2f} | mean={train[c].mean():10.2f}")
