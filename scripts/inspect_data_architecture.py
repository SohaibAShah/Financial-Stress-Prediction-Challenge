import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress')
train = pd.read_csv(ROOT / 'data/raw/Train.csv')
test = pd.read_csv(ROOT / 'data/raw/Test.csv')

print(f"Train shape: {train.shape}, Test shape: {test.shape}")
print(f"Train Target mean: {train['liquidity_stress_next_30d'].mean():.5f}")

# Group columns by prefix/pattern
cols = train.columns.tolist()
m_cols = [c for c in cols if any(c.startswith(f'm{i}_') for i in range(1, 7))]
static_cols = [c for c in cols if c not in m_cols and c not in ['ID', 'liquidity_stress_next_30d']]

print(f"\nStatic columns ({len(static_cols)}):", static_cols)
print(f"Monthly columns count: {len(m_cols)} ({len(m_cols)//6} metrics across 6 months)")

# Find unique metric names across the 6 months
metrics = sorted(list(set([c[3:] for c in m_cols])))
print(f"\nMonthly metrics ({len(metrics)}):")
for m in metrics:
    print(f" - {m}")
