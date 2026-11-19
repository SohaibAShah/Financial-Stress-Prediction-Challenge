import pandas as pd
import numpy as np

train = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Train.csv')
y = train['liquidity_stress_next_30d'].values

# Calculate correlations of all numerical columns with y
corrs = []
for col in train.columns:
    if col in ['ID', 'liquidity_stress_next_30d']:
        continue
    if pd.api.types.is_numeric_dtype(train[col]):
        s = train[col].fillna(train[col].median())
        c = np.corrcoef(s, y)[0, 1]
        corrs.append((col, c, abs(c)))

corrs.sort(key=lambda x: x[2], reverse=True)

print("=== TOP 30 CORRELATED RAW FEATURES WITH LIQUIDITY STRESS ===")
for col, c, abs_c in corrs[:30]:
    print(f"  {col:35s} | corr: {c:+.5f}")
