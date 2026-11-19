import pandas as pd
import numpy as np

train = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Train.csv')
test = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Test.csv')

# Look at 100 customers in train
# Compare row 0 and row 1, row 1 and row 2, row 2 and row 3
# Check for any column c1 in row 0 that equals column c2 in row 1!
dyn_cols = [c for c in train.columns if c.startswith('m')]

matches = {}
for m_prev in range(1, 7):
    for m_curr in range(1, 7):
        col_prev = f'm{m_prev}_daily_avg_bal'
        col_curr = f'm{m_curr}_daily_avg_bal'
        diffs = []
        for i in range(100):
            v0 = train.iloc[4*i][col_prev]
            v1 = train.iloc[4*i + 1][col_curr]
            diffs.append(abs(v0 - v1))
        matches[(m_prev, m_curr)] = np.mean(diffs)

print("Mean absolute difference between row 0 m_prev and row 1 m_curr (daily_avg_bal):")
for (mp, mc), diff in sorted(matches.items(), key=lambda x: x[1])[:10]:
    print(f"  row 0 m{mp} vs row 1 m{mc}: mean diff = {diff:.2f}")
