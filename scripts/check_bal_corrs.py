import pandas as pd
import numpy as np

train = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Train.csv')
y = train['liquidity_stress_next_30d'].values

for m in range(1, 7):
    b = train[f'm{m}_daily_avg_bal'].fillna(0)
    print(f"bal_m{m} corr: {np.corrcoef(b, y)[0, 1]:+.5f}")

drain_6_1 = train['m6_daily_avg_bal'].fillna(0) - train['m1_daily_avg_bal'].fillna(0)
print(f"drain (m6 - m1) corr: {np.corrcoef(drain_6_1, y)[0, 1]:+.5f}")

ratio_1_6 = (train['m1_daily_avg_bal'].fillna(0) + 1) / (train['m6_daily_avg_bal'].fillna(0) + 1)
print(f"ratio (m1 / m6) corr: {np.corrcoef(ratio_1_6, y)[0, 1]:+.5f}")
