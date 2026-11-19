import pandas as pd
import numpy as np

train = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Train.csv')
y = train['liquidity_stress_next_30d'].values

print("Correlation of daily_avg_bal with liquidity_stress_next_30d:")
for m in range(1, 7):
    c = np.corrcoef(train[f'm{m}_daily_avg_bal'].values, y)[0, 1]
    print(f"  m{m}_daily_avg_bal: {c:.5f}")

print("\nCorrelation of withdraw_volume with liquidity_stress_next_30d:")
for m in range(1, 7):
    c = np.corrcoef(train[f'm{m}_withdraw_volume'].values, y)[0, 1]
    print(f"  m{m}_withdraw_volume: {c:.5f}")

print("\nCorrelation of received_volume with liquidity_stress_next_30d:")
for m in range(1, 7):
    c = np.corrcoef(train[f'm{m}_received_volume'].values, y)[0, 1]
    print(f"  m{m}_received_volume: {c:.5f}")
