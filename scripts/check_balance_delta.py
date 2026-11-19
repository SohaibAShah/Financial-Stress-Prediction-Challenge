import pandas as pd
import numpy as np

train = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Train.csv')
y = train['liquidity_stress_next_30d'].values

b1 = train['m1_daily_avg_bal'].values
b6 = train['m6_daily_avg_bal'].values

diff = b1 - b6
ratio = (b1 + 1.0) / (b6 + 1.0)
log_ratio = np.log1p(np.maximum(0, b1)) - np.log1p(np.maximum(0, b6))

print("Correlation with liquidity_stress_next_30d:")
print(f"  b1 - b6        : {np.corrcoef(diff, y)[0, 1]:.5f}")
print(f"  (b1+1)/(b6+1)  : {np.corrcoef(ratio, y)[0, 1]:.5f}")
print(f"  log(b1)-log(b6): {np.corrcoef(log_ratio, y)[0, 1]:.5f}")
