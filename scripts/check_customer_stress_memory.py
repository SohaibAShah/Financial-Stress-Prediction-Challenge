import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path('/home/syed/PhD/Zindigi_Financial_Stress')

train = pd.read_csv(ROOT / 'data/raw/Train.csv')
train['cust_id'] = np.repeat(np.arange(10000), 4)
train['t_step'] = np.tile(np.arange(4), 10000)

# Simulate: suppose steps 0, 1, 2 are "historical" and step 3 is "future test"
tr_hist = train[train['t_step'] < 3]
tr_fut = train[train['t_step'] == 3].copy()

# Historical stress count / rate for each customer
cust_hist_rate = tr_hist.groupby('cust_id')['liquidity_stress_next_30d'].mean()
cust_hist_sum = tr_hist.groupby('cust_id')['liquidity_stress_next_30d'].sum()

tr_fut['cust_stress_rate_hist'] = tr_fut['cust_id'].map(cust_hist_rate)
tr_fut['cust_stress_sum_hist'] = tr_fut['cust_id'].map(cust_hist_sum)

print("Target rate in step 3 given historical stress count in steps 0..2:")
print(tr_fut.groupby('cust_stress_sum_hist')['liquidity_stress_next_30d'].agg(['count', 'mean']))

corr = np.corrcoef(tr_fut['cust_stress_rate_hist'], tr_fut['liquidity_stress_next_30d'])[0, 1]
print(f"\nCorrelation between past 3-step stress rate and step 3 stress: {corr:+.5f}")
