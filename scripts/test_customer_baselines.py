import pandas as pd
import numpy as np

train = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Train.csv')
test = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Test.csv')

# Customer grouping: each block of 4 in train, each block of 3 in test
train['cust_id'] = np.repeat(np.arange(10000), 4)
test['cust_id'] = np.repeat(np.arange(10000), 3)

train['is_train'] = 1
test['is_train'] = 0

full = pd.concat([train, test], ignore_index=True)

# Compute each customer's overall historical baseline across all observed snapshots:
# Mean balance, std balance, max balance
cust_bals = full.groupby('cust_id')['m1_daily_avg_bal'].agg(['mean', 'std', 'max', 'min']).reset_index()
cust_bals.columns = ['cust_id', 'cust_bal_mean', 'cust_bal_std', 'cust_bal_max', 'cust_bal_min']

train = train.merge(cust_bals, on='cust_id', how='left')
y = train['liquidity_stress_next_30d'].values

# Customer-normalized features:
bal_vs_own_mean = train['m1_daily_avg_bal'] / (train['cust_bal_mean'] + 10.0)
bal_vs_own_max = train['m1_daily_avg_bal'] / (train['cust_bal_max'] + 10.0)
bal_own_zscore = (train['m1_daily_avg_bal'] - train['cust_bal_mean']) / (train['cust_bal_std'] + 10.0)

print("Correlation with liquidity_stress_next_30d on train:")
print(f"  Raw m1_daily_avg_bal      corr: {np.corrcoef(train['m1_daily_avg_bal'], y)[0, 1]:+.5f}")
print(f"  bal_vs_own_mean           corr: {np.corrcoef(bal_vs_own_mean, y)[0, 1]:+.5f}")
print(f"  bal_vs_own_max            corr: {np.corrcoef(bal_vs_own_max, y)[0, 1]:+.5f}")
print(f"  bal_own_zscore            corr: {np.corrcoef(bal_own_zscore, y)[0, 1]:+.5f}")
