import pandas as pd
import numpy as np
from sklearn.metrics import log_loss, roc_auc_score

train = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Train.csv')

# Customer ID: each block of 4 in train
train['cust_id'] = np.repeat(np.arange(10000), 4)
train['snap_idx'] = np.tile(np.arange(4), 10000)

# Suppose we train on snapshots 0, 1, 2 (30,000 rows) and validate on snapshot 3 (10,000 rows)
# Exactly mimicking the train -> test transition!
tr_snaps = train[train['snap_idx'] < 3].copy()
va_snap = train[train['snap_idx'] == 3].copy()

# Compute customer target rate on snapshots 0, 1, 2
cust_tr_target = tr_snaps.groupby('cust_id')['liquidity_stress_next_30d'].agg(
    cust_stress_count='sum',
    cust_stress_rate='mean'
).reset_index()

va_snap = va_snap.merge(cust_tr_target, on='cust_id', how='left')

y_va = va_snap['liquidity_stress_next_30d'].values
p_prior = va_snap['cust_stress_rate'].values

# Check correlation and metrics
print("=== PREDICTING SNAPSHOT 3 USING CUSTOMER HISTORY FROM SNAPSHOTS 0, 1, 2 ===")
print("Stress count in first 3 snapshots vs Snapshot 3 stress rate:")
for count in range(4):
    sub = va_snap[va_snap['cust_stress_count'] == count]
    print(f"  Count = {count} (N={len(sub):5d}): Snapshot 3 stress rate = {sub['liquidity_stress_next_30d'].mean():.4f}")

corr = np.corrcoef(va_snap['cust_stress_rate'], y_va)[0, 1]
print(f"\nCorrelation of historical customer stress rate with future stress: {corr:+.5f}")
