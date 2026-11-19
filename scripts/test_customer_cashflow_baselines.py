import pandas as pd
import numpy as np

train = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Train.csv')
test = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Test.csv')

train['cust_id'] = np.repeat(np.arange(10000), 4)
test['cust_id'] = np.repeat(np.arange(10000), 3)

in_ch = ("deposit", "received", "transfer_from_bank")
out_ch = ("withdraw", "paybill", "merchantpay", "mm_send")

for df in [train, test]:
    df['inflow_m1'] = sum(df[f"m1_{c}_total_value"].fillna(0) for c in in_ch)
    df['outflow_m1'] = sum(df[f"m1_{c}_total_value"].fillna(0) for c in out_ch)
    df['burn_m1'] = (df['outflow_m1'] + 1.0) / (df['inflow_m1'] + 1.0)
    df['runway_m1'] = (df['m1_daily_avg_bal'] + 1.0) / (df['outflow_m1'] + 1.0)

full = pd.concat([train.assign(is_train=1), test.assign(is_train=0)], ignore_index=True)

# Compute each customer's overall baseline across all 7 snapshots
cust_stats = full.groupby('cust_id').agg({
    'm1_daily_avg_bal': ['mean', 'max', 'std'],
    'inflow_m1': ['mean', 'max'],
    'outflow_m1': ['mean', 'max'],
    'burn_m1': ['mean', 'max'],
    'runway_m1': ['mean', 'min']
})
cust_stats.columns = ['_'.join(c) for c in cust_stats.columns]
cust_stats = cust_stats.reset_index()

train = train.merge(cust_stats, on='cust_id', how='left')
y = train['liquidity_stress_next_30d'].values

new_feats = {
    'bal_rel_own_mean': train['m1_daily_avg_bal'] / (train['m1_daily_avg_bal_mean'] + 10.0),
    'bal_rel_own_max': train['m1_daily_avg_bal'] / (train['m1_daily_avg_bal_max'] + 10.0),
    'bal_zscore_own': (train['m1_daily_avg_bal'] - train['m1_daily_avg_bal_mean']) / (train['m1_daily_avg_bal_std'] + 10.0),
    'inflow_rel_own_mean': train['inflow_m1'] / (train['inflow_m1_mean'] + 10.0),
    'outflow_rel_own_mean': train['outflow_m1'] / (train['outflow_m1_mean'] + 10.0),
    'burn_rel_own_mean': train['burn_m1'] / (train['burn_m1_mean'] + 0.1),
    'runway_rel_own_mean': train['runway_m1'] / (train['runway_m1_mean'] + 0.1),
    'netflow_rel_own_mean': (train['inflow_m1'] - train['outflow_m1']) / (train['inflow_m1_mean'] + 10.0)
}

print("=== CORRELATIONS OF CUSTOMER-BASELINE RELATIVE FEATURES ===")
for name, s in new_feats.items():
    corr = np.corrcoef(s.fillna(0), y)[0, 1]
    print(f"  {name:25s} | corr: {corr:+.5f}")
