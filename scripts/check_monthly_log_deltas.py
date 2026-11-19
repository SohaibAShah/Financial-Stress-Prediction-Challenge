import pandas as pd
import numpy as np

train = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Train.csv')
y = train['liquidity_stress_next_30d'].values

in_ch = ("deposit", "received", "transfer_from_bank")
out_ch = ("withdraw", "paybill", "merchantpay", "mm_send")
f = lambda c: train[c].fillna(0).values.astype(float)

for m in range(1, 7):
    train[f'in_m{m}'] = sum(f(f"m{m}_{c}_total_value") for c in in_ch)
    train[f'out_m{m}'] = sum(f(f"m{m}_{c}_total_value") for c in out_ch)
    train[f'bal_m{m}'] = f(f"m{m}_daily_avg_bal")

print("Monthly Log Deltas (Balance, Inflow, Outflow):")
for prefix in ['bal', 'in', 'out']:
    for m in range(1, 6):
        v_curr = train[f'{prefix}_m{m}']
        v_prev = train[f'{prefix}_m{m+1}']
        d_log = np.log1p(np.maximum(0, v_curr)) - np.log1p(np.maximum(0, v_prev))
        c = np.corrcoef(d_log, y)[0, 1]
        print(f"  {prefix}_m{m} vs {prefix}_m{m+1}: {c:+.5f}")
