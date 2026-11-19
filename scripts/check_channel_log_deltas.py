import pandas as pd
import numpy as np

train = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Train.csv')
y = train['liquidity_stress_next_30d'].values

channels = ['paybill', 'merchantpay', 'transfer_from_bank', 'mm_send', 'received', 'deposit', 'withdraw']
metrics = ['volume', 'total_value', 'highest_amount']

print("=== 6-MONTH LOG DELTAS (m1 vs m6) ===")
results = []
for ch in channels:
    for met in metrics:
        col1 = f'm1_{ch}_{met}'
        col6 = f'm6_{ch}_{met}'
        v1 = train[col1].fillna(0).values.astype(float)
        v6 = train[col6].fillna(0).values.astype(float)
        delta_log = np.log1p(np.maximum(0, v1)) - np.log1p(np.maximum(0, v6))
        c_raw1 = np.corrcoef(v1, y)[0, 1]
        c_raw6 = np.corrcoef(v6, y)[0, 1]
        c_delta = np.corrcoef(delta_log, y)[0, 1]
        results.append({
            'channel': f"{ch}_{met}",
            'corr_m1': c_raw1,
            'corr_m6': c_raw6,
            'corr_delta_log': c_delta
        })

res_df = pd.DataFrame(results).sort_values(by='corr_delta_log', key=abs, ascending=False)
print(res_df.to_string(index=False))
