import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier

train = pd.read_csv('/home/syed/PhD/Zindigi_Financial_Stress/data/raw/Train.csv')
y = train['liquidity_stress_next_30d'].values

in_ch = ("deposit", "received", "transfer_from_bank")
out_ch = ("withdraw", "paybill", "merchantpay", "mm_send")
f = lambda c: train[c].fillna(0).values.astype(float)

df_feats = pd.DataFrame()
for m in range(1, 7):
    df_feats[f'bal_m{m}'] = f(f'm{m}_daily_avg_bal')
    df_feats[f'in_m{m}'] = sum(f(f"m{m}_{c}_total_value") for c in in_ch)
    df_feats[f'out_m{m}'] = sum(f(f"m{m}_{c}_total_value") for c in out_ch)
    df_feats[f'net_m{m}'] = df_feats[f'in_m{m}'] - df_feats[f'out_m{m}']
    df_feats[f'burn_m{m}'] = (df_feats[f'out_m{m}'] + 1.0) / (df_feats[f'in_m{m}'] + 1.0)
    df_feats[f'runway_m{m}'] = (df_feats[f'bal_m{m}'] + 1.0) / (df_feats[f'out_m{m}'] + 1.0)

df_feats['in_rec3'] = (df_feats['in_m1'] + df_feats['in_m2'] + df_feats['in_m3']) / 3.0
df_feats['out_rec3'] = (df_feats['out_m1'] + df_feats['out_m2'] + df_feats['out_m3']) / 3.0
df_feats['net_rec3'] = df_feats['in_rec3'] - df_feats['out_rec3']
df_feats['burn_rec3'] = (df_feats['out_rec3'] + 1.0) / (df_feats['in_rec3'] + 1.0)
df_feats['runway_rec3'] = (df_feats['bal_m1'] + 1.0) / (df_feats['out_rec3'] + 1.0)

df_feats['in_old3'] = (df_feats['in_m4'] + df_feats['in_m5'] + df_feats['in_m6']) / 3.0
df_feats['out_old3'] = (df_feats['out_m4'] + df_feats['out_m5'] + df_feats['out_m6']) / 3.0
df_feats['bal_ratio_1_6'] = (df_feats['bal_m1'] + 1.0) / (df_feats['bal_m6'] + 1.0)
df_feats['in_ratio_rec_old'] = (df_feats['in_rec3'] + 1.0) / (df_feats['in_old3'] + 1.0)
df_feats['out_ratio_rec_old'] = (df_feats['out_rec3'] + 1.0) / (df_feats['out_old3'] + 1.0)

results = []
for col in df_feats.columns:
    vals = df_feats[col].values.reshape(-1, 1)
    stump = DecisionTreeClassifier(max_depth=1, random_state=42)
    stump.fit(vals, y)
    thresh = stump.tree_.threshold[0]
    n_left = stump.tree_.n_node_samples[1]
    p_left = stump.tree_.value[1][0][1]
    n_right = stump.tree_.n_node_samples[2]
    p_right = stump.tree_.value[2][0][1]
    results.append({
        'feature': col,
        'thresh': round(thresh, 4),
        'n_left': n_left,
        'p_left': round(p_left, 4),
        'n_right': n_right,
        'p_right': round(p_right, 4),
        'gap': round(abs(p_left - p_right), 4)
    })

res_df = pd.DataFrame(results).sort_values(by='gap', ascending=False)
print("Decision Stumps Ranked by Purity Gap (|p_left - p_right|):")
print(res_df.to_string(index=False))
